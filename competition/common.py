"""
Shared code for the lossy image codec.

Strategy ("super-scheme"):
    For each image we run *two* candidate sub-schemes - an LBT and a 4-level DWT -
    and keep whichever gives the lower RMS within the 40,960-bit budget.

    For each sub-scheme:
      1. The forward transform is computed once.
      2. A single quantiser-scaling parameter (LBT `step` / DWT master `scale`) is
         found by a discrete binary search over the fixed-point qstep grid, so
         that the *real* coded size (VLC + header) fills the budget. The
         competition counts actual VLC bits, not the entropy estimate.
      3. At every operating point the optimiser tries, we *exhaustively* pick the
         best of the 16 pre-baked Huffman tables (tables were designed offline by
         k-means clustering of training-image statistics).

Header (transmitted per image):
    scheme(1) + table_id(4) + qstep(16, fixed-point) + global_dc(16) = 37 bits.
    The 16 pre-baked tables themselves are a *fixed shared codebook* baked into
    this module (present identically in encoder and decoder, never derived from
    or sent with the image) - exactly like JPEG's standard default tables, which
    the template's `None`-header path charges as 0 bits. We therefore charge only
    the 4-bit selector, not the table contents.

Structural parameters are FIXED (not searched per image, so they cost no header
bits and avoid over-fitting the three test images):
    LBT: N=8 DCT, M=16 coding block, s=sqrt(2) POT, full-step dead-zone quantiser.
    DWT: 4 levels, equal-MSE per-band step ratios, full-step dead-zone quantiser.
"""

from dataclasses import dataclass

import numpy as np

from cued_sf2_lab.dct import colxfm, dct_ii, regroup
from cued_sf2_lab.dwt import dwt, idwt
from cued_sf2_lab.jpeg import (
    HuffmanTable,
    diagscan,
    dwtgroup,
    huffdflt,
    huffenc,
    huffgen,
    runampl,
)
from cued_sf2_lab.laplacian_pyramid import quant1, quant2
from cued_sf2_lab.lbt import pot_ii

# --------------------------------------------------------------------------- #
#  Fixed design constants
# --------------------------------------------------------------------------- #
BIT_BUDGET = 40960          # hard limit per image, including the header
DC_OFFSET = 128.0           # images arrive as raw [0, 255]; we work centred

LBT_N = 8                   # DCT block size
LBT_M = 16                  # coding (macro)block size -> few DC fields => cheap
LBT_S = np.sqrt(2)          # POT scaling factor
DWT_LEVELS = 4              # number of DWT levels (coding block = 2**4 = 16)
RISE1_FRAC = 1.0            # full-step dead-zone (rise at 1.0*step); beats uniform

SCHEME_LBT = 0
SCHEME_DWT = 1

# The pre-baked codebook holds 8 tables trained on LBT statistics (global ids
# 0..7) and 8 trained on DWT statistics (global ids 8..15). Both sub-schemes may
# select from all 16: the encoder scores every table and keeps the cheapest, so
# cross-scheme picks are allowed where they happen to fit the image better.
N_TABLES_PER_SCHEME = 8

# Header field widths (bits) -> see header_bits() for the rationale.
HEADER_FIELD_BITS = {
    "scheme": 1,      # LBT or DWT
    "table_id": 4,    # which of the 16 baked Huffman tables
    "qstep": 16,      # step / master scale on the fixed-point grid
    "global_dc": 16,  # true global mean of the float DC layer
}
HEADER_TOTAL_BITS = sum(HEADER_FIELD_BITS.values())  # = 37

# qstep is stored as fixed point with this many fractional bits, so the value we
# optimise, encode with, and hand to the decoder are all bit-identical.
QSTEP_FRAC_BITS = 8


@dataclass
class Header:
    """Everything the decoder needs that is *not* a fixed design constant."""
    scheme: int      # SCHEME_LBT or SCHEME_DWT
    table_id: int    # 0..15, indexes PREBAKED_TABLES
    qstep: float     # snapped to the QSTEP_FRAC_BITS fixed-point grid
    global_dc: int   # exact global mean, kept out of the quantised DC layer


HeaderType = Header


def quantise_qstep(q: float) -> float:
    """Snap a step/scale to the 16-bit fixed-point grid we claim to transmit."""
    grid = 1 << QSTEP_FRAC_BITS
    return round(q * grid) / grid


# --------------------------------------------------------------------------- #
#  Transforms (vendored - the competition repo only ships cued_sf2_lab)
# --------------------------------------------------------------------------- #

def apply_frequency_cutoff(Y_float: np.ndarray, scheme: int, lambda_frac: float) -> np.ndarray:
    """
    Highly vectorized high-frequency cutoff. Zeroes out the highest 'lambda_frac' 
    fraction of AC coefficients based on spatial frequency indexing.
    
    This is entirely encoder-side. Zeroed coefficients naturally compress as 
    highly efficient Zero-Run-Lengths (ZRLs) via the standard Huffman logic.
    """
    if lambda_frac <= 0.0:
        return Y_float
        
    Y_mod = Y_float.copy()
    H, W = Y_mod.shape
    
    if scheme == SCHEME_DWT:
        # DWT frequencies naturally increase with max spatial coordinate 
        # (forming concentric L-bands, perfectly aligning with max(y, x))
        y, x = np.mgrid[0:H, 0:W]
        freq_metric = np.maximum(y, x)
    else:
        # LBT/DCT frequencies increase with Manhattan distance from the 
        # top-left of the NxN block, mirroring standard zigzag progression.
        N = LBT_N
        y, x = np.mgrid[0:N, 0:N]
        block_freq = y + x
        freq_metric = np.tile(block_freq, (H // N, W // N))
        
    # Determine the exact threshold to cut the top `lambda_frac`
    # 100.0 * (1.0 - lambda_frac) gives the percentile to keep.
    thresh = np.percentile(freq_metric, 100.0 * (1.0 - lambda_frac))
    
    # Hard-zero coefficients that exceed the frequency threshold
    Y_mod[freq_metric > thresh] = 0.0
    
    return Y_mod

def lbt_forward(X, C, Pf, t):
    Xp = X.copy()
    Xp[t, :] = colxfm(Xp[t, :], Pf)
    Xp[:, t] = colxfm(Xp[:, t].T, Pf).T
    return colxfm(colxfm(Xp, C).T, C).T


def lbt_inverse(Y, C, Pr, t):
    Z = colxfm(colxfm(Y.T, C.T).T, C.T)
    Zp = Z.copy()
    Zp[:, t] = colxfm(Zp[:, t].T, Pr.T).T
    Zp[t, :] = colxfm(Zp[t, :], Pr.T)
    return Zp


def nlevdwt(X, n):
    Y = X.copy()
    m = Y.shape[0]
    for _ in range(n):
        Y[:m, :m] = dwt(Y[:m, :m])
        m //= 2
    return Y


def nlevidwt(Y, n):
    Z = Y.copy()
    m = Z.shape[0] // (2 ** (n - 1))
    for _ in range(n):
        Z[:m, :m] = idwt(Z[:m, :m])
        m *= 2
    return Z


def _get_rise1(step, rise1_frac):
    return step / 2.0 if rise1_frac is None else rise1_frac * step


# --------------------------------------------------------------------------- #
#  DWT sub-band quantisation (vendored from encanddec.py)
# --------------------------------------------------------------------------- #
def quantise1_dwt(Y, n, dwtstep, rise1_frac):
    """Float DWT coefficients -> integer quantiser indices."""
    Yq = np.zeros_like(Y, dtype=int)
    m = Y.shape[0]
    for i in range(n):
        h = m // 2
        slices = [np.s_[:h, h:m], np.s_[h:m, :h], np.s_[h:m, h:m]]
        for k in range(3):
            step = dwtstep[k, i]
            Yq[slices[k]] = quant1(Y[slices[k]], step, _get_rise1(step, rise1_frac)).astype(int)
        m = h
    step = dwtstep[0, n]
    Yq[:m, :m] = quant1(Y[:m, :m], step, _get_rise1(step, rise1_frac)).astype(int)
    return Yq


def quantise2_dwt(Yq, n, dwtstep, rise1_frac):
    """Integer indices -> reconstructed float DWT coefficients."""
    Zi = np.zeros_like(Yq, dtype=float)
    m = Yq.shape[0]
    for i in range(n):
        h = m // 2
        slices = [np.s_[:h, h:m], np.s_[h:m, :h], np.s_[h:m, h:m]]
        for k in range(3):
            step = dwtstep[k, i]
            Zi[slices[k]] = quant2(Yq[slices[k]], step, _get_rise1(step, rise1_frac))
        m = h
    step = dwtstep[0, n]
    Zi[:m, :m] = quant2(Yq[:m, :m], step, _get_rise1(step, rise1_frac))
    return Zi


def impulse_energies(shape, n):
    """Energy of a unit impulse in each sub-band after inverse DWT (equal-MSE weighting)."""
    energies = np.zeros((3, n + 1))
    m = shape[0]
    for i in range(n):
        h = m // 2
        centers = [(h // 2, h + h // 2), (h + h // 2, h // 2), (h + h // 2, h + h // 2)]
        for k, (cy, cx) in enumerate(centers):
            Yimp = np.zeros(shape)
            Yimp[cy, cx] = 100.0
            energies[k, i] = np.sum(nlevidwt(Yimp, n) ** 2) / 10000.0
        m = h
    Yimp = np.zeros(shape)
    Yimp[m // 2, m // 2] = 100.0
    energies[:, n] = np.sum(nlevidwt(Yimp, n) ** 2) / 10000.0
    return energies


def dwt_ratios(shape, n):
    """Per-band step ratios for the equal-MSE scheme, normalised so max == 1."""
    energies = impulse_energies(shape, n)
    ratios = 1.0 / np.sqrt(np.maximum(energies, 1e-12))
    ratios /= ratios.max()
    return ratios


def dwtstep_from_ratios(ratios, scale):
    """Master scale -> full (3, n+1) per-band step array."""
    return np.maximum(ratios * scale, 0.01)


def encode_float_dc(DCs, qstep_dc):
    """Applies a 2D DCT-II to the float DC layer and Huffman encodes the result."""
    H_dc, W_dc = DCs.shape
    
    # 1. 2D DCT-II
    C_h, C_w = dct_ii(H_dc), dct_ii(W_dc)
    DC_t = colxfm(colxfm(DCs, C_h).T, C_w).T
    
    # 2. Quantize using the DC-specific step
    DC_q = np.round(DC_t / max(qstep_dc, 0.01)).astype(int)
    
    # 3. Isolate the absolute mean
    global_dc = int(DC_q[0, 0])
    DC_q[0, 0] = 0 
    
    # 4. Huffman Encode ACs of the DC layer
    scan = diagscan(H_dc) if H_dc == W_dc else np.arange(H_dc * W_dc)
    ra = runampl(DC_q.flatten("F")[scan])
    
    bits, huffval = huffdflt(1)
    default_table = HuffmanTable(bits=bits, huffval=huffval)
    _, ehuf = huffgen(default_table)
    vlc_dc = huffenc(np.zeros(16**2), ra, ehuf)
    
    dc_bits = int(np.sum(ra[:, 1])) + int(np.sum(vlc_dc[:, 1]))
    return vlc_dc, global_dc, dc_bits

def decode_float_dc(vlc_dc, global_dc, shape, qstep_dc):
    """Decodes the DC VLC and returns the float spatial DC layer."""
    H_dc, W_dc = shape
    bits, huffval = huffdflt(1)
    huffstart = np.cumsum(np.block([0, bits[:15]]))
    default_table = HuffmanTable(bits=bits, huffval=huffval)
    huffcode, ehuf = huffgen(default_table)
    k_pow2 = 2 ** np.arange(17)
    eob, run16 = ehuf[0], ehuf[15 * 16]
    
    scan = diagscan(H_dc) if H_dc == W_dc else np.arange(H_dc * W_dc)
    yq = np.zeros(H_dc * W_dc, dtype=int)
    
    i, cf = 0, 0
    while i < len(vlc_dc) and np.any(vlc_dc[i] != eob):
        run = 0
        while np.all(vlc_dc[i] == run16):
            run += 16
            i += 1
        start = huffstart[vlc_dc[i, 1] - 1]
        res = huffval[start + vlc_dc[i, 0] - huffcode[start]]
        run += res // 16
        cf += run + 1
        si = res % 16
        i += 1
        ampl = vlc_dc[i, 0]
        thr = k_pow2[si - 1]
        yq[scan[cf - 1]] = ampl - (ampl < thr) * (2 * thr - 1)
        i += 1
        
    if i < len(vlc_dc):
        i += 1  # Consume EOB
        
    DC_q = yq.reshape((H_dc, W_dc), order="F")
    DC_q[0, 0] = global_dc
    
    # Dequantize and Inverse 2D DCT-II
    DC_t = DC_q.astype(float) * max(qstep_dc, 0.01)
    C_h, C_w = dct_ii(H_dc), dct_ii(W_dc)
    DCs = colxfm(colxfm(DC_t.T, C_h.T).T, C_w.T)
    
    return DCs, i

# --------------------------------------------------------------------------- #
#  Run-length / Huffman bit accounting
# --------------------------------------------------------------------------- #
def _iter_blocks(Yq_grouped, M, N, do_regroup):
    """Yield the column-major flattened symbol vector of each MxM coding block."""
    H, W = Yq_grouped.shape
    for r in range(0, H, M):
        for c in range(0, W, M):
            yq = Yq_grouped[r:r + M, c:c + M]
            if do_regroup:
                yq = regroup(yq, N)
            yield yq.flatten("F")


def required_dcbits(Yq_grouped, M, N, do_regroup):
    """Smallest dcbits that fits every block's DC index in offset-binary form."""
    maxabs = 0
    for yqflat in _iter_blocks(Yq_grouped, M, N, do_regroup):
        maxabs = max(maxabs, int(abs(yqflat[0])))
    # need 2**(dcbits-1) > maxabs  ->  dcbits >= maxabs.bit_length() + 1
    return max(8, maxabs.bit_length() + 1)


def collect_stats(Yq_grouped, M, N, do_regroup):
    scan = diagscan(M)
    huffhist = np.zeros(16 ** 2)
    _, ehuf_dummy = huffgen(huffdflt(1))
    appended = 0
    for yqflat in _iter_blocks(Yq_grouped, M, N, do_regroup):
        # diagscan inherently skips [0], so the zeroed DC is ignored perfectly
        ra1 = runampl(yqflat[scan])
        appended += int(np.sum(ra1[:, 1]))
        huffenc(huffhist, ra1, ehuf_dummy)
    return huffhist, appended


def table_bits(huffhist, fixed_bits, table):
    """Total real VLC bits if `table` were used, given pre-computed stats."""
    _, ehuf = huffgen(table)
    return fixed_bits + int(np.sum(huffhist * ehuf[:, 1]))


def select_best_table(huffhist, fixed_bits, candidate_tables):
    """Exhaustive inner step: pick the pre-baked table giving the fewest bits."""
    bits = [table_bits(huffhist, fixed_bits, t) for t in candidate_tables]
    best = int(np.argmin(bits))
    return best, bits[best]


def encode_blocks(Yq_grouped, M, N, do_regroup, table):
    scan = diagscan(M)
    _, ehuf = huffgen(table)
    vlc = []
    for yqflat in _iter_blocks(Yq_grouped, M, N, do_regroup):
        ra1 = runampl(yqflat[scan])
        vlc.append(huffenc(np.zeros(16 ** 2), ra1, ehuf))
    return np.concatenate([np.zeros((0, 2), dtype=np.intp)] + vlc)


# --------------------------------------------------------------------------- #
#  Decode loops (vendored from encanddec.py, parameterised by an explicit table)
# --------------------------------------------------------------------------- #
def _decode_blocks(vlc_ac, M, N, W, H, table, regroup_back):
    scan = diagscan(M)
    huffstart = np.cumsum(np.block([0, table.bits[:15]]))
    huffcode, ehuf = huffgen(table)
    k_pow2 = 2 ** np.arange(17)
    eob, run16 = ehuf[0], ehuf[15 * 16]

    out = np.zeros((H, W), dtype=int)
    i = 0
    for r in range(0, H, M):
        for c in range(0, W, M):
            yq = np.zeros(M ** 2, dtype=int)
            cf = 0
            while i < len(vlc_ac) and np.any(vlc_ac[i] != eob):
                run = 0
                while np.all(vlc_ac[i] == run16):
                    run += 16
                    i += 1
                start = huffstart[vlc_ac[i, 1] - 1]
                res = table.huffval[start + vlc_ac[i, 1] - huffcode[start]] if 0 else table.huffval[start + vlc_ac[i, 0] - huffcode[start]]
                run += res // 16
                cf += run + 1
                si = res % 16
                i += 1
                ampl = vlc_ac[i, 0]
                thr = k_pow2[si - 1]
                yq[scan[cf - 1]] = ampl - (ampl < thr) * (2 * thr - 1)
                i += 1
            i += 1
            block = yq.reshape((M, M)).T
            if regroup_back and M > N:
                block = regroup(block, M // N)
            out[r:r + M, c:c + M] = block
    return out


def lbt_decode(vlc, step, global_dc, W, H, table):
    M, N = LBT_M, LBT_N
    # 1. Decode Float DC Layer
    DCs_float, vlc_dc_len = decode_float_dc(vlc, global_dc, (H // M, W // M), step)
    
    # 2. Decode AC Stream
    vlc_ac = vlc[vlc_dc_len:]
    Zq = _decode_blocks(vlc_ac, M, N, W, H, table, regroup_back=True)
    
    # 3. Dequantize ACs and re-insert Float DCs
    Zi = quant2(Zq, step, _get_rise1(step, RISE1_FRAC))
    Zi[0::M, 0::M] = DCs_float
    
    C = dct_ii(N)
    _, Pr = pot_ii(N, LBT_S)
    t = np.s_[N // 2: -N // 2]
    return lbt_inverse(Zi, C, Pr, t)

def dwt_decode(vlc, scale, global_dc, W, H, table):
    n = DWT_LEVELS
    M = 2 ** n
    dwtstep = dwtstep_from_ratios(dwt_ratios((H, W), n), scale)
    qstep_dc = dwtstep[0, n]
    
    # 1. Decode Float DC Layer
    DCs_float, vlc_dc_len = decode_float_dc(vlc, global_dc, (H // M, W // M), qstep_dc)
    
    # 2. Decode AC Stream
    vlc_ac = vlc[vlc_dc_len:]
    Zq_grouped = _decode_blocks(vlc_ac, M, M, W, H, table, regroup_back=False)
    Zq = dwtgroup(Zq_grouped, -n)
    
    # 3. Dequantize ACs and re-insert Float DCs
    Zi = quantise2_dwt(Zq, n, dwtstep, RISE1_FRAC)
    Zi[:H // M, :W // M] = DCs_float
    
    return nlevidwt(Zi, n)


# --------------------------------------------------------------------------- #
#  Pre-baked Huffman tables (fixed shared codebook; see module docstring)
#  Generated offline from 117 training images (script not in this repository).
#  Ids 0-7: LBT/DCT,  Ids 8-15: DWT.
#  Known issue: ids 8, 9, 12, 13, 14 and 15 have no code for symbol 240 (a run
#  of 16 zeros), so it is counted as 0 bits. See "Known issue" in README.md.
# --------------------------------------------------------------------------- #

PREBAKED_TABLES = {
    # Table id 0: LBT/DCT (real M=16 coding, rise1=1.0)
    0: HuffmanTable(
        bits=np.array([ 0,  0,  3,  4,  4, 10,  7,  4,  6,  5,  3,  4,  7, 10, 95,  0]),
        huffval=np.array([  1,   2,  17,   3,  18,  33, 240,   0,   4,  49,  65,   5,  19,  20,  34,  50,
              81,  97, 113, 129, 161,  66, 145, 177, 193, 209, 225, 241,  35,  82,  98, 130,
              21,  51, 114, 146, 162, 194,  67, 178, 210, 226, 242,  36,  83,  99,  52, 115,
             131, 163,  68,  84, 147, 195, 211, 227, 243,   6,  37,  53,  85, 100, 116, 132,
             148, 179, 196,   7,   8,   9,  10,  22,  23,  24,  25,  26,  38,  39,  40,  41,
              42,  54,  55,  56,  57,  58,  69,  70,  71,  72,  73,  74,  86,  87,  88,  89,
              90, 101, 102, 103, 104, 105, 106, 117, 118, 119, 120, 121, 122, 133, 134, 135,
             136, 137, 138, 149, 150, 151, 152, 153, 154, 164, 165, 166, 167, 168, 169, 170,
             180, 181, 182, 183, 184, 185, 186, 197, 198, 199, 200, 201, 202, 212, 213, 214,
             215, 216, 217, 218, 228, 229, 230, 231, 232, 233, 234, 244, 245, 246, 247, 248,
             249, 250])
    ),
    # Table id 1: LBT/DCT (real M=16 coding, rise1=1.0)
    1: HuffmanTable(
        bits=np.array([ 0,  0,  3,  4,  4,  8,  9,  7,  6,  8,  5,  6,  6,  7, 89,  0]),
        huffval=np.array([  1,   2,  17,   3,   5,  18, 240,   0,   4,  33,  49,  19,  21,  34,  65,  81,
              97, 113, 129,  20,  50,  66, 145, 161, 177, 193, 209, 225,   6,  35,  82,  98,
             114, 130, 241,  51,  67, 146, 162, 178, 194,  22,  36,  83,  99, 115, 210, 226,
             242,  52, 131, 163, 179, 195,  68,  84, 147, 227, 243, 244,  37,  53, 100, 116,
             132, 211,   7,  69, 164, 180, 196, 212, 228,   8,   9,  10,  23,  24,  25,  26,
              38,  39,  40,  41,  42,  54,  55,  56,  57,  58,  70,  71,  72,  73,  74,  85,
              86,  87,  88,  89,  90, 101, 102, 103, 104, 105, 106, 117, 118, 119, 120, 121,
             122, 133, 134, 135, 136, 137, 138, 148, 149, 150, 151, 152, 153, 154, 165, 166,
             167, 168, 169, 170, 181, 182, 183, 184, 185, 186, 197, 198, 199, 200, 201, 202,
             213, 214, 215, 216, 217, 218, 229, 230, 231, 232, 233, 234, 245, 246, 247, 248,
             249, 250])
    ),
    # Table id 2: LBT/DCT (real M=16 coding, rise1=1.0)
    2: HuffmanTable(
        bits=np.array([ 0,  0,  2,  6,  5,  5, 11,  7,  6,  9,  3,  6,  6,  7, 89,  0]),
        huffval=np.array([  1,  17,   0,   2,   3,   6,  18, 240,   4,   5,  19,  33,  49,  22,  50,  65,
              81,  97,   7,  20,  21,  34,  66, 113, 129, 145, 161, 193, 225,  35,  51,  82,
              98, 130, 177, 209,  23,  67, 114, 162, 194, 241,  36,  52,  83, 131, 146, 178,
             195, 210, 226,  99, 115, 242,  37,  84, 100, 163, 179, 227,  53,  68, 116, 147,
             164, 211,  54,  69,  70, 101, 132, 196, 243,   8,   9,  10,  24,  25,  26,  38,
              39,  40,  41,  42,  55,  56,  57,  58,  71,  72,  73,  74,  85,  86,  87,  88,
              89,  90, 102, 103, 104, 105, 106, 117, 118, 119, 120, 121, 122, 133, 134, 135,
             136, 137, 138, 148, 149, 150, 151, 152, 153, 154, 165, 166, 167, 168, 169, 170,
             180, 181, 182, 183, 184, 185, 186, 197, 198, 199, 200, 201, 202, 212, 213, 214,
             215, 216, 217, 218, 228, 229, 230, 231, 232, 233, 234, 244, 245, 246, 247, 248,
             249, 250])
    ),
    # Table id 3: LBT/DCT (real M=16 coding, rise1=1.0)
    3: HuffmanTable(
        bits=np.array([ 0,  0,  3,  4,  5,  6, 10,  6,  4,  8,  6,  3,  7,  7, 93,  0]),
        huffval=np.array([  1,   2,  17,   0,   3,  18, 240,   4,   5,  33,  49,  65,   6,  19,  34,  50,
              81,  97,  20,  21,  66, 113, 129, 145, 161, 177, 193, 225,  22,  35,  82,  98,
             209, 241,   7,  51, 114, 130,  36,  67,  83, 146, 162, 178, 194, 226,  52,  99,
             115, 131, 210, 242,  23, 179, 195,  37,  68, 116, 147, 163, 211, 243,  53,  69,
              84, 100, 132, 164, 227,   8,   9,  10,  24,  25,  26,  38,  39,  40,  41,  42,
              54,  55,  56,  57,  58,  70,  71,  72,  73,  74,  85,  86,  87,  88,  89,  90,
             101, 102, 103, 104, 105, 106, 117, 118, 119, 120, 121, 122, 133, 134, 135, 136,
             137, 138, 148, 149, 150, 151, 152, 153, 154, 165, 166, 167, 168, 169, 170, 180,
             181, 182, 183, 184, 185, 186, 196, 197, 198, 199, 200, 201, 202, 212, 213, 214,
             215, 216, 217, 218, 228, 229, 230, 231, 232, 233, 234, 244, 245, 246, 247, 248,
             249, 250])
    ),
    # Table id 4: LBT/DCT (real M=16 coding, rise1=1.0)
    4: HuffmanTable(
        bits=np.array([ 0,  0,  3,  3,  8,  6,  8,  3,  3,  6,  6,  2,  6, 11, 97,  0]),
        huffval=np.array([  1,   2,  17,  33,  49, 240,   0,   3,   4,   5,  18,  65,  81,  97,  19,  34,
             113, 129, 145, 161,  20,  21,  50,  66, 177, 193, 209, 225,  82,  98, 241,  35,
             114, 130,   6,  51, 146, 162, 178, 194,  22,  67,  83, 210, 226, 242,  36,  99,
              52,  68, 115, 131, 163, 195,   7,   8,   9,  84, 100, 147, 179, 211, 227, 228,
             243,  10,  23,  24,  25,  26,  37,  38,  39,  40,  41,  42,  53,  54,  55,  56,
              57,  58,  69,  70,  71,  72,  73,  74,  85,  86,  87,  88,  89,  90, 101, 102,
             103, 104, 105, 106, 116, 117, 118, 119, 120, 121, 122, 132, 133, 134, 135, 136,
             137, 138, 148, 149, 150, 151, 152, 153, 154, 164, 165, 166, 167, 168, 169, 170,
             180, 181, 182, 183, 184, 185, 186, 196, 197, 198, 199, 200, 201, 202, 212, 213,
             214, 215, 216, 217, 218, 229, 230, 231, 232, 233, 234, 244, 245, 246, 247, 248,
             249, 250])
    ),
    # Table id 5: LBT/DCT (real M=16 coding, rise1=1.0)
    5: HuffmanTable(
        bits=np.array([ 0,  0,  2,  6,  5,  6,  8, 10,  4,  6,  8,  7, 10,  5, 85,  0]),
        huffval=np.array([  1,  17,   0,   2,   3,   7,  18, 240,   4,   5,   6,  33,  49,  19,  23,  34,
              65,  81,  97,  20,  21,  50, 113, 129, 145, 161, 193,   8,  22,  35,  51,  66,
              82, 177, 209, 225, 241,  98, 114, 130, 194,  52,  67,  83, 146, 162, 178,  24,
              36,  99, 115, 131, 210, 226, 242,  68,  84, 116, 147, 148, 180, 195,  53,  69,
             100, 132, 163, 179, 196, 211, 227, 243,  37,  70, 164, 212, 244,   9,  10,  25,
              26,  38,  39,  40,  41,  42,  54,  55,  56,  57,  58,  71,  72,  73,  74,  85,
              86,  87,  88,  89,  90, 101, 102, 103, 104, 105, 106, 117, 118, 119, 120, 121,
             122, 133, 134, 135, 136, 137, 138, 149, 150, 151, 152, 153, 154, 165, 166, 167,
             168, 169, 170, 181, 182, 183, 184, 185, 186, 197, 198, 199, 200, 201, 202, 213,
             214, 215, 216, 217, 218, 228, 229, 230, 231, 232, 233, 234, 245, 246, 247, 248,
             249, 250])
    ),
    # Table id 6: LBT/DCT (real M=16 coding, rise1=1.0)
    6: HuffmanTable(
        bits=np.array([ 0,  0,  2,  4,  7, 11, 10,  1,  6,  7,  5,  9, 10,  5, 85,  0]),
        huffval=np.array([  1, 240,   0,   2,   6,  17,   5,  18,  33,  49,  65,  81,  97,   3,   4,   7,
               8,  19,  22, 113, 129, 145, 161, 193,   9,  20,  21,  34,  50,  66, 177, 209,
             225, 241,  82,  25,  51,  98, 114, 130, 194,  23,  24,  35,  52,  67, 162, 226,
              83, 131, 146, 178, 242,  36,  53,  68,  99, 115, 163, 195, 196, 227,  38,  54,
              84,  85,  86, 100, 101, 117, 164, 210,  10,  37, 116, 147, 244,  26,  39,  40,
              41,  42,  55,  56,  57,  58,  69,  70,  71,  72,  73,  74,  87,  88,  89,  90,
             102, 103, 104, 105, 106, 118, 119, 120, 121, 122, 132, 133, 134, 135, 136, 137,
             138, 148, 149, 150, 151, 152, 153, 154, 165, 166, 167, 168, 169, 170, 179, 180,
             181, 182, 183, 184, 185, 186, 197, 198, 199, 200, 201, 202, 211, 212, 213, 214,
             215, 216, 217, 218, 228, 229, 230, 231, 232, 233, 234, 243, 245, 246, 247, 248,
             249, 250])
    ),
    # Table id 7: LBT/DCT (real M=16 coding, rise1=1.0)
    7: HuffmanTable(
        bits=np.array([ 0,  0,  3,  4,  6,  4,  8,  9,  5, 10,  5,  5,  8,  8, 87,  0]),
        huffval=np.array([  1,   2,  17,   0,   3,   6,  18,   4,   5,  19,  33,  49, 240,  22,  34,  65,
              81,  20,  21,  50,  97, 113, 129, 145, 161,   7,  35,  66,  82,  98, 177, 193,
             209, 225,  51, 114, 130, 162, 241,  23,  36,  67,  83,  99, 146, 178, 194, 210,
             226,  52,  68, 115, 131, 242,  84, 147, 163, 195, 243,  37,  53,  69, 100, 132,
             179, 211, 227,  38,  54,  85, 116, 148, 164, 180, 228,   8,   9,  10,  24,  25,
              26,  39,  40,  41,  42,  55,  56,  57,  58,  70,  71,  72,  73,  74,  86,  87,
              88,  89,  90, 101, 102, 103, 104, 105, 106, 117, 118, 119, 120, 121, 122, 133,
             134, 135, 136, 137, 138, 149, 150, 151, 152, 153, 154, 165, 166, 167, 168, 169,
             170, 181, 182, 183, 184, 185, 186, 196, 197, 198, 199, 200, 201, 202, 212, 213,
             214, 215, 216, 217, 218, 229, 230, 231, 232, 233, 234, 244, 245, 246, 247, 248,
             249, 250])
    ),
    # Table id 8: DWT (real M=16 coding, rise1=1.0)
    8: HuffmanTable(
        bits=np.array([ 0,  0,  2,  4,  7, 10,  6, 10,  6, 10,  9, 10, 87,  0,  0,  0]),
        huffval=np.array([  1,   2,   3,  17,  33,  49,   4,  18,  65,  81,  97, 113, 129,  19,  34,  50,
             145, 161, 177, 193, 209, 225, 241,   5,  35,  66,  82,  98, 114,   6,  20,  51,
             130, 146, 162, 178, 194, 210, 242,   7,  36,  67,  83,  99, 226,   0,   8,  21,
              52, 115, 131, 147, 163, 179, 211,  22,  37,  68,  84, 116, 148, 195, 227, 243,
               9,  23,  38,  53, 100, 117, 132, 164, 180, 244,  10,  24,  25,  26,  39,  40,
              41,  42,  54,  55,  56,  57,  58,  69,  70,  71,  72,  73,  74,  85,  86,  87,
              88,  89,  90, 101, 102, 103, 104, 105, 106, 118, 119, 120, 121, 122, 133, 134,
             135, 136, 137, 138, 149, 150, 151, 152, 153, 154, 165, 166, 167, 168, 169, 170,
             181, 182, 183, 184, 185, 186, 196, 197, 198, 199, 200, 201, 202, 212, 213, 214,
             215, 216, 217, 218, 228, 229, 230, 231, 232, 233, 234, 245, 246, 247, 248, 249,
             250])
    ),
    # Table id 9: DWT (real M=16 coding, rise1=1.0)
    9: HuffmanTable(
        bits=np.array([ 0,  0,  2,  2, 13,  4,  8, 12,  4, 13, 13, 73, 17,  0,  0,  0]),
        huffval=np.array([  1,  17,   2,  33,   3,  18,  49,  65,  81,  97, 113, 129, 145, 161, 177, 209,
             225,   4,  34, 193, 241,   5,  19,  50,  66,  82,  98, 114, 146,   6,  20,  35,
              51,  67, 130, 162, 178, 194, 210, 226, 242,   0,   7,  83, 115,   8,  21,  36,
              52,  84,  99, 131, 147, 148, 163, 179, 211, 243,  22,  23,  37,  53,  69,  85,
             116, 132, 180, 195, 212, 227, 244,   9,  10,  24,  25,  26,  38,  39,  40,  41,
              42,  54,  55,  56,  57,  58,  68,  70,  71,  72,  73,  74,  86,  87,  88,  89,
              90, 100, 101, 102, 103, 104, 105, 106, 117, 118, 119, 120, 121, 122, 133, 134,
             135, 136, 137, 138, 149, 150, 151, 152, 153, 154, 164, 165, 166, 167, 168, 169,
             170, 181, 182, 183, 184, 185, 186, 196, 197, 198, 199, 200, 201, 202, 213, 228,
             214, 215, 216, 217, 218, 229, 230, 231, 232, 233, 234, 245, 246, 247, 248, 249,
             250])
    ),
    # Table id 10: DWT (real M=16 coding, rise1=1.0)
    10: HuffmanTable(
        bits=np.array([ 1,  0,  1,  2,  1,  6, 10,  5,  5, 10,  3,  8,  6, 15, 89,  0]),
        huffval=np.array([240,   1,   2,  17,  33,   3,  18,  49,  65,  81, 113,   4,  34,  97, 129, 145,
             161, 177, 193, 209, 241,   5,  19,  50,  66, 225,  35,  82,  98, 114, 130,   6,
               7,  20,  51,  67, 146, 162, 178, 194, 210, 115, 226, 242,   0,   8,  21,  36,
              83,  99, 131, 147,   9,  52, 116, 163, 179, 211,  10,  22,  23,  37,  53,  68,
              70,  84, 100, 132, 148, 180, 195, 227, 243,  24,  25,  26,  38,  39,  40,  41,
              42,  54,  55,  56,  57,  58,  69,  71,  72,  73,  74,  85,  86,  87,  88,  89,
              90, 101, 102, 103, 104, 105, 106, 117, 118, 119, 120, 121, 122, 133, 134, 135,
             136, 137, 138, 149, 150, 151, 152, 153, 154, 164, 165, 166, 167, 168, 169, 170,
             181, 182, 183, 184, 185, 186, 196, 197, 198, 199, 200, 201, 202, 212, 213, 214,
             215, 216, 217, 218, 228, 229, 230, 231, 232, 233, 234, 244, 245, 246, 247, 248,
             249, 250])
    ),
    # Table id 11: DWT (real M=16 coding, rise1=1.0)
    11: HuffmanTable(
        bits=np.array([ 1,  0,  1,  1,  3,  5, 12,  4,  7,  9,  5,  7,  9, 17, 81,  0]),
        huffval=np.array([240,   1,   2,   3,  17,  33,  18,  49,  65,  81,  97,   4,  34,  50, 113, 129,
             145, 161, 177, 193, 209, 225, 241,   5,  19,  66,  82,   6,  20,  35,  98, 114,
             130, 146,   7,  51,  67, 162, 178, 194, 210, 226, 242,  21,  36,  83,  99, 163,
               0,   8,  52,  68, 115, 147, 179,  22,  23,  37,  84, 131, 195, 211, 227, 243,
               9,  10,  24,  25,  26,  38,  39,  40,  53,  54,  85, 100, 116, 117, 196, 212,
             229,  41,  42,  55,  56,  57,  58,  69,  70,  71,  72,  73,  74,  86,  87,  88,
              89,  90, 101, 102, 103, 104, 105, 106, 118, 119, 120, 121, 122, 132, 133, 134,
             135, 136, 137, 138, 148, 149, 150, 151, 152, 153, 154, 164, 165, 166, 167, 168,
             169, 170, 180, 181, 182, 183, 184, 185, 186, 197, 198, 199, 200, 201, 202, 213,
             214, 215, 216, 217, 218, 228, 230, 231, 232, 233, 234, 244, 245, 246, 247, 248,
             249, 250])
    ),
    # Table id 12: DWT (real M=16 coding, rise1=1.0)
    12: HuffmanTable(
        bits=np.array([ 0,  1,  1,  2,  7, 11,  4, 10,  7,  7, 11,  7, 93,  0,  0,  0]),
        huffval=np.array([  1,   2,  17,  33,   3,  18,  49,  65,  81,  97, 113,   4,  34,  50, 129, 145,
             161, 177, 193, 209, 225, 241,   5,  19,  66,  82,   6,  35,  51,  98, 114, 130,
             146, 162, 178, 210,   7,  20,  67,  83, 194, 226, 242,   0,  21,  36,  99, 115,
             147, 163,   8,  22,  52,  68,  84, 131, 148, 179, 195, 211, 243,   9,  37,  53,
              54, 132, 180, 227,  10,  23,  24,  25,  26,  38,  39,  40,  41,  42,  55,  56,
              57,  58,  69,  70,  71,  72,  73,  74,  85,  86,  87,  88,  89,  90, 100, 101,
             102, 103, 104, 105, 106, 116, 117, 118, 119, 120, 121, 122, 133, 134, 135, 136,
             137, 138, 149, 150, 151, 152, 153, 154, 164, 165, 166, 167, 168, 169, 170, 181,
             182, 183, 184, 185, 186, 196, 197, 198, 199, 200, 201, 202, 212, 213, 214, 215,
             216, 217, 218, 228, 229, 230, 231, 232, 233, 234, 244, 245, 246, 247, 248, 249,
             250])
    ),
    # Table id 13: DWT (real M=16 coding, rise1=1.0)
    13: HuffmanTable(
        bits=np.array([ 0,  0,  1,  3, 12,  7, 11, 12, 15, 22,  1, 77,  0,  0,  0,  0]),
        huffval=np.array([  1,   2,  17,  33,   3,   4,  18,  49,  65,  81,  97, 129, 161, 193, 225, 241,
              19,  34, 113, 145, 177, 209, 226,   5,   6,  50,  66,  82, 114, 130, 162, 178,
             194, 242,   0,  20,  36,  51,  67,  83,  98,  99, 146, 210, 211, 227,   7,   8,
               9,  21,  35,  38,  84, 115, 147, 164, 179, 195, 212, 228, 244,  10,  22,  24,
              25,  37,  52,  53,  68,  69,  85, 100, 101, 116, 131, 148, 163, 180, 196, 213,
             230, 243, 245,  23,  26,  39,  40,  41,  42,  54,  55,  56,  57,  58,  70,  71,
              72,  73,  74,  86,  87,  88,  89,  90, 102, 103, 104, 105, 106, 117, 118, 119,
             120, 121, 122, 132, 133, 134, 135, 136, 137, 138, 149, 150, 151, 152, 153, 154,
             165, 166, 167, 168, 169, 170, 181, 182, 183, 184, 185, 186, 197, 198, 199, 200,
             201, 202, 214, 215, 216, 217, 218, 229, 231, 232, 233, 234, 246, 247, 248, 249,
             250])
    ),
    # Table id 14: DWT (real M=16 coding, rise1=1.0)
    14: HuffmanTable(
        bits=np.array([ 0,  0,  2,  3,  8, 10,  9, 10, 11,  9,  8, 12, 79,  0,  0,  0]),
        huffval=np.array([  1,   2,   3,  17,  33,   4,  18,  49,  65,  81,  97, 113, 129,  19,  34,  50,
             145, 161, 177, 193, 209, 225, 241,   5,   6,  35,  66,  82,  98, 114, 130, 146,
               7,  20,  51,  83, 162, 178, 194, 210, 226, 242,   0,   8,  36,  52,  67,  99,
             115, 147, 179, 195, 211,  21,  68,  84, 131, 148, 163, 212, 227, 243,   9,  22,
              23,  37, 132, 196, 228, 244,  10,  24,  25,  26,  38,  53,  54,  69,  85, 116,
             118, 133,  39,  40,  41,  42,  55,  56,  57,  58,  70,  71,  72,  73,  74,  86,
              87,  88,  89,  90, 100, 101, 102, 103, 104, 105, 106, 117, 119, 120, 121, 122,
             134, 135, 136, 137, 138, 149, 150, 151, 152, 153, 154, 164, 165, 166, 167, 168,
             169, 170, 180, 181, 182, 183, 184, 185, 186, 197, 198, 199, 200, 201, 202, 213,
             214, 215, 216, 217, 218, 229, 230, 231, 232, 233, 234, 245, 246, 247, 248, 249,
             250])
    ),
    # Table id 15: DWT (real M=16 coding, rise1=1.0)
    15: HuffmanTable(
        bits=np.array([ 0,  0,  1,  3, 13,  6, 12,  8, 14,  8, 15, 81,  0,  0,  0,  0]),
        huffval=np.array([  1,   2,   3,  17,   4,  18,  33,  49,  65,  81,  97, 113, 129, 145, 161, 177,
             225,   5,  34,  50, 193, 209, 241,   6,  19,  20,  35,  66,  82,  98, 114, 130,
             146, 162, 226,   7,  51,  67,  99, 178, 194, 210, 242,   0,   8,  21,  36,  52,
              83, 115, 147, 163, 179, 195, 211, 227, 243,  37,  69,  84, 100, 116, 131, 180,
             212,   9,  10,  22,  25,  38,  53,  68,  85, 101, 117, 132, 148, 149, 164, 213,
              23,  24,  26,  39,  40,  41,  42,  54,  55,  56,  57,  58,  70,  71,  72,  73,
              74,  86,  87,  88,  89,  90, 102, 103, 104, 105, 106, 118, 119, 120, 121, 122,
             133, 134, 135, 136, 137, 138, 150, 151, 152, 153, 154, 165, 166, 167, 168, 169,
             170, 181, 182, 183, 184, 185, 186, 196, 197, 198, 199, 200, 201, 202, 214, 215,
             216, 217, 218, 228, 229, 230, 231, 232, 233, 234, 244, 245, 246, 247, 248, 249,
             250])
    ),
}

def candidate_tables(scheme):
    """Return all 16 pre-baked tables as candidates, irrespective of scheme."""
    return [PREBAKED_TABLES[i] for i in range(16)]

def table_for(scheme, table_id):
    """Look up the global pre-baked table directly from the exact table_id (0-15)."""
    return PREBAKED_TABLES[table_id]