"""Encoder for the SF2 competition entry.

`encode` runs two sub-schemes (LBT and 4-level DWT) on the image, optimises each
to fill the bit budget, and returns whichever reconstructs with the lower RMS.
See competition/common.py for the overall strategy and header design.
"""

from typing import Tuple

import numpy as np
from cued_sf2_lab.dct import dct_ii
from cued_sf2_lab.laplacian_pyramid import quant1
from cued_sf2_lab.lbt import pot_ii

from .common import (
    BIT_BUDGET,
    DC_OFFSET,
    DWT_LEVELS,
    HEADER_TOTAL_BITS,
    LBT_M,
    LBT_N,
    LBT_S,
    QSTEP_FRAC_BITS,
    RISE1_FRAC,
    SCHEME_DWT,
    SCHEME_LBT,
    Header,
    HeaderType,
    _get_rise1,
    apply_frequency_cutoff,
    candidate_tables,
    collect_stats,
    dwt_ratios,
    dwtgroup,
    dwtstep_from_ratios,
    encode_blocks,
    encode_float_dc,
    lbt_forward,
    nlevdwt,
    quantise1_dwt,
    select_best_table,
)
from .decoder import decode

# brentq search bracket for the quantiser scaling parameter, and a safety margin
# (bits) left below the budget to absorb fixed-point rounding of qstep.
Q_LO, Q_HI = 1.0, 1000.0


def header_bits(header: HeaderType) -> int:
    """scheme 1 + table_id 3 + qstep 16 + global_dc 16 = 36 bits."""
    return HEADER_TOTAL_BITS


def _optimise_scheme(
    Y_float: np.ndarray, scheme: int, virtual_budget: int
) -> Tuple[np.ndarray, Header, int]:
    """Inner core: finds the best qstep and Huffman table for a specific cut transform."""
    H, W = Y_float.shape
    cands = candidate_tables(scheme)
    target_vlc = virtual_budget - HEADER_TOTAL_BITS

    # Setup structural parameters (Transforms are already done!)
    if scheme == SCHEME_LBT:
        M, N, do_regroup = LBT_M, LBT_N, True
        ratios = None
    else:
        n = DWT_LEVELS
        M, N, do_regroup = 2**n, 2**n, False
        ratios = dwt_ratios((H, W), n)

    def evaluate_grid_point(k):
        q = k / (1 << QSTEP_FRAC_BITS)
        Y_mod = Y_float.copy()

        if scheme == SCHEME_LBT:
            DCs = Y_mod[0::M, 0::M].copy()
            qstep_dc = q
        else:
            DCs = Y_mod[: H // M, : W // M].copy()
            qstep_dc = dwtstep_from_ratios(ratios, q)[0, n]

        vlc_dc, global_dc, dc_bits = encode_float_dc(DCs, qstep_dc)

        if scheme == SCHEME_LBT:
            Y_mod[0::M, 0::M] = 0.0
            Yq = quant1(Y_mod, q, _get_rise1(q, RISE1_FRAC)).astype(int)
        else:
            Y_mod[: H // M, : W // M] = 0.0
            dwtstep = dwtstep_from_ratios(ratios, q)
            Yq = quantise1_dwt(Y_mod, n, dwtstep, RISE1_FRAC)
            Yq = dwtgroup(Yq, n)

        huffhist, fixed_ac = collect_stats(Yq, M, N, do_regroup)
        best_id, best_ac_bits = select_best_table(huffhist, fixed_ac, cands)

        return Yq, vlc_dc, global_dc, dc_bits, best_id, best_ac_bits, q

    # Discrete Binary Search over the exact fixed-point grid
    grid = 1 << QSTEP_FRAC_BITS
    k_lo = int(Q_LO * grid)
    k_hi = int(Q_HI * grid)

    best_k = k_hi
    best_stats = None

    while k_lo <= k_hi:
        k_mid = (k_lo + k_hi) // 2
        stats = evaluate_grid_point(k_mid)
        total_vlc_bits = stats[3] + stats[5]

        if total_vlc_bits <= target_vlc:
            best_k = k_mid
            best_stats = stats
            k_hi = k_mid - 1
        else:
            k_lo = k_mid + 1

    if best_stats is None:
        best_stats = evaluate_grid_point(best_k)

    Yq, vlc_dc, global_dc, dc_bits, best_id, best_ac_bits, q = best_stats

    table = cands[best_id]
    vlc_ac = encode_blocks(Yq, M, N, do_regroup, table)
    vlc_total = np.concatenate([vlc_dc, vlc_ac])
    real_bits = int(np.sum(vlc_total[:, 1]))

    header = Header(scheme=scheme, table_id=best_id, qstep=q, global_dc=global_dc)
    return vlc_total, header, real_bits


def _run_outer_search(
    Y_base: np.ndarray, scheme: int, Xf: np.ndarray, Xc: np.ndarray
) -> Tuple[np.ndarray, Header, int, float, float]:
    """Binary searches virtual budget; inner loop sweeps lambda cutoffs at each budget point."""
    v_lo = BIT_BUDGET
    v_hi = BIT_BUDGET + 2000

    best_vlc, best_header = None, None
    best_actual_bits = -1
    best_rms = float("inf")
    best_lam = 0.0

    lambdas_to_test = [
        0.0,
        0.005,
        0.01,
        0.02,
        0.03,
        0.04,
        0.05,
        0.07,
        0.10,
        0.15,
        0.20,
        0.25,
        0.30,
    ]

    for _ in range(14):
        if v_lo > v_hi:
            break

        v_mid = (v_lo + v_hi) // 2

        # At this virtual budget, sweep all lambdas and pick best RMS
        best_this_round = None
        prev_zeros = -1

        for lam in lambdas_to_test:
            Y_cut = apply_frequency_cutoff(Y_base, scheme, lam)
            current_zeros = np.count_nonzero(Y_cut == 0.0)
            if current_zeros == prev_zeros:
                continue
            prev_zeros = current_zeros

            vlc, header, real_bits = _optimise_scheme(
                Y_cut, scheme, virtual_budget=v_mid
            )
            actual_total = real_bits + HEADER_TOTAL_BITS

            if actual_total <= BIT_BUDGET:
                Z = decode(vlc, header)
                rms = float(np.std(Xf - Z))
                if best_this_round is None or rms < best_this_round["rms"]:
                    best_this_round = {
                        "rms": rms,
                        "vlc": vlc,
                        "header": header,
                        "bits": actual_total,
                        "lam": lam,
                        "real_bits": real_bits,
                    }

        if best_this_round is not None:
            # This virtual budget fits — keep best RMS result from this round
            if best_this_round["rms"] < best_rms:
                best_rms = best_this_round["rms"]
                best_actual_bits = best_this_round["bits"]
                best_vlc = best_this_round["vlc"]
                best_header = best_this_round["header"]
                best_lam = best_this_round["lam"]

            if best_this_round["bits"] == BIT_BUDGET:
                break

            v_lo = v_mid + 1
        else:
            v_hi = v_mid - 1

    # Fallback
    if best_vlc is None:
        vlc, header, real_bits = _optimise_scheme(
            Y_base, scheme, virtual_budget=BIT_BUDGET
        )
        Z = decode(vlc, header)
        best_vlc, best_header = vlc, header
        best_actual_bits = real_bits + HEADER_TOTAL_BITS
        best_rms = float(np.std(Xf - Z))
        best_lam = 0.0

    return best_vlc, best_header, best_actual_bits, best_rms, best_lam


def encode(X: np.ndarray) -> Tuple[np.ndarray, HeaderType]:
    Xc = X.astype(float) - DC_OFFSET
    Xf = X.astype(float)

    # Forward transform once per scheme
    candidates = []
    for scheme in (SCHEME_LBT, SCHEME_DWT):
        if scheme == SCHEME_LBT:
            C = dct_ii(LBT_N)
            Pf, _ = pot_ii(LBT_N, LBT_S)
            t = np.s_[LBT_N // 2 : -LBT_N // 2]
            Y_base = lbt_forward(Xc, C, Pf, t)
        else:
            Y_base = nlevdwt(Xc, DWT_LEVELS)

        vlc, header, bits, rms, lam = _run_outer_search(Y_base, scheme, Xf, Xc)
        candidates.append((bits <= BIT_BUDGET, rms, vlc, header, lam, scheme))

    candidates.sort(key=lambda c: (not c[0], c[1]))
    _, winning_rms, vlc, header, winning_lam, winning_scheme = candidates[0]
    print(
    f"[encode] Selected {'LBT' if winning_scheme == SCHEME_LBT else 'DWT'} with lambda={winning_lam:.2f}, rms={winning_rms:.3f}"
    )
    return vlc, header
