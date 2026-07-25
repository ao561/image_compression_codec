# Lossy Image Codec — 12.8× compression at 5 kB/image

A complete lossy image codec for $256 \times 256$ greyscale images, built for the Cambridge SF2 image-processing competition. Every image must fit in **40,960 bits (5 kB) including the header** — a compression ratio of **12.8** — and entries are judged on subjective visual quality, with RMS error as the tie-breaker.

**Result: 2nd place on RMS error and visual quality.**

The central idea is to commit to neither transform: every image is coded by *both* a lapped biorthogonal transform and a 4-level wavelet, and the better reconstruction is kept for the cost of a single header bit. Around that sits a dead-zone quantiser, a decoupled float DC layer, a per-image high-frequency cut-off that costs no header bits at all, a Huffman codebook baked offline from 117 training images, and a three-level rate search that fills the budget to within 0–40 bits without ever exceeding it.

| image | scheme | table | RMS | total bits |
| --- | --- | --- | --- | --- |
| lighthouse | LBT | 14 | **7.140** | 40,946 |
| bridge | DWT | 12 | **11.564** | 40,959 |
| flamingo | DWT | 14 | **9.939** | 40,920 |
| competition (unseen) | LBT | 14 | **11.215** | 40,960 |

*Python · NumPy · lapped DCT · wavelets · Huffman coding · k-means*

📄 **[Full report](docs/Image%20Processing%20Report.pdf)** — rate–distortion curves, the parameter sweeps behind every design choice, and reconstructed-image comparisons.

### Running it

```bash
pip install -r requirements.txt
```

```python
from competition import encode, decode, header_bits
from cued_sf2_lab.familiarisation import load_mat_img

X, _ = load_mat_img('lighthouse.mat', img_info='X')
vlc, header = encode(X)
Z = decode(vlc, header)
total_bits = int(vlc[:, 1].sum()) + header_bits(header)   # <= 40,960
```

The full design document follows.

---

## 1. Objective and constraints

The objective is to compress $256 \times 256$ greyscale images to a size of at most $40,960$ bits, which corresponds to $5$ kilobytes, per image, including the header, while achieving the best decoded quality. Judging is based on subjective quality first, with the root-mean-square error, calculated as $\text{std}(X - Z)$, as the tiebreaker. The grader calls three functions automatically, which are encode, decode, and header_bits, and the signatures of these functions must not be changed. The competition counts the actual variable-length code bits, which are calculated as $\sum \text{vlc}[:, 1]$, plus the header, rather than the entropy estimate. Our optimisation targets this true coded size.

## 2. Architecture overview — a super-scheme

For each image, we run two complete sub-schemes and keep whichever reconstructs with the lower root-mean-square error within the budget. The first sub-scheme is LBT, which is a lapped biorthogonal transform consisting of a POT pre-filter and an $8 \times 8$ DCT. The second sub-scheme is DWT, which is a four-level LeGall $5/3$ discrete wavelet transform. Both sub-schemes feed a common back end that includes dead-zone quantisation, an optional per-image high-frequency cut-off, a float DC layer coded separately, coding block grouping into $16 \times 16$ blocks, diagonal scanning, and JPEG-style run-length coding with Huffman coding. The chosen scheme is recorded in a single header bit. LBT performs better on structural content such as the lighthouse and bridge images, whereas DWT performs better on smoother content such as the flamingo image. Selecting the better sub-scheme for each image is safer than committing to one, costs one header bit, and is recommended in the brief.

## 3. Encode pipeline

For each image, the encoder performs the following operations for each sub-scheme:

First, it computes the forward transform once. For LBT, this is the POT pre-filter followed by an $8 \times 8$ DCT. For DWT, this is a four-level discrete wavelet transform.

Second, it performs a two-level search to find the operating point that minimises the root-mean-square error within the bit budget.

The outer loop runs a binary search over a virtual budget ranging from $40,960$ to $42,960$ bits. Because the estimated bit count and the actual variable-length code size can differ slightly, aiming at a virtual budget above $40,960$ bits allows the encoder to push the actual total size as close as possible to the budget of $40,960$ bits without exceeding it.

The inner loop, at each virtual budget step, sweeps a frequency-cut-off parameter $\lambda$ through thirteen candidates: $0.0$, $0.005$, $0.01$, $0.02$, $0.03$, $0.04$, $0.05$, $0.07$, $0.10$, $0.15$, $0.20$, $0.25$, and $0.30$.

For each $\lambda$, the encoder zeroes the highest frequency coefficients in the transform domain using a frequency metric. For LBT, the metric is $y + x$ within each $8 \times 8$ block, tiled across the image. For DWT, the metric is $\max(y, x)$. It then runs the quantiser search.

The quantiser search performs a discrete binary search over the fixed-point grid of the quantiser-scaling parameter. This parameter is the step size $q$ for LBT or the master scale $q$ for DWT, and the grid has $256$ divisions per unit because the fractional part is stored in eight bits. The search range for the grid index is from $256$ to $256,000$.

At each grid point, the encoder extracts the DC subband, which has size $16 \times 16$. For LBT, the DC subband comprises the coefficients at row and column indices that are multiples of sixteen. For DWT, it comprises the top-left $16 \times 16$ subband.

The encoder then DCT-transforms, quantises, and Huffman-encodes the DC subband, isolating the overall mean as a sixteen-bit integer, and then zeroes the DC positions in the main transform array.

Next, the AC coefficients are quantised using a dead-zone quantiser. For LBT, a uniform step size $q$ is applied. For DWT, the step sizes are scaled for each subband according to equal-energy ratios multiplied by the master scale $q$.

The encoder then groups the quantised indices into $16 \times 16$ blocks, scans them diagonally, and counts the run-length Huffman bits for all sixteen pre-baked tables, picking the table that yields the minimum total bit count.

After the search over the grid index terminates, the encoder produces the actual AC VLC stream using the best table, prepends the DC VLC stream, and returns the total VLC array along with a header.

Finally, the encoder decodes the reconstructed image for each valid configuration to measure the actual root-mean-square error, keeping the configuration that minimises this error. It then compares LBT and DWT, selecting the sub-scheme with the lower root-mean-square error.

## 4. Decode pipeline

The decoder reconstructs the image using the following sequence:

First, it retrieves the pre-baked Huffman table indicated by the scheme and table identifier fields in the header.

Second, it decodes the DC VLC stream from the beginning of the VLC array to reconstruct the float DC layer. The decoder performs run-length and Huffman decoding to recover the DCT coefficients, replaces the overall mean with the exact global mean from the header, and then performs a dequantisation and an inverse two-dimensional DCT of type two to reconstruct the $16 \times 16$ float DC subband.

Third, it decodes the AC VLC stream to recover the AC quantisation indices. The decoder performs run-length and Huffman decoding, filling the $16 \times 16$ blocks in diagonal scan order. For LBT, these indices are regrouped back to their original spatial positions. For DWT, these indices are ungrouped using the inverse of the grouping operation.

Fourth, the AC indices are dequantised using a dead-zone dequantiser. For LBT, the dequantisation step size is the value in the header. For DWT, the subband dequantisation step sizes are computed by multiplying the equal-energy ratios by the master scale in the header.

Fifth, the decoder re-inserts the float DC subband into the corresponding DC positions, overwriting the placeholder zeroes in the transform array.

Sixth, the decoder applies the inverse transform. For LBT, this consists of an inverse DCT followed by a POT post-filter across the block boundaries. For DWT, this is a four-level inverse discrete wavelet transform.

Finally, the decoder adds the DC offset of $128.0$ to reconstruct the final spatial greyscale image. The image dimensions are assumed to be $256 \times 256$ pixels, which is a fixed constant in the decoder and is therefore not transmitted.

## 5. The two transforms

### LBT

The LBT uses a POT pre-filter applied across block boundaries with an interior slice starting at index $N/2$ and ending at index $-N/2$, where $N$ is the block size of $8$. A separable $8 \times 8$ DCT is then applied. The inverse transform applies the inverse DCT followed by the POT post-filter. The POT pre-filter borrows signal across block edges, which suppresses blocking artefacts that typically occur with a standard DCT at low bitrates.

The scaling factor $s$ is set to $\sqrt{2}$. Experimental data from the interim report shows that compression performance peaks when the scaling factor is between $1.4$ and $\sqrt{2}$, yielding a compression ratio of $3.42$, and declines when the scaling factor is increased further, dropping to a compression ratio of $3.11$ when the scaling factor is $2$. Thus, the value of $\sqrt{2}$ represents the established optimum and is the laboratory default.

### DWT

The DWT uses a four-level LeGall $5/3$ wavelet tree. There is no sample expansion. After grouping with the dwtgroup function, the subbands are arranged into $16 \times 16$ blocks with the DC subband placed in the top-left, so that the same diagonal scan and Huffman coding back end can be applied.

## 6. Quantisation

### Equal-MSE allocation for DWT

The step size of each DWT subband is scaled by a factor of $1 / \sqrt{E_i}$, where $E_i$ is the energy that a unit impulse in subband $i$ deposits in the reconstructed image. This energy is computed in the impulse_energies function. This weighting ensures coarse step sizes for shallow high-frequency bands and fine step sizes for the deep low-frequency band. A single master scale multiplies these ratios and serves as the parameter tuned by the search.

### Centre-clipped dead-zone quantiser

The quantiser uses a dead-zone defined by $|x| < q$, where $q$ is the step size, which creates a central bin width of $2q$. Because most high-frequency coefficients consist of near-zero noise, widening the central bin forces more coefficients to zero, which produces cheap run-length codes while preserving resolution for larger coefficients.

The dead-zone rise parameter rise1 is set to $1.0$, which is the step size. This value was determined by sweeping the rise parameter fraction across the test images. The root-mean-square error results for different rise fractions are:

| rise fraction | lighthouse image | bridge image | flamingo image |
| --- | --- | --- | --- |
| $0.5$ | $7.808$ | $12.526$ | $11.145$ |
| $0.75$ | $7.399$ | $11.899$ | $10.591$ |
| $1.0$ | $7.340$ | $11.813$ | $10.541$ |
| $1.25$ | $7.412$ | $11.842$ | $10.585$ |
| $1.5$ | $7.493$ | $11.915$ | $10.702$ |

The rise fraction of $1.0$ produces the lowest root-mean-square error for all images. It is fixed in both the encoder and decoder, meaning it incurs no header cost.

## 7. Per-image high-frequency cut-off

The apply_frequency_cutoff function zeroes out the highest-frequency coefficients prior to quantisation. The fraction of coefficients zeroed is determined by the parameter $\lambda$.

For DWT, the frequency metric is $\max(y, x)$, which forms concentric L-bands matching the DWT layout.

For LBT, the frequency metric is $y + x$ within each $8 \times 8$ block, tiled across the image to mirror the diagonal scan progression.

The function keeps the lowest-frequency fraction, which corresponds to $1 - \lambda$, and forces the rest to zero.

Zeroing the highest frequencies frees bits because they are represented as efficient zero-run lengths, allowing the search to select a finer step size for the surviving coefficients. The optimum value of $\lambda$ depends on the image, so it is swept per image and selected based on the root-mean-square error. Crucially, the parameter $\lambda$ costs no header bits because the zeroed coefficients are reconstructed as zeroes by the decoder anyway.

## 8. Block grouping and scanning

The AC coefficients are coded in $16 \times 16$ blocks. For LBT, the four $8 \times 8$ DCT sub-blocks are regrouped. For DWT, the subbands are grouped using the dwtgroup function. The DC term is placed at row zero, column zero, and the AC terms are read in diagonal scan order using the diagscan function, which clusters low frequencies first so that long zero runs fall at the end of the block.

The block size $M$ is set to $16$. A block size of $16$ results in $255$ AC coefficients per block and $256$ coding blocks across the image, which limits the number of DC fields. A block size of $8$ would quadruple the DC and header overhead, which dominates at this bitrate. Therefore, the larger coding block size of $16$ is better.

## 9. Float DC layer

The DC coefficient carries the average brightness of each block and is the most important coefficient. It is coded separately and precisely, decoupled from the coarse AC quantiser, using the encode_float_dc and decode_float_dc functions.

First, the block DC coefficients are gathered into a $16 \times 16$ DC image. For DWT, this is the $16 \times 16$ low-frequency subband. For LBT, this is the $16 \times 16$ grid of coding-block DC coefficients.

Second, a two-dimensional DCT of type two is applied to the DC image. The resulting coefficients are quantised using the DC-specific step size. For LBT, the step size is the main step size $q$. For DWT, the step size is the low-frequency step size.

Third, the overall mean coefficient, which is the DC-of-DC coefficient, is stored as a sixteen-bit integer in the header under the global_dc field. The other AC coefficients of the DC image are Huffman-encoded using the default Huffman table, which is a fixed shared codebook and therefore costs no header bits.

Fourth, the DC positions are zeroed in the main transform array prior to AC quantisation, so that the AC stream contains only AC coefficients. The decoder reconstructs the float DC coefficients and re-inserts them at the DC positions.

This decoupled coding provides much higher precision for the DC coefficients than a coarse step size would, resulting in a large improvement for DWT because its low-frequency subband represents its entire low-frequency component.

A known limitation of this approach is that for LBT, the DC layer uses a stride of $16$, which means it only codes twenty-five per cent of the $1024$ DC coefficients of the $8 \times 8$ blocks. The remaining seventy-five per cent are coded as coarse AC coefficients. Extending this to a stride of $8$ to cover the full DC field would improve the root-mean-square error by approximately $0.04$, but this encountered a run-length encoding bug in the DC codec when applied to the $32 \times 32$ layer size. Resolving this is left as future work.

## 10. Run-length and Huffman coding

The AC coding follows the standard JPEG style, where each non-zero AC coefficient is represented by a run-length and amplitude symbol. The run-length represents the number of preceding zeroes up to fifteen, with a zero-run-length escape code used for longer runs. This is Huffman-coded and followed by raw magnitude bits. An end-of-block symbol terminates each block. The DC coefficient is not included in this stream, as it is handled separately by the float DC layer.

## 11. Rate control

The quantiser-scaling parameter is found by a discrete binary search over a fixed-point grid with eight fractional bits, which matches the sixteen-bit grid used in the header. This ensures that the step size is bit-identical between the encoder and decoder. The outer virtual-budget search adjusts for the small difference between the estimated bit count and the actual variable-length code size, which ensures that the total size stays just below $40,960$ bits, guaranteeing that the budget is filled without being exceeded.

## 12. Huffman tables

An optimal Huffman table designed for a specific image must be transmitted to the decoder, which would require $1,424$ bits, representing about $3.5\%$ of the budget.

To avoid this overhead, a fixed codebook of sixteen pre-baked tables is built into both the encoder and decoder, and the encoder transmits only a four-bit selector called table_id in the header. These tables were designed offline by running the coding path at the target bitrate across $117$ training images, clustering the normalised run-length and amplitude AC histograms using the k-means algorithm with eight clusters per sub-scheme, and generating Huffman tables for each cluster centroid. The encoder exhaustively evaluates all sixteen tables for each image and selects the table that produces the minimum bit count.

This pre-baked approach produces a bit count that is about $6,400$ bits lower than the default JPEG table and is within $1,000$ bits of the per-image optimal table, while saving the $1,424$ bits required to transmit an optimal table.

## 13. Header design and bit accounting

| field | bits | purpose |
| --- | --- | --- |
| scheme | $1$ | Selects between LBT and DWT |
| table_id | $4$ | Selects one of the sixteen pre-baked tables |
| qstep | $16$ | Quantiser step or scale stored on an eight-bit fractional grid |
| global_dc | $16$ | True global mean of the float DC layer |
| **total** | $37$ |  |

The image size is not transmitted because every image is $256 \times 256$ pixels, which is a fixed constant in the decoder.

The frequency-cut-off parameter $\lambda$ is not transmitted because it only zeroes coefficients, which are decoded as zeroes.

The Huffman tables themselves are not transmitted because they form a fixed shared codebook built into both the encoder and decoder, meaning only the four-bit selector is charged.

## 14. Parameter summary

| parameter | value | selection method | justification |
| --- | --- | --- | --- |
| scheme | LBT or DWT | Selected per image to minimise root-mean-square error | Combines the strengths of both transforms |
| qstep | Discrete grid index | Selected per image via binary search | Fills the bit budget |
| $\lambda$ | Swept per image | Selected per image to minimise root-mean-square error | Trades high-frequency detail for finer quantisation with no header cost |
| table_id | $0$ to $15$ | Exhaustive search over all sixteen tables | Selects the best pre-baked table |
| global_dc | Exact integer | Selected per image | Preserves precise overall brightness |
| LBT block size $N$ | $8$ | Fixed | Optimal for this bitrate |
| LBT coding block size $M$ | $16$ | Fixed | Minimises DC and block grouping overhead |
| LBT scaling factor $s$ | $\sqrt{2}$ | Fixed | Optimal for lapped transforms |
| DWT levels | $4$ | Fixed | Optimal for this bitrate |
| DWT allocation | Equal-energy | Fixed | Distributes noise evenly |
| rise1 | $1.0$ | Fixed | Optimal dead-zone width |
| Image size | $256 \times 256$ | Fixed | Saves header bits |

## 15. Experimental log

A recurring finding is that parameter optima identified at lower compression ratios do not transfer to the competition bitrate of $5$ kilobytes. Every structural choice was re-verified at the competition budget.

The block size of the LBT was evaluated. Although a block size of $4$ was optimal at lower compression ratios, it performs worse at the competition bitrate, yielding a root-mean-square error of $8.93$ on the lighthouse image compared to $7.34$ for a block size of $8$. Thus, the block size of $8$ was retained.

The number of DWT levels was evaluated. Four levels performed better than three or five levels across all three test images, so four levels were retained.

The dead-zone rise fraction was swept, and a fraction of $1.0$ was found to be optimal.

Decoupled DC coding, which represents the DC coefficients as a precise float layer, performed better than hierarchical DC coding. This provides a large improvement for DWT because its low-frequency subband represents the entire low-frequency component of the image.

A per-image high-frequency cut-off swept and selected based on root-mean-square error provides an improvement without requiring any header bits.

Increasing the number of pre-baked tables from four to eight per scheme, corresponding to sixteen tables in total and a four-bit selector, allows the exhaustive search to match each image better, which offsets the one-bit header increase.

Using a finer fixed-point grid of eight fractional bits along with the virtual-budget search fills the budget to within a few bits.

## 16. Results

The performance of the algorithm on the three canonical test images, with a header size of $37$ bits, is:

| image | scheme | table | RMS | total bits |
| --- | --- | --- | --- | --- |
| lighthouse | LBT | 14 | **7.140** | 40,946 |
| bridge | DWT | 12 | **11.564** | 40,959 |
| flamingo | DWT | 14 | **9.939** | 40,920 |
| competition (unseen) | LBT | 14 | **11.215** | 40,960 |

All three test images fill the budget to within $40$ bits of the limit of $40,960$ bits. The decoupled DC coding, high-frequency cut-off, and sixteen-table codebook improved the performance compared to previous versions.

The bridge image selects DWT despite the structural experiments of Section 15 marginally favouring LBT: the float DC layer is a larger gain for the dedicated low-frequency subband of the DWT, which reverses the narrow LBT lead.

On the unseen competition image the two-level search filled the budget exactly, at $40,923$ variable-length code bits plus the $37$-bit header. The entry placed **2nd on RMS error** and **visual quality**, confirming that the design generalises and is not over-fitted to the three known images.

## 17. Code map

* **`common.py`**: constants and the `Header` class; forward and inverse transforms, which are `lbt_forward`, `lbt_inverse`, `nlevdwt`, and `nlevidwt`; quantisation functions, which are `quantise1_dwt`, `quantise2_dwt`, `_get_rise1`, `impulse_energies`, and `dwt_ratios`; the frequency cut-off function `apply_frequency_cutoff`; the DC codec functions `encode_float_dc` and `decode_float_dc`; AC coding functions, which are `collect_stats`, `table_bits`, `select_best_table`, `encode_blocks`, `_decode_blocks`, `lbt_decode`, and `dwt_decode`; the pre-baked tables `PREBAKED_TABLES`, `candidate_tables`, and `table_for`.
* **`encoder.py`**: the `header_bits` function, the scheme optimiser `_optimise_scheme` which performs the discrete step-size search, the outer search `_run_outer_search` which performs the virtual-budget and frequency-cut-off sweep, and the main `encode` function.
* **`decoder.py`**: the `decode` function.

## 18. Limitations and future work

The LBT DC layer uses a stride of $16$, which codes only twenty-five per cent of the block DC coefficients precisely. Extending this to a stride of $8$ to cover the full DC field would improve the root-mean-square error by approximately $0.04$, but this requires resolving a run-length encoding bug in the DC codec for the $32 \times 32$ layer size first.

Using arithmetic coding instead of Huffman coding would eliminate the Huffman coding redundancy of about $0.08$ bits per symbol, but this represents a substantial change and Huffman coding is recommended in the brief.

Using a perceptual error measure instead of the root-mean-square error to select the scheme and frequency cut-off is the most promising remaining direction, as judging is based on subjective quality first.

The decoder assumes a fixed image size of $256 \times 256$ pixels. While this is safe for the competition because every image is $256 \times 256$ pixels, the image dimensions would need to be included in the header to generalise the algorithm to other resolutions.

## 19. Contributions and attribution

Built for the Cambridge SF2 module competition (Group 1). I developed the super-scheme architecture, the pre-baked Huffman codebook, the float DC layer, the fixed-point qstep grid, the header design, and the parameter-sweep harness. My teammate Ibrahim contributed the per-image high-frequency cut-off, refinements to the float DC layer implementation, and fixes to several parameter issues. Testing and final integration were carried out jointly.

The codec depends on [`cued_sf2_lab`](https://github.com/sigproc/cued_sf2_lab) for primitive operations: the transforms `dct_ii`, `dwt` and `pot_ii`, and the JPEG helpers `huffgen`, `runampl` and `diagscan`. The repository scaffolding derives from the course template, MIT-licensed © 2022 Signal Processing and Communications Laboratory; the codec itself is released under the same licence.
