# Lossy Image Codec: 12.8× compression at 5 kB per image

A complete lossy codec for 256 × 256 greyscale images, built for the Cambridge Engineering SF2 image processing competition. Every image must fit in **40,960 bits (5 kB) including the header**, a compression ratio of 12.8. Entries are judged on subjective visual quality first, with RMS error as the tie-breaker.

**Result: 2nd place on RMS error and visual quality.**

![Original images (top) and reconstructions at 5 kB (bottom)](docs/results.png)

*Top: originals. Bottom: decoded from at most 40,960 bits each.*

**[Read the full report (PDF)](docs/Image%20Processing%20Report.pdf)** for the rate-distortion curves, parameter sweeps and detail crops behind each design choice.

## Highlights

- **Two transforms, chosen per image.** Every image is coded with both a lapped biorthogonal transform (LBT) and a 4-level wavelet transform (DWT). The reconstruction with the lower RMS error is kept, at a cost of one header bit.
- **A 37-bit header.** A fixed codebook of 16 Huffman tables, trained offline with k-means on 117 images, replaces a 1,424-bit custom table with a 4-bit selector.
- **A free high-frequency cut-off.** The encoder tunes it per image, and the decoder never needs to know its value.
- **Rate control on the true coded size.** The search fills the budget to within 0 to 40 bits without exceeding it.
- **Parameters re-tested at the real budget.** Several choices that were best at a compression ratio of about 3 stopped being best at 12.8.

## How it works

```mermaid
flowchart TB
    subgraph ENC["Encoder"]
        direction LR
        X["Image"] --> L["LBT"] --> BL["Back end and rate search"] --> S{"Keep the lower RMS"}
        X --> D["4-level DWT"] --> BD["Back end and rate search"] --> S
    end
    ENC --> F["Huffman codes and 37-bit header"] --> DEC
    subgraph DEC["Decoder"]
        direction LR
        T["Look up Huffman table"] --> DC["Decode DC layer"] --> AC["Decode and dequantise AC"] --> M["Re-insert DC"] --> I["Inverse LBT or DWT"] --> Z["Decoded image"]
    end
```

The encoder runs both transforms through the same back end:

1. **Transform.** The LBT is a pre-filter across block boundaries followed by an 8 × 8 DCT, which suppresses the blocking a plain DCT shows at low bitrates. The DWT is a 4-level LeGall 5/3 tree.
2. **DC layer.** The 16 × 16 field of block DC values is coded separately from the AC coefficients, using its own 2-D DCT and Huffman stage. This helps the DWT most, because its low-frequency subband holds all of its low-frequency content.
3. **High-frequency cut-off.** A fraction λ of the highest frequencies is set to zero, which frees bits for a finer quantiser step elsewhere. Thirteen values of λ are tried per image.
4. **Dead-zone quantiser.** The central bin is twice the normal width, so more small coefficients become zero. DWT subbands get individual step sizes that equalise their contribution to the error.
5. **Entropy coding.** Coefficients are grouped into 16 × 16 blocks, scanned diagonally, then run-length and Huffman coded in the style of baseline JPEG. All 16 tables are tried and the cheapest is used.
6. **Rate control.** An inner binary search finds the quantiser step. An outer search adjusts a virtual bit budget so that the real coded size lands just under the limit.

The decoder is a single deterministic pass. The header tells it which Huffman table and inverse transform to use, so it does no searching.

### Header

| Field | Bits | Purpose |
| --- | ---: | --- |
| `scheme` | 1 | LBT or DWT |
| `table_id` | 4 | Which of the 16 Huffman tables was used |
| `qstep` | 16 | Quantiser step, with 8 fractional bits |
| `global_dc` | 16 | Overall mean term of the DC layer |
| **Total** | **37** | |

The image size, λ and the Huffman tables are not sent. The size is fixed, zeroed coefficients simply decode as zeros, and the tables are built into both the encoder and decoder.

## Results

These are the results as submitted. RMS is the standard deviation of the error after conversion to 8-bit pixels.

| Image | Transform | Table | RMS | PSNR (dB) | Total bits |
| --- | --- | ---: | ---: | ---: | ---: |
| Lighthouse | LBT | 14 | **7.140** | 31.06 | 40,946 |
| Bridge | DWT | 12 | **11.564** | 26.87 | 40,959 |
| Flamingo | DWT | 14 | **9.939** | 28.18 | 40,920 |
| Competition (unseen) | LBT | 14 | **11.215** | 27.13 | 40,960 |

These totals benefit from a bit-accounting error found after the competition. See [Known issue](#known-issue-zero-length-huffman-code) for corrected figures.

### Design choices tested at the budget

RMS error at 40,960 bits, lower is better. These experiments used an earlier version of the coder, before the separate DC layer and the cut-off were added, so the values are higher than the final results.

| Parameter | Setting | Lighthouse | Bridge | Flamingo |
| --- | --- | ---: | ---: | ---: |
| LBT block size | 4 × 4 | 8.93 | 12.96 | 12.53 |
| | **8 × 8** | **7.34** | **11.81** | **10.98** |
| DWT levels | 3 | 8.27 | 12.26 | 10.59 |
| | **4** | **7.72** | **12.07** | **10.54** |
| | 5 | 7.84 | 12.17 | 10.75 |
| Dead-zone threshold | 0.5 × step (uniform) | 7.81 | 12.53 | 11.14 |
| | **1.0 × step** | **7.34** | **11.81** | **10.54** |
| | 1.5 × step | 7.49 | 11.91 | 10.68 |

At lower compression, 4 × 4 blocks and five wavelet levels had looked better. Both rankings reversed at the competition budget.

## Quick start

```bash
git clone https://github.com/ao561/image_compression_codec.git
cd image_compression_codec
pip install -r requirements.txt
```

```python
import numpy as np
from competition import encode, decode, header_bits
from cued_sf2_lab.familiarisation import load_mat_img

X, _ = load_mat_img('lighthouse.mat', img_info='X')
vlc, header = encode(X)
Z = decode(vlc, header)

total_bits = int(vlc[:, 1].sum()) + header_bits(header)   # 40,946
pixels = np.clip(Z, 0, 255).astype(np.uint8)
rms = np.std(X.astype(float) - pixels)                    # 7.140
```

Encoding is an exhaustive search and takes around 45 seconds per image on a recent laptop. Decoding takes well under a second. [`example.ipynb`](example.ipynb) runs the same steps and shows the output.

### Repository layout

| Path | Contents |
| --- | --- |
| [`competition/encoder.py`](competition/encoder.py) | Transform selection and rate control |
| [`competition/decoder.py`](competition/decoder.py) | Decoder entry point |
| [`competition/common.py`](competition/common.py) | Transforms, quantisers, DC layer, entropy coding and Huffman tables |
| [`docs/`](docs) | Full report and results figure |
| `*.mat` | Test images |

The scripts used to train the Huffman tables and run the parameter sweeps are not included.

## Limitations and future work

### Known issue: zero-length Huffman code

Six of the 16 Huffman tables (8, 9, 12, 13, 14 and 15) have no code for the zero-run-length symbol, which represents a run of 16 zeros. The coder therefore counts that symbol as zero bits. Decoding still works here because the stream is held as an array of `(code, length)` pairs, but these streams could not be decoded from a packed bitstream.

All the submitted results use an affected table. Limiting the encoder to the ten complete tables gives:

| Image | RMS as submitted | RMS with complete tables | JPEG at no more than 5 kB |
| --- | ---: | ---: | ---: |
| Lighthouse | 7.140 | 7.264 | 9.172 |
| Bridge | 11.564 | 11.725 | 12.792 |
| Flamingo | 9.939 | 10.676 | 12.184 |

With complete tables, Bridge selects the LBT instead of the DWT. JPEG files were made with Pillow at the highest quality that fits in 5,120 bytes, including JPEG's own file headers. The code and report are left as submitted. The proper fix is to retrain the affected tables with the missing symbol included.

### Other directions

- **Perceptual selection.** Choosing the transform and λ with a measure such as SSIM, instead of RMS, would better match judging by eye. This is the most promising next step.
- **Arithmetic coding.** This would avoid the inefficiency of Huffman coding when one symbol is very common.
- **Other image sizes.** The decoder assumes 256 × 256 pixels, so supporting other sizes means adding dimensions to the header.

## Credits

Built by Amaan Omar and Ibrahim (Group 1) for the Cambridge SF2 module.

- **Amaan:** the two-transform architecture, the Huffman codebook, the DC layer, the fixed-point quantiser grid, the header design and the parameter experiments.
- **Ibrahim:** the per-image high-frequency cut-off, refinements to the DC layer, corrections to several parameters, and input on the k-means clustering, which was implemented together.
- **Together:** testing and final integration.

The codec uses [`cued_sf2_lab`](https://github.com/sigproc/cued_sf2_lab) for basic transform and JPEG operations. The repository scaffolding, dev container and test images come from the course template, © 2022 Signal Processing and Communications Laboratory.

Released under the [MIT License](LICENSE).
