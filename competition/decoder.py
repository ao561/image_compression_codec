""" Decoder for the SF2 competition entry.

Looks up the pre-baked Huffman table named in the header and reconstructs the
image with the matching sub-scheme (LBT or DWT). See competition/common.py.
"""
import numpy as np

from .common import (
    DC_OFFSET,
    SCHEME_LBT,
    HeaderType,
    dwt_decode,
    lbt_decode,
    table_for,
)


def decode(vlc: np.ndarray, header: HeaderType) -> np.ndarray:
    """Reconstruct the image from the VLC stream and header."""
    table = table_for(header.scheme, header.table_id)
    
    if header.scheme == SCHEME_LBT:
        Zc = lbt_decode(vlc, header.qstep, header.global_dc, 256, 256, table)
    else:
        Zc = dwt_decode(vlc, header.qstep, header.global_dc, 256, 256, table)
        
    return Zc + DC_OFFSET