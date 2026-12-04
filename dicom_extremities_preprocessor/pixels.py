"""Everything that changes or inspects the pixel data.

The counterpart to ``header.py``, which never reads a pixel. Two things happen
here that the header cannot answer:

* whether two hands lie on one image -- no tag says so, so it is decided on the
  image (``shows_two_hands``, step 3b)
* the standardisation itself -- MONOCHROME1 inverted, right hands mirrored,
  bilateral images cut in half (used by ``write.py``, step 4)
"""
import numpy as np
import pandas as pd
import pydicom

from .rules import rebuild_filename


# ------------------------------------------------------------- Standardisation

def invert_monochrome(ds):
    """MONOCHROME1 into MONOCHROME2 -- bone bright instead of dark."""
    max_value = (2 ** ds.BitsStored) - 1
    ds.PixelData = (max_value - ds.pixel_array).tobytes()
    ds.PhotometricInterpretation = "MONOCHROME2"
    return ds


def mirror_right_to_left(ds):
    """Mirror a right hand so that it lies like a left one."""
    ds.PixelData = np.flip(ds.pixel_array, axis=1).tobytes()
    return ds


def decompress(ds):
    """Unpack compressed pixels before they are changed.

    If ds.PixelData is set anew without adjusting the transfer syntax, the
    result is a file that claims to be compressed but holds raw bytes --
    unreadable. Only affects devices that store compressed.
    """
    try:
        if ds.file_meta.TransferSyntaxUID.is_compressed:
            ds.decompress()
    except (AttributeError, KeyError):
        pass
    return ds


def cut_half(ds, side):
    """Keep the left or the right half of a bilateral image."""
    pixel = ds.pixel_array
    middle = pixel.shape[1] // 2
    half = pixel[:, middle:] if side == "R" else pixel[:, :middle]
    ds.Rows, ds.Columns = half.shape
    ds.PixelData = half.tobytes()
    return ds


# ------------------------------------------------------------ Bilateral images

def shows_two_hands(pixel, thresholds) -> bool:
    """Do two hands lie on this image, separated by a gap?

    The share of bright pixels is averaged over the columns, which gives a
    profile over the image width. A single hand leaves one connected block in
    that profile, two hands leave two blocks with a dark gap between them.

    ``thresholds`` is the ``bilateral`` block of ``rules.yaml``; it works on
    three levels and is coarse on purpose -- all that matters is telling one
    block of tissue from two:

        min_brightness    pixel    is this pixel tissue?
        min_column_fill   column   does this column hold enough tissue?
        min_block_width   block    is this block wide enough to be a hand?
        min_gap           gap      is this gap wide enough to part two hands?

    Expects MONOCHROME2 (bone bright). Downscaling is done by stride -- enough
    for a column statistic and much faster on 2000x1700 px.
    """
    a = pixel.astype(np.float32)
    step = max(1, int(np.ceil(max(a.shape) / 400)))
    a = a[::step, ::step]

    lo, hi = np.percentile(a, [2, 98])
    if hi <= lo:                          # uniform image, nothing to see
        return False
    a = np.clip((a - lo) / (hi - lo), 0, 1)

    # The threshold grows with the image: on images with a bright background a
    # fixed value is not enough.
    share = (a > max(thresholds["min_brightness"], float(np.percentile(a, 60)))).mean(axis=0)
    width = len(share)
    window = max(3, width // 40)
    smoothed = np.convolve(share, np.ones(window) / window, mode="same")

    blocks, start = [], None
    for i, occupied in enumerate(smoothed > thresholds["min_column_fill"]):
        if occupied and start is None:
            start = i
        elif not occupied and start is not None:
            blocks.append((start, i))
            start = None
    if start is not None:
        blocks.append((start, width))

    # Narrow blocks are labeling markers and the like, narrow gaps are gaps
    # between fingers -- neither may count as a second hand.
    wide = [b for b in blocks if (b[1] - b[0]) / width > thresholds["min_block_width"]]
    merged: list[tuple[int, int]] = []
    for b in wide:
        if merged and (b[0] - merged[-1][1]) / width < thresholds["min_gap"]:
            merged[-1] = (merged[-1][0], b[1])
        else:
            merged.append(b)
    return len(merged) >= 2


def detect_bilateral(sel, rules, log) -> pd.DataFrame:
    """Set bilateral images wrongly listed as a single hand to "B".

    Runs between selection and writing: only then does ``write_processed``
    split them like any other bilateral image. Pixels are read for the few
    landscape candidates only -- 55 of 8,032 images in this cohort.
    """
    cfg = rules["bilateral"]
    sel = sel.copy()
    ratio = (pd.to_numeric(sel["columns"], errors="coerce")
             / pd.to_numeric(sel["rows"], errors="coerce"))
    candidates = sel[(ratio > cfg["min_aspect_ratio"])
                     & sel["laterality_new"].isin(["L", "R"])]

    hits = []
    for i, row in candidates.iterrows():
        try:
            pixel = pydicom.dcmread(row["filepathname_old"]).pixel_array
            if row["photometric_interpretation_new"] == "MOne":
                pixel = pixel.max() - pixel
            if shows_two_hands(pixel, cfg):
                hits.append(i)
        except Exception as e:
            log.warning(f"two-hand check failed for "
                        f"{row['filename_old']}: {type(e).__name__}: {e}")

    log.info(f"  {len(candidates)} landscape images checked, "
             f"{len(hits)} show two hands and get split")
    if hits:
        sel.loc[hits, "laterality_new"] = "B"
        sel.loc[hits, "filename_new_dupl"] = (
            sel.loc[hits].apply(rebuild_filename, axis=1))
    return sel
