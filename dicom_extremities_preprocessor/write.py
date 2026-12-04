"""Step 4: write every selected image as a standardized single hand.

Standardized means MONOCHROME2, a left hand (right hands are mirrored) and one
hand per file (bilateral images are cut in half). The source is only read; the
changes happen on the copy in memory.
"""
from collections import defaultdict
from pathlib import Path

import pandas as pd
import pydicom

from .pixels import cut_half, decompress, invert_monochrome, mirror_right_to_left
from .rules import rebuild_filename


def sides_to_write(row, done):
    """The hands to write from this image.

    A single hand gives its own side. A bilateral image gives only the sides
    this visit does not have yet from a single image -- that is why bilateral
    images are written last.
    """
    if row["laterality_new"] != "B":
        return [row["laterality_new"]]
    return sorted({"L", "R"} - done[(row["pat_id"], row["study_date"])])


def written_row(row, side):
    """The table row of one written hand: real side, MONOCHROME2, file name."""
    out = row.copy()
    out["laterality_new"] = side
    out["IsMirrored"] = side == "R"
    if out["photometric_interpretation_new"] == "MOne":
        out["photometric_interpretation_new"] = "MTwo"
    suffix = "_split" if row["laterality_new"] == "B" else ""
    out["filename_new_dupl"] = rebuild_filename(out) + suffix
    out["filename_written"] = out["filename_new_dupl"] + ".dcm"
    return out


def standardized_image(row, side):
    """Read the source and turn it into one left hand, bone bright."""
    ds = decompress(pydicom.dcmread(row["filepathname_old"]))
    if row["photometric_interpretation_new"] == "MOne":
        ds = invert_monochrome(ds)
    if row["laterality_new"] == "B":
        ds = cut_half(ds, side)
    if side == "R":
        ds = mirror_right_to_left(ds)
    return ds


def set_header(ds, out):
    """Write the derived categories back into the header."""
    ds.BodyPartExamined = out["bodypart_new"]
    ds.ViewPosition = out["view_position_new"]
    ds.Laterality = out["laterality_new"]
    ds.ReferringPhysicianName = out["filename_new_dupl"]
    return ds


def write_processed(sel, output_dicoms, log) -> pd.DataFrame:
    """Write the images of ``sel`` flat into ``output_dicoms``; one row per file."""
    output_dicoms = Path(output_dicoms)
    output_dicoms.mkdir(parents=True, exist_ok=True)
    is_bilateral = sel["laterality_new"] == "B"
    ordered = pd.concat([sel[~is_bilateral], sel[is_bilateral]])

    done = defaultdict(set)          # (pat_id, study_date) -> sides written
    rows, errors = [], 0
    for n, (_, row) in enumerate(ordered.iterrows(), 1):
        for side in sides_to_write(row, done):
            out = written_row(row, side)
            try:
                ds = set_header(standardized_image(row, side), out)
                ds.save_as(str(output_dicoms / out["filename_written"]))
            except Exception as e:   # one broken file must not end the run
                log.warning(f"error on {row['filepathname_old']}: {type(e).__name__}: {e}")
                errors += 1
                continue
            rows.append(out)
            done[(row["pat_id"], row["study_date"])].add(side)
        if n % 200 == 0:
            log.info(f"  {n}/{len(ordered)} processed")

    log.info(f"written {len(rows)}, errors {errors}")
    if not rows:
        return pd.DataFrame(columns=[*sel.columns, "IsMirrored", "filename_written"])
    return pd.DataFrame(rows)
