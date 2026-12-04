"""Step 1: read the DICOM headers -- without the pixel data.

Only the tags listed in ``config/rules.yaml`` under ``tags:`` are read, through
SimpleITK. On a large data set on a network drive that is the difference
between minutes and hours, because the pixels are almost the whole volume.

Nothing here decides anything. What the values mean is settled in ``rules.py``.
"""
import logging
import os

import numpy as np
import pandas as pd
import SimpleITK as sitk


def fix_umlauts(value: str) -> str:
    """Repair umlauts that SimpleITK hands over as surrogate characters.

    SimpleITK passes the tag bytes through, Python decodes them as UTF-8 with
    ``surrogateescape``: the Latin-1 byte 0xE4 ("ä") becomes U+DCE4. No text
    rule matches that, and it cannot be written to a UTF-8 CSV. Without this
    repair "Hand schräg rechts" has neither view nor side -- 78 hand images
    in this cohort.

    So the bytes are decoded again: UTF-8 first (ISO_IR 192), else Latin-1
    (ISO_IR 100, what the German devices deliver). Clean text stays as it is.
    """
    if not any("\udc80" <= c <= "\udcff" for c in value):
        return value
    raw = value.encode("utf-8", "surrogateescape")
    try:
        return raw.decode("utf-8")
    except UnicodeDecodeError:
        return raw.decode("latin-1")


def extract_metadata(file_path: str, tag_map: dict):
    """The configured tags of one file, or ``None`` if it is no readable DICOM."""
    try:
        reader = sitk.ImageFileReader()
        reader.SetFileName(file_path)
        reader.LoadPrivateTagsOn()
        reader.ReadImageInformation()
    except Exception as e:
        logging.getLogger("Preprocessing").warning(
            f"not read: {file_path}: {type(e).__name__}: {e}")
        return None

    entry = {}
    for column, tag in tag_map.items():
        if not reader.HasMetaDataKey(tag):
            entry[column] = np.nan
            continue
        value = fix_umlauts(reader.GetMetaData(tag)).strip()
        entry[column] = value if value else "emptystr"

    entry["filename_old"] = os.path.basename(file_path)
    entry["filepathname_old"] = file_path
    return entry


def scan_metadata(input_dir, tags, log) -> pd.DataFrame:
    """Read the header of every file below ``input_dir``.

    No suffix filter, because raw data often has no ``.dcm`` suffix. Serial
    ``os.walk``, because a parallel walk over sshfs silently misses folders.
    """
    files = sorted(os.path.join(dp, f)
                   for dp, _, names in os.walk(input_dir)
                   for f in names if not f.startswith("."))
    log.info(f"files found: {len(files)}")

    entries = [m for f in files if (m := extract_metadata(f, tags))]
    df = pd.DataFrame(entries)
    if df.empty:
        raise SystemExit(f"No readable DICOMs under {input_dir}")

    log.info(f"headers read: {len(df)} of {len(files)}")
    if len(df) < len(files):
        log.info(f"  {len(files) - len(df)} files skipped (not readable as DICOM), paths above")
    return df
