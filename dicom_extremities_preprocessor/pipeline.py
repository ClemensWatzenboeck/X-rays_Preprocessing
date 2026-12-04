"""The processing steps, in order.

    1. read the header of every file           header.scan_metadata
    2. derive categories, build file names     rules.categorize
    3. filter by body part / view              rules.select
    3b. detect bilateral images on the image   pixels.detect_bilateral
    4. standardize the pixels and store them   write.write_processed
    5. pair PA and oblique into cases          build_pairs

Only step 3b looks at pixels: no header says whether two hands lie on an image.
What is decided, is decided in ``rules.py`` and ``config/rules.yaml``.

    python -m dicom_extremities_preprocessor --input <raw> --output <target>
"""
import argparse
import datetime
import json
import logging
from pathlib import Path

import pandas as pd

from .header import scan_metadata
from .pixels import detect_bilateral
from .rules import RULES, categorize, load_rules, select
from .write import write_processed


def setup_logger(output_dir) -> logging.Logger:
    """Log to the console (INFO) and to a file in the output folder (DEBUG)."""
    path = Path(output_dir) / datetime.datetime.now().strftime("pipeline_%Y%m%d_%H%M%S.log")
    log = logging.getLogger("Preprocessing")
    log.setLevel(logging.INFO)
    log.handlers.clear()          # a second run() would otherwise log everything twice
    log.propagate = False         # and the root logger would print it once more
    for handler in (logging.StreamHandler(), logging.FileHandler(path)):
        handler.setFormatter(logging.Formatter(
            "%(asctime)s - %(name)s - %(levelname)s - %(message)s"))
        log.addHandler(handler)
    return log


KEY = ["pat_id", "study_date", "laterality_new"]


def build_pairs(dfs_by_view: dict, log) -> pd.DataFrame:
    """One row per case (pat_id, study_date, side) with the written file of
    every view (empty if missing) and ``status`` complete/incomplete.

    Runs after writing: bilateral images get their real sides L and R only there.
    """
    pairs = pd.DataFrame(columns=KEY)
    for view, df in dfs_by_view.items():
        written = df if len(df) else pd.DataFrame(columns=KEY + ["filename_written"])
        # A hand can have several images of one view at one visit (repeats,
        # duplicates): take the first by file name.
        first = (written.sort_values("filename_written").groupby(KEY, as_index=False)
                 .first()[KEY + ["filename_written"]])
        pairs = pairs.merge(first.rename(columns={"filename_written": f"file_{view}"}),
                            on=KEY, how="outer")

    cols = [f"file_{v}" for v in dfs_by_view]
    complete = pairs[cols].notna().all(axis=1)
    pairs["status"] = complete.map({True: "complete", False: "incomplete"})
    log.info(f"pairing: {int(complete.sum())} complete of "
             f"{len(pairs)} (pat_id, study_date, side) cases")
    for c in cols:
        log.info(f"  {c}: {int(pairs[c].notna().sum())} present")
    return pairs.sort_values(KEY).reset_index(drop=True)


def drop_incomplete(written_by_view, pairs, dicom_dir, log):
    """Delete every written image of an incomplete case, repeats included."""
    complete = set(pairs.loc[pairs["status"] == "complete", KEY].itertuples(index=False))
    removed = [dicom_dir / v / row["filename_written"]
               for v, df in written_by_view.items() for _, row in df.iterrows()
               if tuple(row[KEY]) not in complete]
    for path in removed:
        path.unlink()
    log.info(f"{len(removed)} images without a counterpart removed "
             f"({int((pairs['status'] != 'complete').sum())} incomplete cases)")


def run(input_dir, output_dir, rules=None, bodypart="H",
        views=("dp", "oblique")) -> Path:
    """The whole chain; writes ``dicoms/<view>/``, ``csvs/`` (every step plus
    ``pairs.csv``), ``provenance.json`` and a log below ``output_dir``.

    Cases with a missing view are removed, so that the PA baseline and the
    fusion model train on the same cases.
    """
    input_dir, output_dir = Path(input_dir), Path(output_dir)
    if not input_dir.is_dir():
        raise SystemExit(f"source folder not found: {input_dir}")

    csv_dir, dicom_dir = output_dir / "csvs", output_dir / "dicoms"
    if any(dicom_dir.rglob("*.dcm")):
        raise SystemExit(f"target already holds images, choose an empty one: {dicom_dir}")
    csv_dir.mkdir(parents=True, exist_ok=True)
    log = setup_logger(output_dir)
    start = datetime.datetime.now()

    log.info(f"source: {input_dir}, target: {output_dir}")
    cfg = load_rules(rules)

    df = scan_metadata(input_dir, cfg["tags"], log)
    df.to_csv(csv_dir / "step1_metadata_df.csv", index=False)

    df2 = categorize(df, cfg, log)
    df2.to_csv(csv_dir / "step2_categories.csv", index=False)

    written_by_view = {}
    for v in views:
        sel = select(df2, log, bodypart=bodypart, view=v)
        sel = detect_bilateral(sel, cfg, log)
        sel.to_csv(csv_dir / f"step3_selected_{v}.csv", index=False)
        written_by_view[v] = write_processed(sel, dicom_dir / v, log)
        written_by_view[v].to_csv(csv_dir / f"step4_written_{v}.csv", index=False)

    pairs = build_pairs(written_by_view, log)
    pairs.to_csv(csv_dir / "pairs.csv", index=False)

    drop_incomplete(written_by_view, pairs, dicom_dir, log)

    # without this file the data state cannot be traced back later
    complete = int((pairs["status"] == "complete").sum())
    provenance = {
        "created": start.isoformat(timespec="seconds"),
        "source": str(input_dir),
        "rules": str(rules or RULES),
        "files_read": int(len(df)),
        "files_written": {v: len(list((dicom_dir / v).glob("*.dcm"))) for v in views},
        "cases_complete": complete,
    }
    (output_dir / "provenance.json").write_text(json.dumps(provenance, indent=2))
    log.info(f"done -- {complete} complete cases in {dicom_dir}")
    return dicom_dir


def main(argv=None):
    p = argparse.ArgumentParser(description="Raw hand DICOMs -> standardized, paired views.")
    p.add_argument("--input", required=True, help="raw data folder, searched recursively")
    p.add_argument("--output", required=True, help="target folder")
    p.add_argument("--views", default="dp,oblique", help="comma separated (default: dp,oblique)")
    a = p.parse_args(argv)
    run(a.input, a.output, views=tuple(v.strip() for v in a.views.split(",")))


if __name__ == "__main__":
    main()
