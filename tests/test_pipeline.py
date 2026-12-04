"""A whole run over sample_data -- the files there cover every special case.

The sample files are not part of the repository (they are patient radiographs), so
these tests skip unless someone put their own DICOMs into tests/sample_data. The rules
themselves are covered without any data by test_rules.py.
"""
import logging
from pathlib import Path

import pandas as pd
import pydicom
import pytest

from dicom_extremities_preprocessor import header, pipeline, pixels, rules, write

SAMPLES = Path(__file__).resolve().parent / "sample_data"

# The assertions name these files, another sample set would fail them.
pytestmark = pytest.mark.skipif(
    not all((SAMPLES / f"raw_{i:02d}.dcm").is_file() for i in range(1, 9)),
    reason="sample set raw_01..raw_08.dcm not in tests/sample_data",
)


@pytest.fixture(scope="module")
def result(tmp_path_factory):
    out = tmp_path_factory.mktemp("run")
    pipeline.run(SAMPLES, out, bodypart="H", views=("dp", "oblique"))
    return out


@pytest.fixture(scope="module")
def steps(tmp_path_factory):
    """Steps 1-4 without the pairing, so that images without a counterpart stay."""
    out = tmp_path_factory.mktemp("steps")
    cfg, log = rules.load_rules(), logging.getLogger("test")
    df = rules.categorize(header.scan_metadata(SAMPLES, cfg["tags"], log), cfg)
    for view in ("dp", "oblique"):
        sel = pixels.detect_bilateral(rules.select(df, view=view), cfg, log)
        write.write_processed(sel, out / "dicoms" / view, log)
    return out


def written(out):
    return sorted(p.name for p in (out / "dicoms").rglob("*.dcm"))


def test_every_written_file_has_a_real_side_and_is_monochrome2(steps):
    names = written(steps)
    assert names, "nothing written"
    for name in names:
        _, _, bodypart, side, _, photometric, _ = name.removesuffix(".dcm").split("_", 6)
        assert (bodypart, side, photometric[:4]) == ("H", side, "MTwo")
        assert side in ("L", "R")


def test_the_wrist_image_is_not_in_the_output(steps):
    assert not [n for n in written(steps) if n.startswith("752_")]


def test_monochrome1_is_inverted_and_renamed(steps):
    ds = pydicom.dcmread(steps / "dicoms" / "dp" / "1_20200202_H_L_dp_MTwo_0.dcm")
    assert ds.PhotometricInterpretation == "MONOCHROME2"

    source = pydicom.dcmread(SAMPLES / "raw_01.dcm")
    assert source.PhotometricInterpretation == "MONOCHROME1"
    assert ds.pixel_array.mean() != pytest.approx(source.pixel_array.mean())


def test_the_bilateral_image_becomes_two_halves(steps):
    source = pydicom.dcmread(SAMPLES / "raw_03.dcm")
    assert pixels.shows_two_hands(source.pixel_array, rules.load_rules()["bilateral"])

    half = pydicom.dcmread(steps / "dicoms" / "oblique"
                           / "2_20200101_H_L_oblique_MTwo_0_split.dcm")
    assert half.Columns == source.Columns // 2
    assert half.Rows == source.Rows


def test_the_single_landscape_hand_is_left_whole(steps):
    assert not pixels.shows_two_hands(pydicom.dcmread(SAMPLES / "raw_02.dcm").pixel_array,
                                      rules.load_rules()["bilateral"])
    assert "2_20200101_H_R_oblique_MTwo_0.dcm" in written(steps)


def test_pairs_hold_one_row_per_case(result):
    pairs = pd.read_csv(result / "csvs" / "pairs.csv")
    assert list(pairs.columns) == ["pat_id", "study_date", "laterality_new",
                                   "file_dp", "file_oblique", "status"]
    assert len(pairs) == len(pairs.drop_duplicates(
        ["pat_id", "study_date", "laterality_new"]))
    complete = pairs[pairs["status"] == "complete"]
    assert complete[["file_dp", "file_oblique"]].notna().all(axis=None)


def test_the_source_folder_is_untouched(tmp_path):
    before = {p.name: p.stat().st_mtime for p in SAMPLES.glob("*.dcm")}
    pipeline.run(SAMPLES, tmp_path, bodypart="H", views=("dp",))
    assert {p.name: p.stat().st_mtime for p in SAMPLES.glob("*.dcm")} == before


def test_command_line_writes_images_and_pairs(tmp_path):
    pipeline.main(["--input", str(SAMPLES), "--output", str(tmp_path)])

    pairs = pd.read_csv(tmp_path / "csvs" / "pairs.csv")
    complete = pairs[pairs["status"] == "complete"]
    kept = {*complete["file_dp"], *complete["file_oblique"]}
    assert kept and written(tmp_path) == sorted(kept)


def test_run_refuses_a_target_with_images(result):
    # old images would stay next to the new ones and be counted with them
    with pytest.raises(SystemExit, match="already holds images"):
        pipeline.run(SAMPLES, result, bodypart="H", views=("dp", "oblique"))
