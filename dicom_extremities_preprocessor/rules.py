"""Derive body part, side and view from the DICOM header.

What is decided about an image is decided here and in ``config/rules.yaml``;
``pipeline.py`` only runs the steps.

The headers are incomplete and partly plain wrong. Three findings from a tag
inventory over the whole cohort (17,038 files):

1. ``ViewPosition`` lies for hands. Zither/Norgaard images carry ``AP``, so
   the tag claims PA. ``LLO``/``RLO`` never occur for hands, only for feet.
2. ``BodyPartExamined`` is often a station default. Foot, knee and cervical
   spine images carry ``HAND`` here.
3. 27 % of the images have no ``ViewPosition`` tag at all.

Hence the priorities in ``categorize``:

    body part   free text beats tag
    view        free text for hands, tag otherwise
    side        tag first, then free text
"""
import logging
from pathlib import Path

import pandas as pd
import yaml

from .matching import coalesce, count_conflicts, first_match, match_tag, normalize_text

RULES = Path(__file__).parent / "config" / "rules.yaml"

# Free text fields, most reliable first: the series description names the
# single image, the study description only the whole visit.
TEXT_FIELDS = ("series_description", "study_description")
CATEGORIES = ["bodypart_new", "laterality_new", "view_position_new",
              "photometric_interpretation_new"]
NAME_PARTS = ["pat_id", "study_date"] + CATEGORIES


def load_rules(path=None) -> dict:
    """Load the rule set (default: the bundled ``config/rules.yaml``)."""
    with open(path or RULES, encoding="utf-8") as f:
        return yaml.safe_load(f)


def bodypart(df, text, rules, log) -> pd.Series:
    """H, F or O: free text beats tag (finding 2), hands without joints are O."""
    from_tag = match_tag(df, "body_part_examined", rules["bodypart"]["tag"])
    from_text = coalesce(*(first_match(text[f], rules["bodypart"]["text"])
                           for f in TEXT_FIELDS))
    conflicts = count_conflicts(from_tag, from_text)
    if conflicts:
        log.info(f"body part: {conflicts} images where the free text "
                 f"contradicts the tag -- the free text wins")
    part = coalesce(from_text, from_tag).map({"foot": "F", "hand": "H", "other": "O"})

    # Wrist, forearm, single fingers: tagged HAND, but without the joints
    # that are scored.
    no_joint = "|".join(rules["hand"]["no_joint_image"])
    drop = part.eq("H") & pd.concat(
        [text[f].str.contains(no_joint, regex=True, na=False) for f in TEXT_FIELDS],
        axis=1).any(axis=1)
    if drop.any():
        log.info(f"{int(drop.sum())} images without a whole hand "
                 f"(wrist/forearm/finger) taken out of the hand category")
    return part.mask(drop, "O")


def laterality(df, text, rules) -> pd.Series:
    """L, R or B: Laterality tag, else ViewPosition (LL/RLO...), else free text."""
    labels = rules["laterality"]
    return coalesce(match_tag(df, "laterality", labels["tag"]),
                    match_tag(df, "view_position", labels["view_tag"]),
                    first_match(text["series_description"], labels["text"]))


def view(df, text, is_hand, rules, log) -> pd.Series:
    """dp, oblique or lat: free text first for hands (finding 1), else the tag.

    Only the series description counts: the study description names the whole
    visit ("Hand dp Zitherstellung" = both views were taken) and would mark
    its dp images as oblique too.
    """
    from_tag = match_tag(df, "view_position", rules["view"]["tag"])
    from_text = first_match(text["series_description"], rules["view"]["text"])
    if rules["hand"]["lat_is_oblique"]:
        # For hands the text "lat"/"seitl." is the oblique view (see rules.yaml);
        # ViewPosition LL/RL stays a true lateral view.
        lat = is_hand & from_text.eq("lat")
        from_text = from_text.mask(lat, "oblique")
        if lat.any():
            log.info(f"{int(lat.sum())} hand images with 'lat'/'seitl.' counted as oblique")
    result = coalesce(from_tag, from_text).where(~is_hand, coalesce(from_text, from_tag))
    conflicts = count_conflicts(from_tag[is_hand], from_text[is_hand])
    if conflicts:
        log.info(f"view: {conflicts} hand images where ViewPosition "
                 f"contradicts the free text -- the free text wins")
    return result


def categorize(df: pd.DataFrame, rules: dict, log=None) -> pd.DataFrame:
    """Add the four category columns and ``filename_new``; "NaN" if unknown."""
    log = log or logging.getLogger(__name__)
    df = df.copy()
    text = {f: df[f].map(normalize_text) if f in df else pd.Series("", index=df.index)
            for f in TEXT_FIELDS}
    df["bodypart_new"] = bodypart(df, text, rules, log)
    df["laterality_new"] = laterality(df, text, rules)
    df["view_position_new"] = view(df, text, df["bodypart_new"].eq("H"), rules, log)
    df["photometric_interpretation_new"] = match_tag(
        df, "photometric_interpretation", rules["photometric"]["tag"])

    df[CATEGORIES] = df[CATEGORIES].fillna("NaN")
    df["filename_new"] = df[NAME_PARTS].astype(str).agg("_".join, axis=1)
    log.info("categories derived: " + ", ".join(
        f"{c.replace('_new', '')}={df[c].ne('NaN').sum()}/{len(df)}" for c in CATEGORIES))
    return df


def select(df: pd.DataFrame, log=None, bodypart="H", view="dp") -> pd.DataFrame:
    """Keep one body part and view with a known side; number the duplicates.

    Without a side an image has neither a partner for the pairing nor a score
    (the score table lists every joint for left and right).
    """
    log = log or logging.getLogger(__name__)
    sel = df[(df["bodypart_new"] == bodypart) & (df["view_position_new"] == view)]
    usable = (sel["laterality_new"].isin(["L", "R", "B"])
              & sel["photometric_interpretation_new"].isin(["MOne", "MTwo"]))
    if (~usable).any():
        log.info(f"  {int((~usable).sum())} images without a recognized side "
                 f"or photometry skipped")
    sel = sel[usable].copy()

    # Without the photometry: MOne becomes MTwo when written, and two images
    # of one case must not end up under the same name.
    sel["dup_suffix"] = sel.groupby(NAME_PARTS[:-1]).cumcount().astype(str)
    sel["filename_new_dupl"] = sel["filename_new"] + "_" + sel["dup_suffix"]
    log.info(f"selection {bodypart}/{view}: {len(sel)} of {len(df)} images")
    return sel


def rebuild_filename(row) -> str:
    """File name from the categories -- rebuild after every change to them."""
    return "_".join(str(row[c]) for c in NAME_PARTS + ["dup_suffix"])
