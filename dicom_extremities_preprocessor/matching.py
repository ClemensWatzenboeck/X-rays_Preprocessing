"""Match header text against the patterns of ``config/rules.yaml``.

Small helpers for ``rules.py``: every rule there is "first pattern that
matches, in this order of sources".
"""
import re
import unicodedata

import pandas as pd


def normalize_text(x) -> str:
    """Lower case, umlauts spelled out, punctuation as spaces; NA becomes "".

    The patterns in rules.yaml are therefore written in lower case without
    umlauts.
    """
    if pd.isna(x):
        return ""
    x = unicodedata.normalize("NFKC", str(x)).lower().strip()
    x = x.replace("ß", "ss").replace("ä", "ae").replace("ö", "oe").replace("ü", "ue")
    x = re.sub(r"[.,;:]+", " ", x)
    # strip again: a trailing space left by the punctuation would break ^...$
    return re.sub(r"\s+", " ", x).strip()


def first_match(text: pd.Series, labels: dict) -> pd.Series:
    """Per row the first label whose pattern matches, NA if none does.

    The label order in rules.yaml is the priority ("oblique" before "lat").
    """
    result = pd.Series(pd.NA, index=text.index, dtype="object")
    for label, patterns in labels.items():
        hit = text.str.contains("|".join(patterns), regex=True, na=False)
        result[result.isna() & hit] = label
    return result


def match_tag(df, column, labels) -> pd.Series:
    """``first_match`` on a header tag."""
    return first_match(df[column].map(normalize_text), labels)


def coalesce(*columns: pd.Series) -> pd.Series:
    """Per row the first value that is set, walking the columns in order."""
    result = columns[0].copy()
    for other in columns[1:]:
        result = result.where(result.notna(), other)
    return result


def count_conflicts(a: pd.Series, b: pd.Series) -> int:
    """Rows where both sources name a value and the two differ."""
    return int((a.notna() & b.notna() & (a.fillna("") != b.fillna(""))).sum())
