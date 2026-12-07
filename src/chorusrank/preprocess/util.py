"""
Small helpers shared by the preprocessing modules.
"""

from __future__ import annotations

import pandas as pd


def to_utc(s: pd.Series) -> pd.Series:
    """
    Parse ISO timestamps to UTC datetimes, leaving unparsable values as NaT.

    :param s: Series, ISO strings or datetimes
    :returns: Series, UTC datetimes
    """
    return pd.to_datetime(s, utc=True, errors="coerce", format="ISO8601")


def as_list(x) -> list:
    """
    Turn a value that may be None, a scalar, a list, or a numpy array into a list.

    :param x: any, value from a DataFrame cell
    :returns: list, the items
    """
    if x is None:
        return []
    if isinstance(x, str):
        return [x]
    try:
        return list(x)
    except TypeError:
        return [x]


def flag(df: pd.DataFrame, col: str) -> pd.Series:
    """
    A column as booleans with missing values False, or all False when the column is absent.

    :param df: DataFrame, source table
    :param col: str, column name
    :returns: Series, booleans aligned with df
    """
    if col not in df:
        return pd.Series(False, index=df.index)
    return df[col].eq(True)


def first_mode(s: pd.Series):
    """
    Most common value of a Series, the first in sort order on ties.

    :param s: Series, values
    :returns: any, the mode, None when all values are missing
    """
    m = s.mode()
    return m.iloc[0] if not m.empty else None
