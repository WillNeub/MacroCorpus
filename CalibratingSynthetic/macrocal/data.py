"""Loading and transforming the selected FRED-MD treasury-yield block."""

from __future__ import annotations

import csv
from pathlib import Path

import pandas as pd


YIELD_SERIES = ("GS10", "GS5", "GS1", "TB3MS", "AAA", "BAA")
DEFAULT_VINTAGE = (
    Path(__file__).resolve().parents[1] / "data" / "fredmd_2026-10-md.csv"
)


def _read_levels(
    path: str | Path = DEFAULT_VINTAGE,
    series: tuple[str, ...] = YIELD_SERIES,
) -> pd.DataFrame:
    """Read the selected untransformed series from a FRED-MD vintage."""
    source = Path(path)
    if not source.is_file():
        raise FileNotFoundError(f"FRED-MD vintage not found: {source}")

    with source.open("r", newline="", encoding="utf-8-sig") as file:
        reader = csv.reader(file)
        header = next(reader)
        transforms = next(reader)

    if len(header) != len(transforms):
        raise ValueError("FRED-MD header and transformation row do not align.")
    transform_by_name = dict(zip(header, transforms, strict=True))
    missing = [name for name in series if name not in transform_by_name]
    if missing:
        raise ValueError(f"Series missing from FRED-MD vintage: {missing}")
    frame = pd.read_csv(source, skiprows=[1])
    if "sasdate" not in frame:
        raise ValueError("FRED-MD vintage has no sasdate column.")
    frame["sasdate"] = pd.to_datetime(frame["sasdate"], format="%m/%d/%Y")
    levels = frame.set_index("sasdate").loc[:, list(series)].apply(
        pd.to_numeric, errors="coerce"
    )
    levels = levels.dropna(how="any")
    levels.index.name = "date"
    if levels.empty or not levels.notna().all().all():
        raise ValueError("FRED-MD yield block is empty or contains missing values.")
    return levels.astype(float)


def load_fredmd_levels(
    path: str | Path = DEFAULT_VINTAGE,
    series: tuple[str, ...] = YIELD_SERIES,
) -> pd.DataFrame:
    """Read the selected raw yield levels from a FRED-MD vintage."""
    return _read_levels(path, series)


def load_fredmd_yields(
    path: str | Path = DEFAULT_VINTAGE,
    series: tuple[str, ...] = YIELD_SERIES,
) -> pd.DataFrame:
    """Read and apply the vintage's documented transforms to yield series.

    All selected yields have transform code 2 (first difference) in this
    vintage. Incomplete rows are excluded jointly after the transformation.
    """
    source = Path(path)
    if not source.is_file():
        raise FileNotFoundError(f"FRED-MD vintage not found: {source}")
    with source.open("r", newline="", encoding="utf-8-sig") as file:
        reader = csv.reader(file)
        header = next(reader)
        transforms = next(reader)
    if len(header) != len(transforms):
        raise ValueError("FRED-MD header and transformation row do not align.")
    transform_by_name = dict(zip(header, transforms, strict=True))
    missing = [name for name in series if name not in transform_by_name]
    if missing:
        raise ValueError(f"Series missing from FRED-MD vintage: {missing}")
    wrong_transform = {
        name: transform_by_name[name] for name in series
        if transform_by_name[name] != "2"
    }
    if wrong_transform:
        raise ValueError(
            "This pipeline expects code-2 first-difference yields; "
            f"found {wrong_transform}."
        )
    levels = _read_levels(source, series)
    differences = levels.diff().dropna(how="any")
    differences.index.name = "date"
    if differences.empty:
        raise ValueError("FRED-MD yield block is empty or contains missing values.")
    return differences.astype(float)
