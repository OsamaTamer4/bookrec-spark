"""Reads the result files written by the pipeline.

Spark has already done all the processing. The dashboard only displays small
result files, so it starts in seconds and does not need Java.
"""
import json
from pathlib import Path

import pandas as pd
import streamlit as st

OUTPUTS = Path(__file__).resolve().parent.parent / "outputs"


def available_modes():
    return [m for m in ("full", "quick") if (OUTPUTS / m / "comparison.json").exists()]


def _version(path):
    """Changes when the pipeline runs again, which refreshes the cached copy."""
    return max((p.stat().st_mtime for p in [path, *path.glob("*")]), default=0) if path.exists() else 0


@st.cache_data
def _json(path, version):
    return json.loads(Path(path).read_text(encoding="utf-8"))


@st.cache_data
def _parquet(path, version):
    return pd.read_parquet(path)


def result(mode, name):
    path = OUTPUTS / mode / f"{name}.json"
    return _json(str(path), _version(path)) if path.exists() else None


def table(mode, name):
    path = OUTPUTS / mode / "dashboard" / name
    return _parquet(str(path), _version(path))


def recommend_from_books(neighbours, liked, k=10):
    """The same formula as bookrec/models/neighbours.py, for one new reader."""
    near = neighbours[neighbours["similar_id"].isin(liked) & ~neighbours["book_id"].isin(liked)]
    return near.groupby("book_id")["sim"].sum().sort_values(ascending=False).head(k).index.tolist()
