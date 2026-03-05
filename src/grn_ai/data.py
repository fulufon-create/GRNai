from __future__ import annotations

from pathlib import Path

import pandas as pd


REQUIRED_GOLD_COLUMNS = {"regulator", "target", "label"}


def load_expression(path: str | Path, genes_as_rows: bool = False) -> pd.DataFrame:
    """Load expression matrix and return samples x genes."""
    df = pd.read_csv(path)
    if genes_as_rows:
        df = df.set_index(df.columns[0]).T.reset_index(drop=True)
    return df


def load_regulators(path: str | Path) -> list[str]:
    """Load list of candidate regulators (one gene per line)."""
    with open(path, "r", encoding="utf-8") as f:
        regs = [line.strip() for line in f if line.strip()]
    return sorted(set(regs))


def load_gold_standard(path: str | Path) -> pd.DataFrame:
    """Load edge labels with columns regulator,target,label."""
    df = pd.read_csv(path)
    missing = REQUIRED_GOLD_COLUMNS - set(df.columns)
    if missing:
        raise ValueError(f"Gold-standard file missing columns: {sorted(missing)}")
    return df[["regulator", "target", "label"]].copy()
