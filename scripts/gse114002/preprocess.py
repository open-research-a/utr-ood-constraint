"""
GSE114002 preprocessing pipeline.

Input files (each library is processed independently):
  GSM3130435_egfp_unmod_1.csv             : Random_50 (50 bp); the bulk of the
                                            UTR-Insight supervised corpus
  GSM4084997_varying_length_25to100.csv   : varying length (25-100 bp)

What it does:
  - processes each file on its own (no replicate merging)
  - normalizes column names: r_010 -> r10, r00 -> r0, 010 -> 10, ...
  - checks that rl == sum(i * r_i)
  - writes: utr, total_reads, r0..rN [, set, len], rl

Output directory: data/GSE114002/
  gse114002_merged.csv   (both libraries concatenated, with a 'source' column)

Run from the repository root:
    python scripts/gse114002/preprocess.py
"""

import argparse
import re
from pathlib import Path

import numpy as np
import pandas as pd


# ---------------------------------------------------------------------------
# Column-name normalization
# ---------------------------------------------------------------------------

def normalize_col(name: str) -> str:
    """Normalize a column name.

    r_010 -> r10,  r_00 -> r0,  r_01 -> r1
    r010  -> r10,  r00  -> r0
    010   -> 10,   00   -> 0
    """
    # r_[leading zeros][number] -> r[number]
    # e.g. r_00 -> r0, r_010 -> r10, r_011 -> r11
    m = re.match(r"^r_0*(\d+)$", name)
    if m:
        return f"r{int(m.group(1))}"
    # r[leading zeros][number] -> r[number]  (one or more leading zeros)
    # e.g. r00 -> r0, r010 -> r10
    m = re.match(r"^r0+(\d+)$", name)
    if m:
        return f"r{int(m.group(1))}"
    # [leading zeros][number] -> [number]  (bare numeric columns)
    # e.g. 00 -> 0, 010 -> 10
    m = re.match(r"^0+(\d+)$", name)
    if m:
        return str(int(name))
    return name


def _fraction_cols(df: pd.DataFrame) -> list[str]:
    """The r0, r1, ... rN columns, in numeric order."""
    pat = re.compile(r"^r(\d+)$")
    cols = [(int(m.group(1)), c) for c in df.columns if (m := pat.match(c))]
    return [c for _, c in sorted(cols)]


def _weight_col(df: pd.DataFrame, fname: str) -> str:
    """Identify the total-read-count column.

    Prefer 'total_reads' when it is present and holds read counts rather than a
    fraction.  Otherwise fall back to 'total', which in some libraries (e.g.
    GSM3130436) is the sum of the raw counts and therefore also a read count.
    """
    if "total_reads" in df.columns and df["total_reads"].median() > 1:
        return "total_reads"
    if "total" in df.columns and df["total"].median() > 1:
        return "total"
    raise ValueError(f"{fname}: no read-count column found")


# ---------------------------------------------------------------------------
# One file
# ---------------------------------------------------------------------------

def process_file(path: Path, label: str) -> pd.DataFrame:
    """Read one file, normalize it, check it, and return it.

    Columns returned: utr, total_reads, r0..rN [, set, len], rl
    """
    df = pd.read_csv(path, index_col=0)
    df.columns = [normalize_col(c) for c in df.columns]

    wcol  = _weight_col(df, path.name)
    fcols = _fraction_cols(df)
    bins  = [int(c[1:]) for c in fcols]

    # Keep only the columns downstream code needs
    keep = ["utr", wcol] + fcols
    for opt in ("set", "len"):
        if opt in df.columns:
            keep.append(opt)
    keep.append("rl")

    out = df[[c for c in keep if c in df.columns]].copy()
    if wcol != "total_reads":
        out = out.rename(columns={wcol: "total_reads"})

    out = out.dropna(subset=["utr", "rl"])

    # Check: rl == sum(i * r_i)
    rl_recomputed = sum(i * out[f"r{i}"].fillna(0).values for i in bins)
    errs = np.abs(out["rl"].values - rl_recomputed)
    max_err = errs.max()
    n_outlier = int((errs > 1e-6).sum())

    if max_err < 1e-9:
        status = "OK"
    else:
        # Report the worst row
        worst_idx = errs.argmax()
        worst_row = out.iloc[worst_idx]
        status = (f"WARNING  max_err={max_err:.3e}  n_rows>{1e-6:.0e}={n_outlier}"
                  f"\n    worst: rl_file={worst_row['rl']:.6f}"
                  f"  rl_recomp={rl_recomputed[worst_idx]:.6f}"
                  f"  total_reads={worst_row['total_reads']}")

    print(f"  [{label}]  {len(out):>7,} rows  bins r{bins[0]}-r{bins[-1]}"
          f"  total_reads median={out['total_reads'].median():.0f}")
    print(f"    rl_check: {status}")

    return out


# ---------------------------------------------------------------------------
# main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description="GSE114002 preprocessing")
    parser.add_argument("--input-dir", default="data/GSE114002")
    parser.add_argument("--out-dir",   default="data/GSE114002")
    args = parser.parse_args()

    d       = Path(args.input_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    targets = [
        ("GSM3130435_egfp_unmod_1.csv",           "random50"),
        ("GSM4084997_varying_length_25to100.csv",  "varying_length"),
    ]

    print("=== GSE114002 preprocessing ===\n")
    dfs = []
    for fname, label in targets:
        df = process_file(d / fname, label)
        df.insert(0, "source", label)

        frac_preview = _fraction_cols(df)[:4]
        print("    first 3 rows:")
        print(df[["utr", "source", "total_reads"] + frac_preview + ["rl"]].head(3).to_string(index=False))
        print()

        dfs.append(df)

    merged = pd.concat(dfs, ignore_index=True)
    out_path = out_dir / "gse114002_merged.csv"
    merged.to_csv(out_path, index=False)
    print(f"=== merged: {len(merged):,} rows -> {out_path} ===")


if __name__ == "__main__":
    main()
