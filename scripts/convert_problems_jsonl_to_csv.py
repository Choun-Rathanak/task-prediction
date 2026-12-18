"""Convert data/problems_data.jsonl to a clean single-line-per-row UTF-8 CSV file.

Embedded newlines inside `description`, `input_description`, and `output_description`
are normalized to single spaces so every record occupies strictly 1 physical line
(4,113 lines total = 1 header + 4,112 rows). This keeps all 8 columns properly
aligned in VS Code, Excel, CSV viewers, and pandas.
"""

from __future__ import annotations

import argparse
import csv
import json
import re
from pathlib import Path

import pandas as pd

COLUMNS = [
    "title",
    "description",
    "input_description",
    "output_description",
    "sample_io",
    "problem_class",
    "problem_score",
    "url",
]

WHITESPACE_RE = re.compile(r"\s+")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Convert problems_data.jsonl into a clean 1-line-per-row CSV file."
    )
    parser.add_argument(
        "--input",
        type=Path,
        default=Path("data/problems_data.jsonl"),
        help="Input JSONL file path (default: data/problems_data.jsonl).",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("data/problems_data.csv"),
        help="Output CSV file path (default: data/problems_data.csv).",
    )
    return parser.parse_args()


def clean_single_line(value: object) -> str:
    if value is None:
        return ""
    return WHITESPACE_RE.sub(" ", str(value)).strip()


def convert_jsonl_to_csv(input_path: Path, output_path: Path) -> None:
    rows_written = 0
    output_path.parent.mkdir(parents=True, exist_ok=True)

    with (
        input_path.open("r", encoding="utf-8") as fin,
        output_path.open("w", encoding="utf-8", newline="") as fout,
    ):
        writer = csv.writer(fout, quoting=csv.QUOTE_MINIMAL)
        writer.writerow(COLUMNS)

        for line in fin:
            line = line.strip()
            if not line:
                continue
            record = json.loads(line)
            row = []
            for col in COLUMNS:
                val = record.get(col)
                if val is None:
                    row.append("")
                elif col == "sample_io":
                    # json.dumps escapes any internal newlines as \n, staying single-line
                    row.append(json.dumps(val, ensure_ascii=False))
                elif col == "problem_score":
                    row.append(float(val))
                else:
                    row.append(clean_single_line(val))
            writer.writerow(row)
            rows_written += 1

    physical_lines = sum(1 for _ in output_path.open("r", encoding="utf-8"))
    size_mb = output_path.stat().st_size / (1024 * 1024)
    print(f"Converted {rows_written:,} rows -> {output_path} ({size_mb:.2f} MB)")
    print(f"Physical lines in CSV: {physical_lines:,} (expected {rows_written + 1:,})")
    assert physical_lines == rows_written + 1, "Found unexpected embedded newline in CSV!"

    df = pd.read_csv(output_path)
    print(f"\nVerified pandas shape: {df.shape}")
    for col in df.columns:
        non_null = int(df[col].notna().sum())
        print(f"  {col:20s} | dtype={str(df[col].dtype):8s} | non-null={non_null:,}/{len(df):,}")

    print("\nproblem_class counts:")
    print(df["problem_class"].value_counts().to_string())


def main() -> None:
    args = parse_args()
    convert_jsonl_to_csv(args.input, args.output)


if __name__ == "__main__":
    main()
