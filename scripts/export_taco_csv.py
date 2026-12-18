"""Export the local BAAI/TACO dataset into compact, openable CSV files.

Why compact?
In BAAI/TACO, two raw blob columns account for ~99% of the 4.5 GB dataset size:
  - `input_output` (~3.5 GB): ~200 raw test cases serialized per row
  - `solutions`    (~690 MB): dozens of full Python solutions per row

By default, this script keeps all 14 text/metadata columns intact and extracts
compact, analysis-ready summary fields from `solutions` and `input_output`
(`solutions_count`, `avg_solution_chars`, `avg_solution_lines`,
`input_output_count`, `has_fn_name`, `fn_name`), plus `source_index` to link
back to `data/BAAI-TACO` whenever raw solutions/test cases are needed.
This reduces the combined CSV from ~4.5 GB to ~45 MB so it opens cleanly in
pandas, VS Code, and Excel.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

from datasets import load_from_disk

# TACO test cases contain big-integer inputs (>4300 digits) inside JSON
sys.set_int_max_str_digits(0)

DIRECT_COLUMNS = [
    "question",
    "difficulty",
    "picture_num",
    "source",
    "url",
    "date",
    "starter_code",
    "time_limit",
    "memory_limit",
    "Expected Auxiliary Space",
    "Expected Time Complexity",
    "raw_tags",
    "tags",
    "skill_types",
]

COMPACT_DERIVED_COLUMNS = [
    "solutions_count",
    "avg_solution_chars",
    "avg_solution_lines",
    "input_output_count",
    "has_fn_name",
    "fn_name",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Export data/BAAI-TACO to compact, openable CSV files."
    )
    parser.add_argument(
        "--input-dir",
        type=Path,
        default=Path("data/BAAI-TACO"),
        help="Path to datasets.save_to_disk directory (default: data/BAAI-TACO).",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("data/raw"),
        help="Destination directory for CSV files (default: data/raw).",
    )
    parser.add_argument(
        "--preview-rows",
        type=int,
        default=100,
        help="Number of rows to save into taco_preview.csv (default: 100).",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=256,
        help="Rows per batch while streaming from Arrow (default: 256).",
    )
    return parser.parse_args()


def normalize_cell(value: object) -> str:
    if value is None:
        return ""
    if isinstance(value, str):
        return value
    return str(value)


def summarize_solutions(raw_solutions: str | None) -> tuple[int, float, float]:
    if not raw_solutions:
        return 0, 0.0, 0.0
    try:
        sols = json.loads(raw_solutions)
        if not isinstance(sols, list) or not sols:
            return 0, 0.0, 0.0
        str_sols = [s for s in sols if isinstance(s, str)]
        if not str_sols:
            return 0, 0.0, 0.0
        avg_chars = round(sum(len(s) for s in str_sols) / len(str_sols), 2)
        avg_lines = round(sum(s.count("\n") + 1 for s in str_sols) / len(str_sols), 2)
        return len(str_sols), avg_chars, avg_lines
    except (json.JSONDecodeError, TypeError):
        return 0, 0.0, 0.0


def summarize_input_output(raw_io: str | None) -> tuple[int, bool, str]:
    if not raw_io:
        return 0, False, ""
    try:
        io_obj = json.loads(raw_io)
        if not isinstance(io_obj, dict):
            return 0, False, ""
        inputs = io_obj.get("inputs")
        count = len(inputs) if isinstance(inputs, list) else 0
        fn_name = io_obj.get("fn_name")
        fn_name_str = str(fn_name).strip() if fn_name else ""
        return count, bool(fn_name_str), fn_name_str
    except (json.JSONDecodeError, TypeError, ValueError):
        return 0, False, ""


def export_compact_csvs(
    input_dir: Path, output_dir: Path, preview_rows: int, batch_size: int
) -> dict[str, Path]:
    ds_dict = load_from_disk(str(input_dir))
    output_dir.mkdir(parents=True, exist_ok=True)

    header = ["source_index", *DIRECT_COLUMNS, *COMPACT_DERIVED_COLUMNS]
    combined_header = ["split", *header]

    combined_path = output_dir / "taco_raw_combined.csv"
    preview_path = output_dir / f"taco_preview_{preview_rows}.csv"
    written_preview = 0
    outputs: dict[str, Path] = {"combined": combined_path, "preview": preview_path}

    with (
        combined_path.open("w", encoding="utf-8", newline="") as combined_fh,
        preview_path.open("w", encoding="utf-8", newline="") as preview_fh,
    ):
        combined_writer = csv.writer(combined_fh, quoting=csv.QUOTE_MINIMAL)
        preview_writer = csv.writer(preview_fh, quoting=csv.QUOTE_MINIMAL)
        combined_writer.writerow(combined_header)
        preview_writer.writerow(combined_header)

        for split_name in ["train", "test"]:
            if split_name not in ds_dict:
                continue

            split_ds = ds_dict[split_name]
            split_path = output_dir / f"taco_raw_{split_name}.csv"
            outputs[split_name] = split_path
            total_rows = len(split_ds)
            print(f"Exporting {split_path} ({total_rows:,} rows) ...", flush=True)

            with split_path.open("w", encoding="utf-8", newline="") as split_fh:
                split_writer = csv.writer(split_fh, quoting=csv.QUOTE_MINIMAL)
                split_writer.writerow(header)

                for start in range(0, total_rows, batch_size):
                    end = min(start + batch_size, total_rows)
                    batch = split_ds[start:end]
                    batch_len = end - start

                    for i in range(batch_len):
                        idx = start + i
                        sol_count, avg_chars, avg_lines = summarize_solutions(
                            batch["solutions"][i]
                        )
                        io_count, has_fn, fn_name = summarize_input_output(
                            batch["input_output"][i]
                        )

                        row = [
                            idx,
                            *[normalize_cell(batch[col][i]) for col in DIRECT_COLUMNS],
                            sol_count,
                            avg_chars,
                            avg_lines,
                            io_count,
                            has_fn,
                            fn_name,
                        ]
                        split_writer.writerow(row)
                        combined_row = [split_name, *row]
                        combined_writer.writerow(combined_row)

                        if written_preview < preview_rows:
                            preview_writer.writerow(combined_row)
                            written_preview += 1

                    if end == total_rows or (start // batch_size) % 25 == 0:
                        print(f"  [{split_name}] {end:,}/{total_rows:,} rows", flush=True)

    print("\nCompact CSV export complete:")
    for key, path in outputs.items():
        size_mb = path.stat().st_size / (1024 * 1024)
        print(f"  {key:10s}: {path} ({size_mb:,.2f} MB)")
    return outputs


def main() -> None:
    args = parse_args()
    export_compact_csvs(
        input_dir=args.input_dir,
        output_dir=args.output_dir,
        preview_rows=args.preview_rows,
        batch_size=args.batch_size,
    )


if __name__ == "__main__":
    main()
