"""Run the complete final-project pipeline in dependency order."""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path


def run(command: list[str]) -> None:
    print("+", " ".join(command))
    subprocess.run(command, check=True)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--news", type=Path,
                        default=Path("data/inputs/aapl_news_2020_2023_clean.csv"))
    parser.add_argument("--prices", type=Path,
                        default=Path("data/inputs/aapl_prices_2020_2023_clean.csv"))
    parser.add_argument("--output-dir", type=Path, default=Path("outputs"))
    parser.add_argument("--processed-dir", type=Path, default=Path("data/processed"))
    parser.add_argument("--batch-size", type=int, default=16)
    args = parser.parse_args()
    script_dir = Path(__file__).resolve().parent
    python = sys.executable
    run([
        python,
        str(script_dir / "audit_uploaded_data.py"),
        "--news", str(args.news), "--prices", str(args.prices),
        "--output-dir", str(args.output_dir),
    ])
    run([
        python,
        str(script_dir / "clean_and_align.py"),
        "--news",
        str(args.news),
        "--prices",
        str(args.prices),
        "--output-dir",
        str(args.processed_dir),
    ])
    run([
        python,
        str(script_dir / "infer_finbert.py"),
        "--input",
        str(args.processed_dir / "cleaned_news.csv"),
        "--output-dir",
        str(args.output_dir),
        "--batch-size",
        str(args.batch_size),
    ])
    run([
        python,
        str(script_dir / "run_analysis.py"),
        "--news",
        str(args.processed_dir / "cleaned_news.csv"),
        "--prices",
        str(args.prices),
        "--sentiment",
        str(args.output_dir / "finbert_headline_scores.csv"),
        "--output-dir",
        str(args.output_dir),
    ])
    run([
        python,
        str(script_dir / "build_ieee_report.py"),
        "--output-dir",
        str(args.output_dir),
        "--report-path",
        "report/final_report.pdf",
    ])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
