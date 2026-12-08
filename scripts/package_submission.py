#!/usr/bin/env python3
"""Build a self-contained course submission ZIP from the verified project files."""

from __future__ import annotations

import shutil
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DESTINATION = ROOT.parent / "huyuxin.zip"
BACKUP = ROOT.parent / "huyuxin_before_fix.zip"
DIRS = ("data/inputs", "data/raw", "data/processed", "outputs", "report", "scripts", "tests")
ROOT_FILES = (".gitignore", "README.md", "requirements.txt", "github_repository.txt")
SKIP_NAMES = {"__pycache__", ".pytest_cache", "report_source.pdf"}


def main() -> int:
    paths = [ROOT / name for name in ROOT_FILES]
    for folder in DIRS:
        paths.extend(path for path in (ROOT / folder).rglob("*") if path.is_file())
    paths = sorted(path for path in paths if not any(part in SKIP_NAMES for part in path.parts)
                   and path.suffix != ".pyc")
    required = {
        "data/inputs/aapl_news_2020_2023_clean.csv",
        "data/inputs/aapl_prices_2020_2023_clean.csv",
        "outputs/finbert_headline_scores.csv",
        "outputs/model_results.json",
        "report/final_report.pdf",
        "report/report_source.tex",
        "github_repository.txt",
    }
    names = {path.relative_to(ROOT).as_posix() for path in paths}
    missing = required - names
    if missing:
        raise FileNotFoundError(f"Submission is missing required files: {sorted(missing)}")
    if DESTINATION.exists() and not BACKUP.exists():
        shutil.copy2(DESTINATION, BACKUP)
    temp = DESTINATION.with_suffix(".zip.tmp")
    with zipfile.ZipFile(temp, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=9) as archive:
        for path in paths:
            archive.write(path, path.relative_to(ROOT).as_posix())
    temp.replace(DESTINATION)
    with zipfile.ZipFile(DESTINATION) as archive:
        if archive.testzip() is not None:
            raise RuntimeError("The submission ZIP failed its CRC check.")
        print(f"Wrote {DESTINATION} with {len(archive.namelist())} files")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
