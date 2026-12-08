#!/usr/bin/env python3
"""Fill the official IEEEtran conference template using executed experiment results."""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
from pathlib import Path

import pandas as pd


def read(path: Path) -> dict:
    if not path.exists():
        raise FileNotFoundError(f"Missing executed result: {path}")
    return json.loads(path.read_text(encoding="utf-8"))


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=Path("outputs"))
    parser.add_argument("--report-path", type=Path, default=Path("report/final_report.pdf"))
    args = parser.parse_args()
    outputs = args.output_dir
    metrics = read(outputs / "model_results.json")
    sample = read(outputs / "dataset_summary.json")
    run = read(outputs / "inference_metadata.json")
    audit = read(outputs / "uploaded_data_audit.json")
    scores = pd.read_csv(outputs / "finbert_headline_scores.csv")
    if len(scores) != run["headline_count"]:
        raise ValueError("Headline count differs from inference metadata.")
    if sample["full_matched_rows"] != audit["shared_model_sessions"]["total"]["total"]:
        raise ValueError("Modeling and audit sample counts differ.")
    if sample["test_rows"] != audit["chronological_split"]["test"]["total"]:
        raise ValueError("Modeling and audit test counts differ.")
    for image in (
        "sentiment_distribution.png", "roc_curves.png",
        "model_metric_comparison.png", "confusion_matrices.png",
    ):
        if not (outputs / image).exists():
            raise FileNotFoundError(f"Missing model figure: {image}")
    a = metrics["models"]["Model A (price only)"]
    b = metrics["models"]["Model B (price + sentiment)"]
    delta = metrics["delta_auc_model_b_minus_a"]
    low, high = metrics["delta_auc_paired_bootstrap_95ci"]
    test = audit["chronological_split"]["test"]
    year_counts = audit["news_audit"]["source_year_counts"]
    if sum(year_counts.values()) != len(scores):
        raise ValueError("Source-year counts differ from scored headlines.")
    if a["y_true"] != b["y_true"] or len(a["y_true"]) != sample["test_rows"]:
        raise ValueError("Model test labels do not match.")
    def errors(model: dict) -> tuple[int, int, int, int]:
        pairs = list(zip(model["y_true"], model["prediction"], strict=True))
        tn = sum(y == 0 and p == 0 for y, p in pairs)
        fp = sum(y == 0 and p == 1 for y, p in pairs)
        fn = sum(y == 1 and p == 0 for y, p in pairs)
        tp = sum(y == 1 and p == 1 for y, p in pairs)
        return tn, fp, fn, tp
    a_tn, a_fp, a_fn, a_tp = errors(a)
    b_tn, b_fp, b_fn, b_tp = errors(b)
    if a_tn + a_fp != test["down_or_zero"] or a_fn + a_tp != test["up"]:
        raise ValueError("Confusion counts differ from test label counts.")
    classes = scores["predicted_sentiment"].value_counts()
    n = len(scores)
    pct = lambda value: f"{100 * value / n:.1f}"
    if delta > 0:
        comparison = f"Adding sentiment increased ROC-AUC by {delta:.3f}."
        conclusion_verb = "increased"
    elif delta < 0:
        comparison = f"Adding sentiment decreased ROC-AUC by {abs(delta):.3f}."
        conclusion_verb = "decreased"
    else:
        comparison = "Adding sentiment left ROC-AUC unchanged."
        conclusion_verb = "did not change"
    comparison += (
        f" Accuracy changed by {b['accuracy'] - a['accuracy']:+.3f} and upward F1 "
        f"by {b['f1_upward'] - a['f1_upward']:+.3f}."
    )
    majority = max(test["up"], test["down_or_zero"]) / sample["test_rows"]
    if a["accuracy"] < majority and b["accuracy"] < majority:
        comparison += " Both accuracies fell below the test-set majority-class baseline."
    if a["roc_auc"] < 0.5 and b["roc_auc"] < 0.5:
        comparison += " Both ROC-AUC values were below 0.5."
    uncertainty = (
        "The bootstrap interval includes zero, so the direction of the difference is uncertain."
        if low <= 0 <= high else
        "The bootstrap interval excludes zero for this particular held-out sample."
    )
    abstract = (
        "We test whether frozen FinBERT headline sentiment adds predictive value beyond "
        "historical prices for next-session AAPL direction. The pinned 2020--2023 extract "
        f"contains {n:,} headlines and yields {sample['full_matched_rows']} news-bearing "
        f"modeling sessions. On {sample['test_rows']} chronological held-out sessions, "
        f"price-only logistic regression achieved ROC-AUC {a['roc_auc']:.3f}; adding "
        f"sentiment gave {b['roc_auc']:.3f} (Delta AUC {delta:+.3f}). "
        f"Accuracy was {a['accuracy']:.3f} versus {b['accuracy']:.3f}; upward-class "
        f"F1 was {a['f1_upward']:.3f} versus {b['f1_upward']:.3f}. {uncertainty}"
    )
    conclusion = (
        f"On the {sample['test_rows']}-session chronological test, adding sentiment "
        f"{conclusion_verb} ROC-AUC relative to the price-only model "
        f"({a['roc_auc']:.3f} versus {b['roc_auc']:.3f}; "
        f"$\\Delta\\mathrm{{AUC}}={delta:+.3f}$). {uncertainty} "
        "This narrow predictive result does not establish a profitable or causal trading effect."
    )
    values = {
        "ABSTRACT": abstract,
        "TRAIN": sample["training_rows_after_label_guard"],
        "TEST": sample["test_rows"],
        "TEST_START": metrics["test_start"],
        "TEST_END": metrics["test_end"],
        "TEST_DOWN": test["down_or_zero"],
        "TEST_UP": test["up"],
        "DEVICE": str(run["device"]).upper(),
        "BATCH": run["batch_size"],
        "HEADLINES": f"{n:,}",
        "LOAD_TIME": f"{run['model_load_seconds']:.2f}",
        "INFER_TIME": f"{run['inference_seconds_for_new_rows']:.2f}",
        "POS_COUNT": int(classes.get("positive", 0)),
        "NEG_COUNT": int(classes.get("negative", 0)),
        "NEU_COUNT": int(classes.get("neutral", 0)),
        "POS_PCT": pct(int(classes.get("positive", 0))),
        "NEG_PCT": pct(int(classes.get("negative", 0))),
        "NEU_PCT": pct(int(classes.get("neutral", 0))),
        "SCORE_MEAN": f"{scores.sentiment_score.mean():.3f}",
        "SCORE_SD": f"{scores.sentiment_score.std(ddof=1):.3f}",
        "SCORE_MIN": f"{scores.sentiment_score.min():.3f}",
        "SCORE_MAX": f"{scores.sentiment_score.max():.3f}",
        "MATCHED": sample["full_matched_rows"],
        **{f"YEAR_{year}": year_counts.get(year, 0) for year in ("2020", "2022", "2023")},
        **{f"YEAR_{year}_PCT": f"{100 * year_counts.get(year, 0) / n:.1f}" for year in ("2020", "2022", "2023")},
        "MAJORITY": f"{max(test['up'], test['down_or_zero']) / sample['test_rows']:.3f}",
        "MAJORITY_F1": f"{2 * test['up'] / (2 * test['up'] + test['down_or_zero']):.3f}",
        "RESULT_INTERPRETATION": comparison,
        "CI_LOW": f"{low:.3f}",
        "CI_HIGH": f"{high:.3f}",
        "A_ACC": f"{a['accuracy']:.3f}",
        "A_F1": f"{a['f1_upward']:.3f}",
        "A_AUC": f"{a['roc_auc']:.3f}",
        "B_ACC": f"{b['accuracy']:.3f}",
        "B_F1": f"{b['f1_upward']:.3f}",
        "B_AUC": f"{b['roc_auc']:.3f}",
        "A_TN": a_tn, "A_FP": a_fp, "A_FN": a_fn, "A_TP": a_tp,
        "B_TN": b_tn, "B_FP": b_fp, "B_FN": b_fn, "B_TP": b_tp,
        "FP_REDUCTION": a_fp - b_fp,
        "FN_INCREASE": b_fn - a_fn,
        "DELTA_AUC": f"{abs(delta):.3f}",
        "CONCLUSION": conclusion,
    }
    report_dir = args.report_path.parent.resolve()
    report_dir.mkdir(parents=True, exist_ok=True)
    source = (report_dir / "report_template.tex").read_text(encoding="utf-8")
    for key, value in values.items():
        source = source.replace(f"@@{key}@@", str(value))
    if "@@" in source:
        raise ValueError("An IEEE template field was not filled.")
    tex_path = report_dir / "report_source.tex"
    tex_path.write_text(source, encoding="utf-8")
    if shutil.which("tectonic"):
        subprocess.run(["tectonic", tex_path.name, "--outdir", str(report_dir)],
                       cwd=report_dir, check=True)
    elif shutil.which("pdflatex"):
        for _ in range(2):
            subprocess.run(["pdflatex", "-interaction=nonstopmode", tex_path.name],
                           cwd=report_dir, check=True)
    else:
        if not args.report_path.exists():
            raise RuntimeError(
                "The IEEE source was written, but PDF compilation needs Tectonic or pdfLaTeX."
            )
        print("Tectonic/pdfLaTeX unavailable; retaining the already verified PDF.")
        return 0
    produced = report_dir / "report_source.pdf"
    if produced.resolve() != args.report_path.resolve():
        shutil.copyfile(produced, args.report_path)
    print(f"Wrote IEEEtran report: {args.report_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
