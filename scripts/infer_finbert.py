"""Run frozen ProsusAI/finbert inference and cache all headline probabilities."""

from __future__ import annotations

import argparse
import json
import platform
import time
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import pandas as pd

MODEL_ID = "ProsusAI/finbert"
MODEL_REVISION = "0bc2ac10dda6929bcb1f77ccc43c7ec5c424f031"
OUTPUT_COLUMNS = [
    "news_id",
    "session_date",
    "positive_probability",
    "negative_probability",
    "neutral_probability",
    "sentiment_score",
    "predicted_sentiment",
]


def label_indices(model) -> dict[str, int]:
    labels = {int(index): str(label).lower() for index, label in model.config.id2label.items()}
    result = {}
    for index, label in labels.items():
        if "positive" in label:
            result["positive"] = index
        elif "negative" in label:
            result["negative"] = index
        elif "neutral" in label:
            result["neutral"] = index
    if set(result) != {"positive", "negative", "neutral"}:
        raise RuntimeError(f"FinBERT labels were not recognized: {labels}")
    return result


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, default=Path("outputs"))
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--model-id", default=MODEL_ID)
    parser.add_argument("--model-revision", default=MODEL_REVISION)
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    input_frame = pd.read_csv(args.input, dtype=str, keep_default_na=False)
    required = {"news_id", "headline", "session_date"}
    missing = required - set(input_frame.columns)
    if missing:
        raise ValueError(f"Cleaned news is missing columns: {sorted(missing)}")
    cache_path = args.output_dir / "finbert_headline_scores.csv"
    existing = pd.DataFrame(columns=OUTPUT_COLUMNS)
    if cache_path.exists():
        existing = pd.read_csv(cache_path, keep_default_na=False)
        existing = existing.loc[existing["news_id"].isin(input_frame["news_id"])].copy()
    existing_ids = set(existing["news_id"])
    pending = input_frame.loc[~input_frame["news_id"].isin(existing_ids)].copy()
    metadata_path = args.output_dir / "inference_metadata.json"
    if pending.empty and metadata_path.exists() and len(existing) == len(input_frame):
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        if metadata.get("headline_count") == len(input_frame):
            print("All headline scores are cached; preserving the original inference timing.")
            print(json.dumps(metadata, indent=2))
            return 0

    try:
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer
    except ImportError as error:
        raise RuntimeError(
            "FinBERT inference requires torch and transformers. Install requirements.txt, then "
            "rerun this stage."
        ) from error

    torch.manual_seed(507)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    load_start = time.perf_counter()
    tokenizer = AutoTokenizer.from_pretrained(args.model_id, revision=args.model_revision)
    model = AutoModelForSequenceClassification.from_pretrained(
        args.model_id, revision=args.model_revision
    )
    model.to(device)
    model.eval()
    load_seconds = time.perf_counter() - load_start
    indices = label_indices(model)
    scores: list[dict[str, object]] = []
    inference_start = time.perf_counter()
    for start in range(0, len(pending), args.batch_size):
        batch = pending.iloc[start : start + args.batch_size]
        encoded = tokenizer(
            batch["headline"].tolist(),
            padding=True,
            truncation=True,
            max_length=512,
            return_tensors="pt",
        )
        encoded = {key: value.to(device) for key, value in encoded.items()}
        with torch.inference_mode():
            probabilities = torch.softmax(model(**encoded).logits, dim=-1).cpu().numpy()
        for row, probability in zip(batch.itertuples(index=False), probabilities, strict=True):
            positive = float(probability[indices["positive"]])
            negative = float(probability[indices["negative"]])
            neutral = float(probability[indices["neutral"]])
            values = np.array([positive, negative, neutral])
            if not np.isclose(values.sum(), 1.0, atol=1e-5):
                raise AssertionError("FinBERT probability columns do not sum to one.")
            class_names = ["positive", "negative", "neutral"]
            scores.append({
                "news_id": row.news_id,
                "session_date": row.session_date,
                "positive_probability": positive,
                "negative_probability": negative,
                "neutral_probability": neutral,
                "sentiment_score": positive - negative,
                "predicted_sentiment": class_names[int(values.argmax())],
            })
    inference_seconds = time.perf_counter() - inference_start
    new_scores = pd.DataFrame(scores, columns=OUTPUT_COLUMNS)
    combined = pd.concat([existing[OUTPUT_COLUMNS], new_scores], ignore_index=True)
    combined = combined.drop_duplicates(subset=["news_id"], keep="last")
    combined = combined.sort_values("news_id").reset_index(drop=True)
    if len(combined) != len(input_frame):
        raise AssertionError("The sentiment cache does not cover every cleaned headline.")
    combined.to_csv(cache_path, index=False)
    metadata = {
        "created_at": datetime.now(UTC).isoformat(),
        "model_id": args.model_id,
        "model_revision": args.model_revision,
        "device": device,
        "batch_size": args.batch_size,
        "headline_count": len(input_frame),
        "reused_cached_rows": len(existing),
        "newly_inferred_rows": len(new_scores),
        "model_load_seconds": load_seconds,
        "inference_seconds_for_new_rows": inference_seconds,
        "python_version": platform.python_version(),
        "torch_version": torch.__version__,
        "probability_sum_tolerance": 1e-5,
    }
    metadata_path.write_text(
        json.dumps(metadata, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(metadata, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
