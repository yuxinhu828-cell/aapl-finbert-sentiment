"""Build the news/price table, fit both logistic models, and create evaluation artifacts."""

from __future__ import annotations

import argparse
import json
import platform
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.preprocessing import StandardScaler

PRICE_FEATURES = ["recent_return", "momentum_5", "volatility_5"]
BLUE_DARK = "#174A78"
BLUE_MEDIUM = "#397AAE"
BLUE_LIGHT = "#86B5D7"
BLUE_PALE = "#B8D2E5"


def session_counts(frame: pd.DataFrame) -> dict[str, int]:
    return {
        "total": len(frame),
        "down_or_zero": int((frame["label"] == 0).sum()),
        "up": int((frame["label"] == 1).sum()),
    }


def normalized_name(name: str) -> str:
    return str(name).strip().lower().replace(" ", "_")


def find_column(frame: pd.DataFrame, names: tuple[str, ...]) -> str:
    columns = {normalized_name(column): column for column in frame.columns}
    for name in names:
        if name in columns:
            return columns[name]
    raise ValueError(f"Price file needs one of: {', '.join(names)}")


def load_prices(path: Path) -> pd.DataFrame:
    raw = pd.read_csv(path)
    date_column = find_column(raw, ("session_date", "date", "datetime"))
    close_column = find_column(raw, ("adjusted_close", "adj_close", "adj_close_aapl"))
    prices = raw[[date_column, close_column]].rename(
        columns={date_column: "session_date", close_column: "adjusted_close"}
    )
    prices["session_date"] = pd.to_datetime(prices["session_date"], errors="coerce").dt.strftime(
        "%Y-%m-%d"
    )
    prices["adjusted_close"] = pd.to_numeric(prices["adjusted_close"], errors="coerce")
    prices = prices.dropna().drop_duplicates("session_date").sort_values("session_date")
    if (prices["adjusted_close"] <= 0).any():
        raise ValueError("Adjusted close values must be positive.")
    prices["daily_return"] = prices["adjusted_close"].pct_change()
    prices["recent_return"] = prices["daily_return"]
    prices["momentum_5"] = prices["adjusted_close"] / prices["adjusted_close"].shift(5) - 1.0
    prices["volatility_5"] = prices["daily_return"].rolling(5).std(ddof=1)
    prices["next_session_date"] = prices["session_date"].shift(-1)
    prices["next_return"] = prices["daily_return"].shift(-1)
    prices["label"] = np.where(
        prices["next_return"].notna(), (prices["next_return"] > 0).astype(int), np.nan
    )
    return prices


def save_figures(
    frame: pd.DataFrame, predictions: pd.DataFrame, metrics: dict, output_dir: Path
) -> None:
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError as error:
        raise RuntimeError("The analysis figures require matplotlib.") from error

    plt.figure(figsize=(7, 4))
    plt.hist(frame["sentiment_score"], bins=20, color=BLUE_MEDIUM, edgecolor="white")
    plt.xlabel("Daily mean FinBERT sentiment score")
    plt.ylabel("News-bearing sessions")
    plt.title("Sentiment distribution")
    plt.tight_layout()
    plt.savefig(output_dir / "sentiment_distribution.png", dpi=180)
    plt.close()

    counts = frame["label"].value_counts().sort_index()
    plt.figure(figsize=(5, 4))
    plt.bar(
        ["Down / zero", "Up"], [counts.get(0, 0), counts.get(1, 0)],
        color=[BLUE_LIGHT, BLUE_DARK], edgecolor=BLUE_DARK,
    )
    plt.ylabel("Sessions")
    plt.title("Next-session label distribution")
    plt.tight_layout()
    plt.savefig(output_dir / "label_distribution.png", dpi=180)
    plt.close()

    plt.figure(figsize=(6, 5))
    for index, (model_name, result) in enumerate(metrics["models"].items()):
        false_positive, true_positive, _ = roc_curve(result["y_true"], result["probability"])
        plt.plot(
            false_positive, true_positive,
            color=[BLUE_DARK, BLUE_MEDIUM][index],
            linestyle=["-", "--"][index], linewidth=2.2,
            label=f"{model_name} (AUC={result['roc_auc']:.3f})",
        )
    plt.plot([0, 1], [0, 1], ":", color=BLUE_PALE, linewidth=1.4)
    plt.xlabel("False-positive rate")
    plt.ylabel("True-positive rate")
    plt.title("Held-out test ROC curves")
    plt.legend()
    plt.tight_layout()
    plt.savefig(output_dir / "roc_curves.png", dpi=180)
    plt.close()

    figure, axes = plt.subplots(1, 2, figsize=(8, 3.5))
    max_count = max(
        confusion_matrix(result["y_true"], result["prediction"], labels=[0, 1]).max()
        for result in metrics["models"].values()
    )
    for axis, (model_name, result) in zip(axes, metrics["models"].items(), strict=True):
        matrix = confusion_matrix(result["y_true"], result["prediction"], labels=[0, 1])
        axis.imshow(matrix, cmap="Blues", vmin=0, vmax=max_count)
        axis.set_title(model_name)
        axis.set_xlabel("Predicted")
        axis.set_ylabel("Actual")
        for row in range(2):
            for column in range(2):
                axis.text(
                    column, row, str(matrix[row, column]), ha="center", va="center",
                    color="white" if matrix[row, column] > max_count / 2 else BLUE_DARK,
                )
        axis.set_xticks([0, 1], ["Down", "Up"])
        axis.set_yticks([0, 1], ["Down", "Up"])
    figure.suptitle("Held-out test confusion matrices")
    figure.tight_layout()
    figure.savefig(output_dir / "confusion_matrices.png", dpi=180)
    plt.close(figure)

    metric_names = ["accuracy", "f1_upward", "roc_auc"]
    model_names = list(metrics["models"])
    values = [[metrics["models"][name][metric] for name in model_names] for metric in metric_names]
    x = np.arange(len(metric_names))
    width = 0.35
    figure, axis = plt.subplots(figsize=(7, 4))
    for index, model_name in enumerate(model_names):
        axis.bar(
            x + (index - 0.5) * width, [row[index] for row in values], width,
            label=model_name, color=[BLUE_DARK, BLUE_LIGHT][index],
            edgecolor=BLUE_DARK, hatch=[None, "//"][index],
        )
    axis.set_xticks(x, metric_names)
    axis.set_ylim(0, 1)
    axis.set_ylabel("Score")
    axis.set_title("Held-out test metrics")
    axis.legend()
    figure.tight_layout()
    figure.savefig(output_dir / "model_metric_comparison.png", dpi=180)
    plt.close(figure)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--news", type=Path, required=True)
    parser.add_argument("--prices", type=Path, required=True)
    parser.add_argument("--sentiment", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, default=Path("outputs"))
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    news = pd.read_csv(args.news, dtype=str, keep_default_na=False)
    sentiment = pd.read_csv(args.sentiment)
    required_scores = {
        "news_id",
        "session_date",
        "positive_probability",
        "negative_probability",
        "neutral_probability",
        "sentiment_score",
    }
    if not required_scores.issubset(sentiment.columns):
        raise ValueError(
            f"Sentiment cache is missing: {sorted(required_scores - set(sentiment.columns))}"
        )
    probability_sum = sentiment[
        ["positive_probability", "negative_probability", "neutral_probability"]
    ].sum(axis=1)
    if not np.allclose(probability_sum, 1.0, atol=1e-5):
        raise AssertionError("Cached FinBERT probabilities do not sum to one.")
    if set(news["news_id"]) != set(sentiment["news_id"]):
        raise AssertionError("News and sentiment caches do not contain the same headline IDs.")
    session_sentiment = (
        sentiment
        .groupby("session_date", as_index=False)
        .agg(
            sentiment_score=("sentiment_score", "mean"),
            headline_count=("news_id", "nunique"),
        )
        .sort_values("session_date")
    )
    prices = load_prices(args.prices)
    modeling = prices.merge(session_sentiment, on="session_date", how="inner")
    modeling = modeling.dropna(
        subset=PRICE_FEATURES + ["sentiment_score", "next_return", "label", "next_session_date"]
    ).copy()
    modeling["label"] = modeling["label"].astype(int)
    modeling = modeling.sort_values("session_date").reset_index(drop=True)
    if len(modeling) < 10 or modeling["label"].nunique() < 2:
        raise ValueError("The matched modeling table needs at least ten rows and both classes.")
    split_index = int(np.floor(len(modeling) * 0.8))
    test_start_date = modeling.loc[split_index, "session_date"]
    train = modeling.iloc[:split_index].copy()
    test = modeling.iloc[split_index:].copy()
    train = train.loc[train["next_session_date"] < test_start_date].copy()
    if train.empty or train["label"].nunique() < 2 or test["label"].nunique() < 2:
        raise ValueError(
            "The chronological split must contain both classes after leakage filtering."
        )

    model_inputs = {
        "Model A (price only)": PRICE_FEATURES,
        "Model B (price + sentiment)": PRICE_FEATURES + ["sentiment_score"],
    }
    metrics: dict[str, object] = {"models": {}}
    prediction_frame = test[["session_date", "label", "next_session_date"]].rename(
        columns={"label": "actual_label"}
    )
    for model_name, features in model_inputs.items():
        scaler = StandardScaler()
        train_values = scaler.fit_transform(train[features])
        test_values = scaler.transform(test[features])
        model = LogisticRegression(C=1, penalty="l2", max_iter=1000, random_state=507)
        model.fit(train_values, train["label"])
        probability = model.predict_proba(test_values)[:, 1]
        prediction = (probability >= 0.5).astype(int)
        model_result = {
            "accuracy": float(accuracy_score(test["label"], prediction)),
            "f1_upward": float(f1_score(test["label"], prediction, pos_label=1)),
            "roc_auc": float(roc_auc_score(test["label"], probability)),
            "features": features,
            "y_true": test["label"].astype(int).tolist(),
            "prediction": prediction.astype(int).tolist(),
            "probability": probability.astype(float).tolist(),
        }
        metrics["models"][model_name] = model_result
        safe_name = "model_a" if model_name.startswith("Model A") else "model_b"
        prediction_frame[f"{safe_name}_probability"] = probability
        prediction_frame[f"{safe_name}_prediction"] = prediction
    auc_delta = (
        metrics["models"]["Model B (price + sentiment)"]["roc_auc"]
        - metrics["models"]["Model A (price only)"]["roc_auc"]
    )
    metrics["delta_auc_model_b_minus_a"] = float(auc_delta)
    # Paired resampling keeps the two models on identical held-out sessions.
    rng = np.random.default_rng(507)
    labels = test["label"].to_numpy(dtype=int)
    prob_a = np.asarray(metrics["models"]["Model A (price only)"]["probability"])
    prob_b = np.asarray(metrics["models"]["Model B (price + sentiment)"]["probability"])
    paired_deltas = []
    for _ in range(2000):
        sample = rng.integers(0, len(labels), size=len(labels))
        if np.unique(labels[sample]).size == 2:
            paired_deltas.append(
                roc_auc_score(labels[sample], prob_b[sample])
                - roc_auc_score(labels[sample], prob_a[sample])
            )
    metrics["delta_auc_paired_bootstrap_95ci"] = [
        float(value) for value in np.percentile(paired_deltas, [2.5, 97.5])
    ]
    metrics["delta_auc_bootstrap_resamples"] = len(paired_deltas)
    metrics["train_rows"] = len(train)
    metrics["test_rows"] = len(test)
    metrics["train_start"] = train["session_date"].min()
    metrics["train_end"] = train["session_date"].max()
    metrics["test_start"] = test["session_date"].min()
    metrics["test_end"] = test["session_date"].max()
    metrics["test_start_date_for_label_guard"] = test_start_date
    metrics["full_session_counts"] = session_counts(modeling)
    metrics["training_session_counts"] = session_counts(train)
    metrics["test_session_counts"] = session_counts(test)
    metrics["full_date_range"] = {
        "start": modeling["session_date"].min(),
        "end": modeling["session_date"].max(),
    }
    metrics["training_date_range"] = {
        "start": train["session_date"].min(),
        "end": train["session_date"].max(),
    }
    metrics["test_date_range"] = {
        "start": test["session_date"].min(),
        "end": test["session_date"].max(),
    }
    metrics["same_test_sessions_for_model_a_and_model_b"] = True
    metrics["test_sessions"] = test["session_date"].tolist()
    modeling.to_csv(args.output_dir / "modeling_data.csv", index=False)
    prediction_frame.to_csv(args.output_dir / "test_predictions.csv", index=False)
    comparison = pd.DataFrame({
        "metric": ["accuracy", "f1_upward", "roc_auc"],
        "model_a": [
            metrics["models"]["Model A (price only)"][metric]
            for metric in ["accuracy", "f1_upward", "roc_auc"]
        ],
        "model_b": [
            metrics["models"]["Model B (price + sentiment)"][metric]
            for metric in ["accuracy", "f1_upward", "roc_auc"]
        ],
        "delta_model_b_minus_a": [
            metrics["models"]["Model B (price + sentiment)"][metric]
            - metrics["models"]["Model A (price only)"][metric]
            for metric in ["accuracy", "f1_upward", "roc_auc"]
        ],
    })
    comparison.to_csv(args.output_dir / "model_comparison.csv", index=False)
    dataset_summary = {
        "full_matched_rows": len(modeling),
        "full_session_counts": session_counts(modeling),
        "full_upward_proportion": float(modeling["label"].mean()),
        "training_rows_after_label_guard": len(train),
        "training_session_counts": session_counts(train),
        "training_upward_proportion": float(train["label"].mean()),
        "test_rows": len(test),
        "test_session_counts": session_counts(test),
        "test_upward_proportion": float(test["label"].mean()),
        "news_bearing_session_start": modeling["session_date"].min(),
        "news_bearing_session_end": modeling["session_date"].max(),
        "full_date_range": {
            "start": modeling["session_date"].min(),
            "end": modeling["session_date"].max(),
        },
        "training_date_range": {
            "start": train["session_date"].min(),
            "end": train["session_date"].max(),
        },
        "test_date_range": {
            "start": test["session_date"].min(),
            "end": test["session_date"].max(),
        },
        "same_test_sessions_for_model_a_and_model_b": True,
        "test_sessions": test["session_date"].tolist(),
        "unique_headlines": int(sentiment["news_id"].nunique()),
    }
    (args.output_dir / "dataset_summary.json").write_text(
        json.dumps(dataset_summary, indent=2) + "\n", encoding="utf-8"
    )
    (args.output_dir / "model_results.json").write_text(
        json.dumps(metrics, indent=2) + "\n", encoding="utf-8"
    )
    save_figures(modeling, prediction_frame, metrics, args.output_dir)
    manifest = {
        "created_at": datetime.now(UTC).isoformat(),
        "python_version": platform.python_version(),
        "numpy_version": np.__version__,
        "pandas_version": pd.__version__,
        "scikit_learn_version": __import__("sklearn").__version__,
        "chronological_split": True,
        "shuffle": False,
        "standard_scaler_fit_on": "training rows only",
        "same_rows_and_labels_for_models": True,
        "train_test_date_overlap": bool(set(train["session_date"]) & set(test["session_date"])),
        "training_label_guard": "drop training rows whose next session is on or after test start",
    }
    if manifest["train_test_date_overlap"]:
        raise AssertionError("Train and test session dates overlap.")
    (args.output_dir / "analysis_manifest.json").write_text(
        json.dumps(manifest, indent=2) + "\n", encoding="utf-8"
    )
    print(
        json.dumps(
            {
                "dataset": dataset_summary,
                "model_metrics": comparison.to_dict("records"),
                "delta_auc": auc_delta,
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
