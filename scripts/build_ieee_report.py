#!/usr/bin/env python3
"""Fill the official IEEEtran conference template using executed experiment results."""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
from pathlib import Path
from xml.sax.saxutils import escape

import pandas as pd


def read(path: Path) -> dict:
    if not path.exists():
        raise FileNotFoundError(f"Missing executed result: {path}")
    return json.loads(path.read_text(encoding="utf-8"))


def build_reportlab_fallback(report_path: Path, outputs: Path, values: dict) -> None:
    """Build a readable two-column PDF when no TeX compiler is installed."""
    try:
        from PIL import Image as PILImage
        from reportlab.lib import colors
        from reportlab.lib.enums import TA_CENTER
        from reportlab.lib.pagesizes import letter
        from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
        from reportlab.lib.units import inch
        from reportlab.platypus import (
            BaseDocTemplate,
            Frame,
            Image,
            NextPageTemplate,
            PageTemplate,
            Paragraph,
            Spacer,
            Table,
            TableStyle,
            FrameBreak,
        )
    except ImportError as error:
        raise RuntimeError(
            "No TeX compiler or reportlab fallback is available for PDF generation."
        ) from error

    page_width, page_height = letter
    margin = 0.55 * inch
    column_gap = 0.20 * inch
    column_width = (page_width - 2 * margin - column_gap) / 2
    top_height = 1.72 * inch
    body_bottom = 0.48 * inch
    body_top = page_height - margin - top_height - 0.10 * inch
    body_height = body_top - body_bottom
    first_frames = [
        Frame(
            margin,
            page_height - margin - top_height,
            page_width - 2 * margin,
            top_height,
            id="title",
            leftPadding=0,
            rightPadding=0,
            topPadding=0,
            bottomPadding=0,
        ),
        Frame(
            margin,
            body_bottom,
            column_width,
            body_height,
            id="first_left",
            leftPadding=0,
            rightPadding=7,
            topPadding=0,
            bottomPadding=0,
        ),
        Frame(
            margin + column_width + column_gap,
            body_bottom,
            column_width,
            body_height,
            id="first_right",
            leftPadding=7,
            rightPadding=0,
            topPadding=0,
            bottomPadding=0,
        ),
    ]
    body_frames = [
        Frame(
            margin,
            body_bottom,
            column_width,
            page_height - margin - body_bottom,
            id="body_left",
            leftPadding=0,
            rightPadding=7,
            topPadding=0,
            bottomPadding=0,
        ),
        Frame(
            margin + column_width + column_gap,
            body_bottom,
            column_width,
            page_height - margin - body_bottom,
            id="body_right",
            leftPadding=7,
            rightPadding=0,
            topPadding=0,
            bottomPadding=0,
        ),
    ]

    def draw_page_number(canvas, document) -> None:
        canvas.saveState()
        canvas.setFont("Times-Roman", 7)
        canvas.setFillColor(colors.HexColor("#555555"))
        canvas.drawCentredString(page_width / 2, 0.24 * inch, str(document.page))
        canvas.restoreState()

    document = BaseDocTemplate(
        str(report_path),
        pagesize=letter,
        leftMargin=margin,
        rightMargin=margin,
        topMargin=margin,
        bottomMargin=body_bottom,
        title="Does Financial News Sentiment Improve Next-Day AAPL Direction?",
        author="Yuxin Hu",
    )
    document.addPageTemplates(
        [
            PageTemplate(id="First", frames=first_frames, onPage=draw_page_number),
            PageTemplate(id="Body", frames=body_frames, onPage=draw_page_number),
        ]
    )

    base_styles = getSampleStyleSheet()
    title_style = ParagraphStyle(
        "ReportTitle",
        parent=base_styles["Title"],
        fontName="Times-Bold",
        fontSize=18,
        leading=21,
        alignment=TA_CENTER,
        spaceAfter=6,
    )
    author_style = ParagraphStyle(
        "ReportAuthor",
        parent=base_styles["Normal"],
        fontName="Times-Roman",
        fontSize=9,
        leading=11,
        alignment=TA_CENTER,
    )
    abstract_style = ParagraphStyle(
        "Abstract",
        parent=base_styles["BodyText"],
        fontName="Times-Roman",
        fontSize=8.3,
        leading=9.8,
        alignment=TA_CENTER,
        leftIndent=0.25 * inch,
        rightIndent=0.25 * inch,
        spaceBefore=8,
    )
    keyword_style = ParagraphStyle(
        "Keywords",
        parent=abstract_style,
        fontName="Times-Italic",
        spaceBefore=4,
    )
    body_style = ParagraphStyle(
        "Body",
        parent=base_styles["BodyText"],
        fontName="Times-Roman",
        fontSize=8.25,
        leading=9.8,
        firstLineIndent=9,
        alignment=4,
        spaceAfter=4,
    )
    no_indent_style = ParagraphStyle(
        "NoIndent",
        parent=body_style,
        firstLineIndent=0,
    )
    section_style = ParagraphStyle(
        "Section",
        parent=base_styles["Heading2"],
        fontName="Times-Bold",
        fontSize=9.5,
        leading=11,
        alignment=TA_CENTER,
        spaceBefore=5,
        spaceAfter=4,
    )
    subsection_style = ParagraphStyle(
        "Subsection",
        parent=base_styles["Heading3"],
        fontName="Times-Bold",
        fontSize=8.5,
        leading=10,
        spaceBefore=4,
        spaceAfter=2,
    )
    caption_style = ParagraphStyle(
        "Caption",
        parent=base_styles["BodyText"],
        fontName="Times-Roman",
        fontSize=7.2,
        leading=8.3,
        alignment=0,
        spaceBefore=2,
        spaceAfter=4,
    )
    table_style = ParagraphStyle(
        "TableText",
        parent=base_styles["BodyText"],
        fontName="Times-Roman",
        fontSize=6.7,
        leading=7.6,
        alignment=0,
    )
    table_head_style = ParagraphStyle(
        "TableHead",
        parent=table_style,
        fontName="Times-Bold",
    )
    reference_style = ParagraphStyle(
        "Reference",
        parent=body_style,
        fontSize=7.1,
        leading=8.2,
        leftIndent=7,
        firstLineIndent=-7,
        spaceAfter=3,
    )

    def paragraph(text: str, style=body_style) -> Paragraph:
        return Paragraph(escape(str(text)), style)

    def section(number: str, title: str) -> Paragraph:
        return paragraph(f"{number}. {title}", section_style)

    def subsection(letter: str, title: str) -> Paragraph:
        return paragraph(f"{letter}. {title}", subsection_style)

    def cell(text: str, header: bool = False) -> Paragraph:
        return paragraph(text, table_head_style if header else table_style)

    def report_table(data: list[list[str]], widths: list[float]) -> Table:
        table = Table(
            [[cell(item, row == 0) for item in row_data] for row, row_data in enumerate(data)],
            colWidths=widths,
            repeatRows=1,
            hAlign="LEFT",
        )
        table.setStyle(
            TableStyle(
                [
                    ("LINEABOVE", (0, 0), (-1, 0), 0.55, colors.black),
                    ("LINEBELOW", (0, 0), (-1, 0), 0.3, colors.black),
                    ("LINEBELOW", (0, -1), (-1, -1), 0.55, colors.black),
                    ("VALIGN", (0, 0), (-1, -1), "TOP"),
                    ("LEFTPADDING", (0, 0), (-1, -1), 2),
                    ("RIGHTPADDING", (0, 0), (-1, -1), 2),
                    ("TOPPADDING", (0, 0), (-1, -1), 2),
                    ("BOTTOMPADDING", (0, 0), (-1, -1), 2),
                ]
            )
        )
        return table

    def add_figure(story: list, filename: str, caption: str, max_height: float = 1.55 * inch) -> None:
        image_path = outputs / filename
        if not image_path.exists():
            return
        with PILImage.open(image_path) as source:
            image_width, image_height = source.size
        image_height = min(
            max_height,
            column_width * image_height / image_width,
        )
        image_width = column_width
        story.extend(
            [
                Spacer(1, 3),
                Image(str(image_path), width=image_width, height=image_height),
                paragraph(caption, caption_style),
            ]
        )

    v = values
    story: list = [
        paragraph("Does Financial News Sentiment Improve Next-Day AAPL Direction?", title_style),
        paragraph("Yuxin Hu<br/>DATASCI 507 Final Project<br/>University of Michigan", author_style),
        paragraph(
            "Abstract—We test whether frozen FinBERT headline sentiment adds predictive value "
            "beyond historical prices for next-session AAPL direction. The pinned 2020–2023 "
            f"extract contains {v['HEADLINES']} headlines and yields {v['MATCHED']} news-bearing "
            f"modeling sessions. On {v['TEST']} chronological held-out sessions, price-only "
            f"logistic regression achieved ROC-AUC {v['A_AUC']}; adding sentiment gave "
            f"{v['B_AUC']} (Delta AUC {v['SIGNED_DELTA_AUC']}). Accuracy was {v['A_ACC']} "
            f"versus {v['B_ACC']}; upward-class F1 was {v['A_F1']} versus {v['B_F1']}. "
            f"The bootstrap interval includes zero: [{v['CI_LOW']}, {v['CI_HIGH']}].",
            abstract_style,
        ),
        paragraph(
            "Index Terms—FinBERT, financial news, AAPL, sentiment analysis, logistic regression",
            keyword_style,
        ),
        NextPageTemplate("Body"),
        FrameBreak(),
        section("I", "Introduction"),
        paragraph(
            "Financial headlines may capture earnings, product, and regulatory information "
            "before it is fully reflected in prices. Prior work motivates testing whether text "
            "contains predictive information, while historical prices provide a transparent "
            "baseline. This project asks whether a frozen financial-language model supplies "
            "useful additional information for predicting the direction of AAPL's next "
            "trading-session adjusted-close return. The comparison is predictive; it does not "
            "estimate a causal news effect or trading profit."
        ),
        section("II", "Related Work"),
        paragraph(
            "Financial sentiment analysis has moved from word counts toward models trained on "
            "financial language. Loughran and McDonald showed that general dictionaries can "
            "misread financial terms [2]. Malo et al. introduced the human-annotated Financial "
            "PhraseBank [3]. Araci applied domain-adapted language modeling in FinBERT [4], "
            "and the ProsusAI checkpoint was fine-tuned on PhraseBank [5]. Good sentence-level "
            "sentiment classification does not itself establish next-session predictability."
        ),
        paragraph(
            "Recent work connects text more directly with forecasting. FinGPT emphasizes "
            "curated financial data and lightweight adaptation [6]. FNSPID combines time-aligned "
            "news and prices and reports modest sentiment gains in a transformer-based "
            "experiment [7]. Those settings differ from this single-stock test. We hold AAPL "
            "price features, labels, and chronological test dates fixed, adding one daily mean "
            "FinBERT score to a separate logistic regression. This tests the score's incremental "
            "value without fine-tuning or comparing forecasting architectures."
        ),
        section("III", "Data and Methods"),
        subsection("A", "Data audit and timing"),
        paragraph(
            f"The supplied extract contains {v['HEADLINES']} cleaned headlines and "
            f"{v['PRICE_ROWS']} adjusted-close price sessions. The news extract covers 2020, "
            "2022, and 2023, with no 2021 news; 2020 coverage is limited to March–June. "
            f"Deduplication removed {v['URL_DEDUP_REMOVED']} URL duplicates and "
            f"{v['HEADLINE_DEDUP_REMOVED']} headline duplicates; {v['INVALID_REMOVED']} "
            f"invalid and {v['UNRESOLVED_REMOVED']} unresolved rows were removed."
        ),
        paragraph(
            f"Of the retained headlines, {v['DATE_ONLY']} have exactly midnight UTC recorded. "
            "We treat those values as date-only because publication-time precision is "
            "unverified, assigning them to the first price session strictly after their source "
            f"date. The other {v['TIMESTAMPED']} timestamps use the first uploaded session "
            "whose scheduled close occurs at or after publication, including early-close days. "
            f"News after a close or on a nontrading day moves forward. The audit found "
            f"{v['POST_CUTOFF']} post-cutoff feature violations."
        ),
    ]
    story.append(
        report_table(
            [
                ["Audit or construction step", "Count"],
                ["Price sessions", str(v["PRICE_ROWS"])],
                ["Cleaned news rows", str(v["NEWS_ROWS"])],
                ["Date-only UTC timestamps", str(v["DATE_ONLY"])],
                ["Timestamped records", str(v["TIMESTAMPED"])],
                ["Post-cutoff violations", str(v["POST_CUTOFF"])],
                ["Shared modeling sessions", str(v["MATCHED"])],
            ],
            [column_width * 0.73, column_width * 0.27],
        )
    )
    story.extend(
        [
            paragraph("Table 1. Data audit and sample construction.", caption_style),
            subsection("B", "Features, labels, and models"),
            paragraph(
                "For each news-bearing session t, frozen FinBERT returns positive, negative, "
                "and neutral probabilities for every headline. We compute the daily mean score "
                "as the mean of positive probability minus negative probability. Price features "
                "are the latest adjusted-close return, five-session cumulative return, and "
                "sample standard deviation of the latest five daily returns. The binary target "
                "is one when the next-session return is positive; zero returns belong to class 0."
            ),
            paragraph(
                "Model A is an L2 logistic regression with the three price features. Model B is "
                "a separate L2 logistic regression with the same features plus the daily sentiment "
                f"score. Both use C=1, a 0.5 classification threshold, and a StandardScaler fit "
                "on training rows only."
            ),
            subsection("C", "Chronological evaluation"),
            paragraph(
                f"The modeling table contains {v['MATCHED']} sessions from {v['FULL_START']} "
                f"through {v['FULL_END']}, including {v['FULL_DOWN']} down/zero and "
                f"{v['FULL_UP']} upward labels. It is sorted by date and split chronologically "
                f"80/20 without shuffling. The split index is {v['SPLIT_INDEX']} before the "
                f"label guard; one row is removed because its next-session label would reach "
                "the test period."
            ),
            paragraph(
                f"Both models therefore use the same {v['TRAIN']} training sessions and "
                f"{v['TEST']} held-out test sessions, from {v['TEST_START']} through "
                f"{v['TEST_END']}. The held-out test set contained {v['TEST']} AAPL trading "
                f"sessions: {v['TEST_DOWN']} down/zero and {v['TEST_UP']} up. We report "
                "accuracy, upward-class F1, ROC-AUC, and Delta AUC (Model B minus Model A). "
                "A paired 2,000-resample bootstrap describes uncertainty; it is exploratory "
                "because adjacent sessions may be dependent."
            ),
            section("IV", "Results"),
            subsection("A", "FinBERT output"),
            paragraph(
                f"The frozen ProsusAI/finbert model ran on {v['DEVICE']} with batch size "
                f"{v['BATCH']} and pinned revision prefix {v['MODEL_REVISION']}. Loading took "
                f"{v['LOAD_TIME']} seconds and inference over {v['HEADLINES']} headlines took "
                f"{v['INFER_TIME']} seconds. Predicted classes were {v['POS_COUNT']} positive "
                f"({v['POS_PCT']}%), {v['NEG_COUNT']} negative ({v['NEG_PCT']}%), and "
                f"{v['NEU_COUNT']} neutral ({v['NEU_PCT']}%). The score had mean "
                f"{v['SCORE_MEAN']}, sample SD {v['SCORE_SD']}, minimum {v['SCORE_MIN']}, "
                f"and maximum {v['SCORE_MAX']}."
            ),
        ]
    )
    add_figure(
        story,
        "sentiment_distribution.png",
        "Fig. 1. Daily mean FinBERT sentiment on news-bearing AAPL sessions.",
    )
    add_figure(
        story,
        "label_distribution.png",
        f"Fig. 2. Next-session labels in the {v['MATCHED']} matched sessions; down includes zero.",
    )
    story.extend(
        [
            subsection("B", "Held-out prediction"),
            paragraph(
                f"Table 2 compares the models on identical test dates with an always-up "
                f"majority baseline. The baseline has accuracy {v['MAJORITY']} and upward F1 "
                f"{v['MAJORITY_F1']}. Model A achieved accuracy {v['A_ACC']}, upward F1 "
                f"{v['A_F1']}, and ROC-AUC {v['A_AUC']}; Model B achieved {v['B_ACC']}, "
                f"{v['B_F1']}, and {v['B_AUC']}. Adding sentiment {v['CONCLUSION'].split(' adding sentiment ')[-1].split(' ROC-AUC')[0]} "
                f"ROC-AUC by {v['SIGNED_DELTA_AUC']}."
            ),
        ]
    )
    story.append(
        report_table(
            [
                ["Model", "Accuracy", "Upward F1", "ROC-AUC"],
                ["Always up", str(v["MAJORITY"]), str(v["MAJORITY_F1"]), "0.500"],
                ["Price only (A)", str(v["A_ACC"]), str(v["A_F1"]), str(v["A_AUC"])],
                ["Price + sentiment (B)", str(v["B_ACC"]), str(v["B_F1"]), str(v["B_AUC"])],
                ["B minus A", str(v["DELTA_ACC"]), str(v["DELTA_F1"]), str(v["SIGNED_DELTA_AUC"])],
            ],
            [column_width * 0.43, column_width * 0.19, column_width * 0.19, column_width * 0.19],
        )
    )
    story.extend(
        [
            paragraph(f"Table 2. Held-out metrics on {v['TEST']} AAPL sessions.", caption_style),
        ]
    )
    add_figure(
        story,
        "model_metric_comparison.png",
        "Fig. 3. Accuracy, upward-class F1, and ROC-AUC for the two fitted models.",
    )
    add_figure(
        story,
        "roc_curves.png",
        "Fig. 4. ROC curves on the same chronological test sessions.",
    )
    story.extend(
        [
            subsection("C", "Classification errors"),
            paragraph(
                f"At the 0.5 threshold, Model A correctly identified {v['A_TP']} up sessions "
                f"and {v['A_TN']} down/zero sessions; it made {v['A_FP']} false-up and "
                f"{v['A_FN']} false-down predictions. Model B correctly identified {v['B_TP']} "
                f"up and {v['B_TN']} down/zero sessions, with {v['B_FP']} false-up and "
                f"{v['B_FN']} false-down predictions. Sentiment reduced false-up errors by "
                f"{v['FP_REDUCTION']} but increased false-down errors by {v['FN_INCREASE']}."
            ),
        ]
    )
    add_figure(
        story,
        "confusion_matrices.png",
        "Fig. 5. Held-out confusion matrices; rows are actual and columns predicted.",
    )
    story.extend(
        [
            subsection("D", "Interpretation"),
            paragraph(
                f"Both model accuracies were below the always-up baseline, and both ROC-AUC "
                f"values were below 0.5 on this held-out sample. The sentiment model's AUC "
                f"was lower by {v['DELTA_AUC']}. The paired bootstrap interval was "
                f"[{v['CI_LOW']}, {v['CI_HIGH']}], which includes zero. Therefore, the "
                "result does not establish that sentiment is generally harmful; it supports "
                "only the narrower conclusion that this frozen-score feature did not improve "
                "these two fitted logistic regressions on these dates."
            ),
            section("V", "Limitations"),
            paragraph(
                "The analysis includes only AAPL sessions with news, so it does not describe "
                "all trading days. Missing 2021 news, limited 2020 coverage, and concentration "
                "of observations in 2023 limit temporal generalization. Most publication times "
                "have date-only precision, and source-date errors may remain despite conservative "
                "alignment. Averaging sentiment ignores source quality, within-session timing, "
                "and article count beyond the mean."
            ),
            paragraph(
                f"A single {v['TEST']}-session test, one stock, one split, and a frozen classifier "
                "make small performance differences uncertain. The test size limits how "
                "confidently the observed small AUC difference can be interpreted. The paired "
                "bootstrap treats sessions as independent, while serial dependence could make "
                "its interval too narrow. No transaction costs, trading returns, or causal "
                "effects are estimated."
            ),
            section("VI", "Conclusion"),
            paragraph(
                f"On the {v['TEST']}-session chronological test, adding sentiment decreased "
                f"ROC-AUC relative to the price-only model ({v['A_AUC']} versus {v['B_AUC']}; "
                f"Delta AUC {v['SIGNED_DELTA_AUC']}). The interval includes zero, so the "
                "direction of the small difference is uncertain. This narrow predictive result "
                "does not establish a profitable or causal trading effect."
            ),
            section("References", ""),
        ]
    )
    references = [
        "[1] P. C. Tetlock, “Giving content to investor sentiment: The role of media in the stock market,” Journal of Finance, 2007.",
        "[2] T. Loughran and B. McDonald, “When is a liability not a liability? Textual analysis, dictionaries, and 10-Ks,” Journal of Finance, 2011.",
        "[3] P. Malo et al., “Good debt or bad debt: Detecting semantic orientations in economic texts,” JASIST, 2014.",
        "[4] D. Araci, “FinBERT: Financial sentiment analysis with pre-trained language models,” arXiv:1908.10063, 2019.",
        "[5] ProsusAI, “finbert,” Hugging Face model repository.",
        "[6] H. Yang, X.-Y. Liu, and C. D. Wang, “FinGPT: Open-source financial large language models,” arXiv:2306.06031, 2023.",
        "[7] Z. Dong, X. Fan, and Z. Peng, “FNSPID: A comprehensive financial news dataset in time series,” arXiv:2402.06698, 2024.",
        "[8] Z. Dong et al., “FNSPID dataset,” Hugging Face, revision bf9189c4, 2024.",
        "[9] Z. Dong et al., “AAPL stock-price data,” FNSPID GitHub repository, commit 4054842e.",
    ]
    story.extend(paragraph(reference, reference_style) for reference in references)
    document.build(story)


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
        "label_distribution.png", "model_metric_comparison.png",
        "confusion_matrices.png",
    ):
        if not (outputs / image).exists():
            raise FileNotFoundError(f"Missing model figure: {image}")
    a = metrics["models"]["Model A (price only)"]
    b = metrics["models"]["Model B (price + sentiment)"]
    delta = metrics["delta_auc_model_b_minus_a"]
    low, high = metrics["delta_auc_paired_bootstrap_95ci"]
    test = audit["chronological_split"]["test"]
    news_audit = audit["news_audit"]
    price_audit = audit["price_audit"]
    split = audit["chronological_split"]
    year_counts = audit["news_audit"]["source_year_counts"]
    if sum(year_counts.values()) != len(scores):
        raise ValueError("Source-year counts differ from scored headlines.")
    if a["y_true"] != b["y_true"] or len(a["y_true"]) != sample["test_rows"]:
        raise ValueError("Model test labels do not match.")
    if not sample["same_test_sessions_for_model_a_and_model_b"]:
        raise ValueError("Model test-session identity is not confirmed.")
    if not audit["chronological_split"]["same_test_sessions_for_model_a_and_model_b"]:
        raise ValueError("Audit does not confirm identical model test sessions.")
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
    delta_accuracy = b["accuracy"] - a["accuracy"]
    delta_f1 = b["f1_upward"] - a["f1_upward"]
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
        "TEST_UP_PCT": f"{100 * test['up'] / test['total']:.1f}",
        "FULL_DOWN": audit["shared_model_sessions"]["total"]["down_or_zero"],
        "FULL_UP": audit["shared_model_sessions"]["total"]["up"],
        "FULL_START": audit["shared_model_sessions"]["date_range"]["start"],
        "FULL_END": audit["shared_model_sessions"]["date_range"]["end"],
        "TRAIN_DOWN": split["training_after_label_guard"]["down_or_zero"],
        "TRAIN_UP": split["training_after_label_guard"]["up"],
        "TRAIN_UP_PCT": f"{100 * split['training_after_label_guard']['up'] / split['training_after_label_guard']['total']:.1f}",
        "FULL_UP_PCT": f"{100 * audit['shared_model_sessions']['total']['up'] / audit['shared_model_sessions']['total']['total']:.1f}",
        "DEVICE": str(run["device"]).upper(),
        "BATCH": run["batch_size"],
        "MODEL_REVISION": str(run["model_revision"])[:12],
        "HEADLINES": f"{n:,}",
        "NEWS_ROWS": news_audit["input_rows"],
        "PRICE_ROWS": price_audit["rows"],
        "DATE_ONLY": news_audit["midnight_utc_rows_treated_as_date_only"],
        "TIMESTAMPED": news_audit["alignment_type_counts"]["timestamped"],
        "POST_CUTOFF": news_audit["post_cutoff_feature_violations"],
        "URL_DEDUP_REMOVED": news_audit["rows_before_url_deduplication"] - news_audit["rows_after_url_deduplication"],
        "HEADLINE_DEDUP_REMOVED": news_audit["rows_before_headline_deduplication"] - news_audit["rows_after_headline_deduplication"],
        "INVALID_REMOVED": news_audit["invalid_rows_removed"],
        "UNRESOLVED_REMOVED": news_audit["unresolved_or_out_of_range_rows_removed"],
        "SPLIT_INDEX": split["split_index_before_label_guard"],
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
        "A_PRED_UP": a_fp + a_tp,
        "B_PRED_UP": b_fp + b_tp,
        "A_CORRECT": a_tn + a_tp,
        "B_CORRECT": b_tn + b_tp,
        "FP_REDUCTION": a_fp - b_fp,
        "FN_INCREASE": b_fn - a_fn,
        "DELTA_ACC": f"{delta_accuracy:+.3f}",
        "DELTA_F1": f"{delta_f1:+.3f}",
        "SIGNED_DELTA_AUC": f"{delta:+.3f}",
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
        raise RuntimeError(
            "The IEEE source was written, but final PDF compilation requires "
            "Tectonic or pdfLaTeX."
        )
    produced = report_dir / "report_source.pdf"
    if produced.resolve() != args.report_path.resolve():
        shutil.copyfile(produced, args.report_path)
    print(f"Wrote IEEEtran report: {args.report_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
