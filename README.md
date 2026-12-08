# AAPL news sentiment and next-session direction

DATASCI 507 final project by Yuxin Hu. This repository tests whether a frozen
`ProsusAI/finbert` headline sentiment feature improves AAPL next-session
direction prediction beyond a price-only logistic-regression baseline. The
submitted experiment has been executed; it is not a proposal or the earlier
100-headline pilot.

## Submitted result

The pinned input contains 8,185 cleaned AAPL headlines and 1,006 adjusted-close
price sessions. Conservative alignment yields 448 news-bearing modeling
sessions, 357 training sessions after the label-boundary guard, and 90
chronological test sessions (2023-08-11 to 2023-12-18; 36 down/zero and 54 up).
Both models use the same rows and labels.

| Test metric | Price only | Price + FinBERT |
| --- | ---: | ---: |
| Accuracy | 0.567 | 0.556 |
| Upward-class F1 | 0.715 | 0.697 |
| ROC-AUC | 0.444 | 0.421 |

Delta ROC-AUC (B minus A) is **-0.023**. A paired 2,000-resample bootstrap gives
a descriptive 95% interval of [-0.098, 0.049]. The 90-day majority-class
accuracy is 0.600. This sample provides no evidence that the added sentiment
feature improves the specified predictive model. It does not test trading
profitability or a causal news effect.

The frozen model ran on CPU with batch size 16. It produced 1,516 positive,
1,752 negative, and 4,917 neutral headline predictions; mean score
`P(positive)-P(negative)` was -0.0115 (sample SD 0.5066). Recorded model load
time was 19.97 seconds and inference time for all 8,185 headlines was 364.77
seconds. Timings describe the machine used for this run, not a performance
requirement.

## Reproduce

Use Python 3.10 or newer, install the Python packages, and run from this
repository root:

```bash
python -m pip install -r requirements.txt
python scripts/run_all.py
python -m pytest -q
```

The first full run downloads the pinned `ProsusAI/finbert` checkpoint. The
report builder uses the official IEEE conference `IEEEtran` class and the
`tectonic` command-line compiler. If Tectonic is unavailable, compile
`report/report_source.tex` in the [official IEEE conference Overleaf
template](https://www.overleaf.com/latex/templates/ieee-conference-template/grfzhhncsfqn).
Cached headline probabilities make later pipeline runs faster; the original
full-run timing is preserved when all scores are reused.

The default input files are included in `data/inputs/`, with pinned source
links, hashes, attribution, and cleaning notes in
[`data/inputs/README.md`](data/inputs/README.md) and
`data/inputs/source_data_audit.json`. The complete FNSPID dataset is about
29.6 GB, so the subset is packaged for reproducibility. The optional
`scripts/download_data.py` demonstrates acquisition from the upstream dataset
and Yahoo Finance, but those live sources can change and do not reproduce the
pinned submitted input exactly.

To substitute another compatible news/price pair:

```bash
python scripts/run_all.py --news path/to/news.csv --prices path/to/prices.csv
```

The news CSV needs a publication date or timestamp, headline, and URL. The
price CSV needs session date and adjusted close. `clean_and_align.py` accepts
the column names in the packaged inputs.

## Pipeline and outputs

1. `scripts/audit_uploaded_data.py` checks source-date quality, alignment,
   split counts, and leakage guards.
2. `scripts/clean_and_align.py` deduplicates headlines and assigns eligible
   NYSE sessions using the actual exchange close, including early closes.
3. `scripts/infer_finbert.py` performs frozen three-class inference and caches
   all headline probabilities.
4. `scripts/run_analysis.py` constructs price/sentiment features, fits the two
   L2 logistic regressions, evaluates identical held-out dates, and makes
   figures.
5. `scripts/build_ieee_report.py` fills the IEEEtran paper from verified
   executed JSON/CSV outputs and compiles `report/final_report.pdf`.

Key outputs are `outputs/finbert_headline_scores.csv`,
`outputs/inference_metadata.json`, `outputs/model_results.json`,
`outputs/model_comparison.csv`, `outputs/test_predictions.csv`, and the PNG
figures. The editable IEEE source is `report/report_source.tex`; the final PDF
is `report/final_report.pdf`.

## Limits and provenance

The news extract has no 2021 records and sparse 2020 coverage. A total of
8,162 of 8,185 timestamps are exactly midnight UTC; those are treated as
date-only and move to the first eligible session strictly after their source
date. Other timestamps use the first actual NYSE close at or after
publication. Six records with an explicitly later date in their title were
removed during upstream preparation. Additional source-date errors may
remain. Results apply only to news-bearing AAPL sessions in one chronological
split, not to all trading days or other stocks.

The FNSPID headlines are credited to Dong, Fan, and Peng and are reused for
noncommercial educational analysis under the dataset's CC BY-NC 4.0 license.
The README in `data/inputs/` records the precise dataset revision and price
source commit. The 100-headline scraper pilot from the proposal is separate
and is not used for final-model metrics.
