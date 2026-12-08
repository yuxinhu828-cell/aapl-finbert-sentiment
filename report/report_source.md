# Does Financial News Sentiment Improve Next-Day AAPL Direction?

Yuxin Hu — DATASCI 507 Final Project

The authoritative editable IEEE conference source is
[`report_source.tex`](report_source.tex), generated from
[`report_template.tex`](report_template.tex) and executed outputs by
`python scripts/build_ieee_report.py`. The submitted PDF is
[`final_report.pdf`](final_report.pdf). This Markdown copy records the key
results for review.

## Abstract

We tested whether the frozen ProsusAI/finbert model's daily headline sentiment
adds predictive value beyond historical prices for next-session AAPL direction.
The pinned extract contains 8,185 cleaned headlines and 1,006 price sessions.
After alignment and feature construction, 448 news-bearing sessions remained;
the chronological test set contains 90. The price-only logistic regression had
ROC-AUC 0.444, accuracy 0.567, and upward-class F1 0.715. Adding sentiment gave
ROC-AUC 0.421, accuracy 0.556, and F1 0.697. Delta AUC was -0.023; a paired
2,000-resample bootstrap gave a descriptive 95% interval of [-0.098, 0.049].

## Related work

Financial sentiment analysis has moved from word counts toward models trained
on financial language. Loughran and McDonald (2011) showed that general
sentiment dictionaries can misread financial terms. Malo et al. (2014)
introduced the human-annotated Financial PhraseBank for sentence-level
classification. Araci (2019) applied domain-adapted language modeling in
FinBERT; the ProsusAI checkpoint used here was fine-tuned on PhraseBank.
Reliable sentiment classification alone does not establish whether the score
predicts next-session stock direction.

More recent work links financial text with forecasting. FinGPT emphasizes
financial-data curation and lightweight model adaptation (Yang, Liu, & Wang,
2023). FNSPID combines time-aligned news and prices and reports modest
sentiment gains in a transformer-based forecasting experiment (Dong, Fan, &
Peng, 2024). Those settings differ from our single-stock test. We hold the
AAPL price features, labels, and chronological test dates fixed, adding only
one daily mean score from frozen FinBERT to a separate logistic regression.
This isolates the feature's incremental value without testing fine-tuning or
alternative forecasting architectures.

## Data and method

The news input derives from the pinned FNSPID release, and adjusted closes
from the authors' pinned AAPL price file. No news records occur in 2021. A
total of 8,162 of 8,185 headlines have midnight UTC timestamps, treated as
date-only and assigned to the first eligible price session strictly after the
source date. The other 23 timestamps use the first actual NYSE close at or
after publication, including early-close sessions. The upstream cleaning
excluded six headlines naming a later date than their source timestamp.

| Source year | Cleaned headlines | Share |
| --- | ---: | ---: |
| 2020 | 464 | 5.7% |
| 2021 | 0 | 0.0% |
| 2022 | 2,847 | 34.8% |
| 2023 | 4,874 | 59.5% |

The source is discontinuous, and the test period is wholly in 2023. The
reported holdout does not evaluate performance across a continuous four-year
news history.

For a headline, score = P(positive) - P(negative); the session feature is its
mean over headlines aligned to that date. Model A has recent adjusted-close
return, five-session momentum, and five-session sample volatility. Model B
adds daily sentiment. The label is 1 when the next-session return is positive
and 0 otherwise. Both models are L2 logistic regressions with C=1 and a
training-only StandardScaler. Matched sessions are split 80/20 in date order,
without shuffling. A training row is removed if its target reaches the test
period, leaving 357 training and 90 identical test sessions. The test spans
2023-08-11 through 2023-12-18 and has 36 down/zero and 54 up labels.

## Executed results

Frozen FinBERT inference ran on CPU, batch size 16, with an actual model load
time of 19.97 seconds and inference time of 364.77 seconds for all 8,185
headlines. Predicted classes were 1,516 positive (18.5%), 1,752 negative
(21.4%), and 4,917 neutral (60.1%). The headline score had mean -0.0115,
sample SD 0.5066, minimum -0.9677, and maximum 0.9415.

| Held-out metric | Always up | Price only | Price + FinBERT | B minus A |
| --- | ---: | ---: | ---: | ---: |
| Accuracy | 0.600 | 0.567 | 0.556 | -0.011 |
| Upward F1 | 0.750 | 0.715 | 0.697 | -0.018 |
| ROC-AUC | 0.500 | 0.444 | 0.421 | -0.023 |

The 90-day majority-class accuracy is 0.600. Both models' accuracies are
below it, and both AUCs are below 0.5. In this specified test, sentiment did
not improve the model. The bootstrap interval includes zero, so the sign of a
small difference is uncertain. The constant-score always-up baseline has
ROC-AUC 0.500.

| Test errors (actual / predicted) | Price only | Price + FinBERT |
| --- | ---: | ---: |
| True down/zero | 2 | 4 |
| False up | 34 | 32 |
| False down/zero | 5 | 8 |
| True up | 49 | 46 |

Adding sentiment reduced false-up errors by two but increased false-down
errors by three. Both models mainly predicted the upward class. The PDF has
five figures: daily sentiment distribution, next-session label distribution,
fitted-model metric comparison, ROC curves, and the two confusion matrices.

## Limitations

Only news-bearing AAPL sessions are tested. The source omits 2021 news and
most publication times lack reliable intraday precision; residual source-date
errors may remain. Delaying date-only news reduces one form of look-ahead
risk but may discard timely information. Averaging sentiment ignores source
quality, within-session timing, and article volume. One stock, one split, and
90 test days limit generalization; serial dependence may make the paired
bootstrap interval too narrow. These predictive metrics do not establish
causality or trading profitability.

## Verified sources

- Tetlock, P. C. (2007). Giving content to investor sentiment: The role of
  media in the stock market. *The Journal of Finance, 62*(3), 1139–1168.
  [doi:10.1111/j.1540-6261.2007.01232.x](https://doi.org/10.1111/j.1540-6261.2007.01232.x).
- Araci, D. (2019). *FinBERT: Financial sentiment analysis with pre-trained
  language models*. [arXiv:1908.10063](https://arxiv.org/abs/1908.10063).
- Dong, Z., Fan, X., & Peng, Z. (2024). *FNSPID: A comprehensive financial
  news dataset in time series*. [arXiv:2402.06698](https://arxiv.org/abs/2402.06698).
- Loughran, T., & McDonald, B. (2011). When is a liability not a liability?
  Textual analysis, dictionaries, and 10-Ks. *The Journal of Finance, 66*(1),
  35–65.
- Malo, P., Sinha, A., Korhonen, P., Wallenius, J., & Takala, P. (2014).
  Good debt or bad debt: Detecting semantic orientations in economic texts.
  *Journal of the Association for Information Science and Technology, 65*(4),
  782–796. [doi:10.1002/asi.23062](https://doi.org/10.1002/asi.23062).
- Yang, H., Liu, X.-Y., & Wang, C. D. (2023). *FinGPT: Open-source financial
  large language models*. [arXiv:2306.06031](https://arxiv.org/abs/2306.06031).
- [ProsusAI/finbert](https://huggingface.co/ProsusAI/finbert), model revision
  `0bc2ac10dda6929bcb1f77ccc43c7ec5c424f031`.
- Pinned FNSPID news and AAPL prices: see
  [`data/inputs/source_data_audit.json`](../data/inputs/source_data_audit.json).
