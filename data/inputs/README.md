# Pinned AAPL inputs

The two CSVs in this folder are the supplied, cleaned AAPL extract used for the
DATASCI 507 final experiment. They are included so that `python scripts/run_all.py`
can reproduce the submitted analysis without scanning the multi-gigabyte source
archives or retrieving revised market prices. `source_data_audit.json` records
their SHA-256 hashes, row counts, source URLs, and cleaning decisions. The input
files were verified against the hashes before analysis.

The headlines derive from the [FNSPID dataset](https://huggingface.co/datasets/Zihan1004/FNSPID)
at revision `bf9189c41527198897d1af3e17b1a0095279fc45` and are credited to
Zihan Dong, Xinyu Fan, and Zhiyuan Peng (2024). The dataset is distributed under
CC BY-NC 4.0, so this educational reuse is noncommercial and requires attribution.
The adjusted AAPL closing prices derive from the FNSPID authors' pinned
[price CSV](https://github.com/Zdong104/FNSPID_Financial_News_Dataset/blob/4054842ec476953b30ee874d4b7e8eea786a21fa/data_processor/stock_price_data_raw/aapl.csv).

The final extract has 8,185 headlines and 1,006 price sessions. It has no news
in 2021, and 8,162 headlines have a midnight UTC timestamp that is treated as
date-only. Six records whose title explicitly refers to a later date than the
source date were excluded upstream. Other source-date errors may remain.
