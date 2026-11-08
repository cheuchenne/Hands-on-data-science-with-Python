# Hands-on data science with Python

Five chapters, from business files to a first logistic regression.

| Chapter | Name | Lesson |
| --- | --- | --- |
| 1 | Introduction | `index.qmd` |
| 2 | Section 2.b Data loading and merging | `lessons/02b-data-loading.qmd` |
| 3 | Section 2.b Data loading and merging | `lessons/02c-exploratory-analysis.qmd` |
| 4 | Section 2.c Exploratory analysis and data visualisation | `lessons/02d-eda-visualisation.qmd` |
| 5 | Section 3.b Classical machine learning models for tabular | `lessons/02e-churn-text-ml.qmd` |

The rendered pages belong in `_book/`. Open `_book/index.html`.

## Install

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
python -m ipykernel install --user \
  --name hands-on-data-science \
  --display-name "Python (hands-on data science)"
```

On Windows, activate with `.venv\Scripts\activate`.

## What is included

Chapters 2 and 3 use the synthetic HarborLink files in `data/raw/` and `data/raw/analysis/`. Chapter 4 reads `data/processed/harborlink_invoices.csv`. Chapter 5 reads `data/raw/telco/telco_customers.csv` and `data/raw/telco/customer_communications.csv`.

`python/build_analysis_frame.py` rebuilds the invoice table. `python/generate_analysis_data.py` rebuilds the larger HarborLink extracts. The lesson cells do not need those two commands on the first pass, because the extracts are already in the folder.
