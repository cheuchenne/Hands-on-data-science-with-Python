# Hands-on data science with Python

From business files to a first logistic regression.

| Name | Lesson | Reading page |
| --- | --- | --- |
| Introduction | `index.qmd` | `_book/index.html` |
| Section 2.b Data loading and merging — loading each source | `lessons/02b-data-loading.qmd` | `_book/lessons/02b-data-loading.html` |
| Section 2.b Data loading and merging — joining the extracts | `lessons/02c-exploratory-analysis.qmd` | `_book/lessons/02c-exploratory-analysis.html` |
| Section 2.c Exploratory analysis and data visualisation | `lessons/02d-eda-visualisation.qmd` | `_book/lessons/02d-eda-visualisation.html` |
| Section 3.b Classical machine learning models for tabular | `lessons/02e-churn-text-ml.qmd` | `_book/lessons/02e-churn-text-ml.html` |
| Chapter 10 Trees, bagging, random forests, and boosting | `lessons/10-trees-churn.qmd` | `_book/lessons/10-trees-churn.html` |

Open `_book/index.html`. The other reading pages use the same sidebar, the same type, and the same theme.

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

Section 2.b uses the synthetic HarborLink files in `data/raw/` and `data/raw/analysis/`. Section 2.c reads `data/processed/harborlink_invoices.csv`. Section 3.b reads `data/raw/telco/telco_customers.csv` and `data/raw/telco/customer_communications.csv`. Chapter 10 reads the same customer table and writes score files under `output/test_predictions/`.

`python/build_analysis_frame.py` rebuilds the invoice table. `python/generate_analysis_data.py` rebuilds the larger HarborLink extracts. The lesson cells do not need those two commands on the first pass, because the extracts are already in the folder.

Chapter 10 fits a classification tree, bagging, a random forest, and Bernoulli boosting. The programs are `python/trees/`, `python/compare_methods/`, and `python/neural_network/`. `python/01_prepare_data.py` builds the shared train/test split. The network score used in the comparison is `output/test_predictions/03_neural_network.pkl`. Rebuild it with `python python/neural_network/00_run_all.py` from the project root.

## Files kept for GitHub

`.gitignore` is in the project folder. It is a hidden file: its name starts with a dot. It leaves out the virtual environment, caches, and secrets, and it keeps the HTML pages in `_book/`.

The folder is a git repository. From this folder, after you create an empty repository on GitHub:

```bash
git remote add origin https://github.com/YOUR_ACCOUNT/YOUR_REPOSITORY.git
git push -u origin master
```
