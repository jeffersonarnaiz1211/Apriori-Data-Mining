# Apriori Data Mining: Cross-Selling Recommender

A Python project that uses the **Apriori algorithm** to find products that are often bought together in retail transactions, turns them into association rules, and recommends products for cross-selling. The results are shown in **Crossify**, a Streamlit dashboard.

## Contents

- [How it works](#how-it-works)
- [Getting started](#getting-started)
- [Running the pipeline](#running-the-pipeline)
- [Dashboard](#dashboard)
- [Configuration](#configuration)
- [Using the recommender](#using-the-recommender)
- [Evaluation and testing](#evaluation-and-testing)
- [Project structure and team](#project-structure-and-team)

## How it works

1. **Preprocessing:** remove missing, duplicate, cancelled and invalid transactions
2. **Outliers and basket:** remove non-product rows, cap outliers and build a one-hot basket (one row per invoice)
3. **Exploratory analysis:** data quality checks, summary tables and top-product charts
4. **Apriori:** compare minimum support values and mine frequent itemsets
5. **Association rules:** keep strong rules by confidence and lift
6. **Evaluation:** measure Hit Rate@K against a popularity baseline

## Getting started

### Requirements

- Python 3.10 or newer (on Windows, tick "Add Python to PATH" during installation)
- Visual Studio Code with the **Python** and **Jupyter** extensions (recommended)
- Git, to clone the repository
- Docker Desktop and the VS Code **Dev Containers** extension (only if you use the Dev Container)

The raw dataset (5,000 rows) is included as `data/online-retail-raw.csv`. To use your own data, replace that file.

The dataset needs these columns: `InvoiceNo`, `StockCode`, `Description`, `Quantity`, `InvoiceDate`, `UnitPrice`, `CustomerID`, `Country`.

### Clone the repository

```bash
git clone https://github.com/jeffersonarnaiz1211/Apriori-Data-Mining.git
cd Apriori-Data-Mining
```

Then choose **one** of the two setups below.

### Option A: Dev Container (recommended)

The Dev Container gives every team member the same environment, so you do not need to install Python or create a virtual environment.

| Item | Details |
|---|---|
| Config file | `.devcontainer/devcontainer.json` |
| Base image | `mcr.microsoft.com/devcontainers/python:1-3.12-bookworm` (Python 3.12) |
| Packages | Installed from `requirements.txt` when the container is created |
| VS Code extensions | Python, Pylance, Jupyter |
| Forwarded port | `8501` (Streamlit dashboard) |

1. Start **Docker Desktop** and wait until it is running.
2. Open the cloned folder in VS Code (`code .`).
3. Click **Reopen in Container** when VS Code asks, or press `Ctrl+Shift+P` and run **Dev Containers: Reopen in Container**.
4. Wait for the first build (a few minutes).
5. Use the VS Code terminal, which is already inside the container, to run the commands in the sections below.

Notes:

- Skip Option B. The container is your environment.
- When the dashboard starts, VS Code shows a notification for port `8501`. Click **Open in Browser**, or open <http://localhost:8501>. You can also use the **Ports** tab.
- Your files are shared with the container, so `outputs/`, `charts/` and `docs/` are kept after a rebuild.
- After changing `requirements.txt` or `.devcontainer/devcontainer.json`, run **Dev Containers: Rebuild Container**.
- To return to your normal setup, run **Dev Containers: Reopen Folder Locally**.

| Problem | What to do |
|---|---|
| "Cannot connect to the Docker daemon" | Start Docker Desktop, then reopen in the container |
| Dashboard does not open | Check the **Ports** tab for `8501` and open the link there |
| A package is missing | Run `python -m pip install -r requirements.txt`, or rebuild the container |

### Option B: Local virtual environment

In VS Code, open the cloned folder with **File > Open Folder**, then open the terminal with ``Ctrl+` ``.

Create a virtual environment:

```bash
python -m venv venv
```

Activate it:

```bash
# Windows
venv\Scripts\activate

# macOS / Linux
source venv/bin/activate
```

Install the dependencies:

```bash
pip install -r requirements.txt
```

In VS Code, press `Ctrl+Shift+P`, choose **Python: Select Interpreter** and pick the one inside `venv`.

## Running the pipeline

Run everything in order, including the output checks:

```bash
python run_all.py
```

Or run one step at a time:

```bash
python 01_preprocessing.py
python 02_outliers_basket.py
python 03_eda_charts.py
python 04_apriori.py
python 05_rules_recommender.py
python 06_evaluation.py
python test_recommender.py
```

Files `01` to `06` contain `# %%` markers, so VS Code shows **Run Cell** buttons for running them section by section.

> **Note:** `06_evaluation.py` (also run by `run_all.py`) overwrites `docs/evaluation_report.md`. Back up your edited report before rerunning, then copy it back so the dashboard shows your version.

## Dashboard

After the pipeline has created `outputs/` and `charts/`, start the dashboard:

```bash
python -m streamlit run app.py
```

It opens in your browser at <http://localhost:8501>. In the Dev Container, use the port `8501` notification or the **Ports** tab.

| Page | What it shows |
|---|---|
| Overview | Key numbers, dataset summary, data quality and cleaning results |
| Charts | Exploratory and outlier charts |
| Frequent Itemsets | Filterable itemsets, top-itemsets chart and minimum support comparison |
| Association Rules | Filterable and sortable rules with a scatter plot |
| Recommender | Cross-selling suggestions for a chosen product |
| Evaluation | Hit Rate@K, rule statistics and the evaluation report |

- The dashboard reads the pipeline's files and does not rerun the pipeline.
- The sidebar shows a green or red dot for each required data file. If a file is missing, a message is shown.
- After rerunning any step, press **Reload data** in the sidebar.
- To add an interpretation under a chart on the Charts page, save a text file with the same name, for example `charts/top10_products_quantity.txt`.

## Configuration

Shared settings are in `config.py`, so change them in one place only.

| Setting | Default | Meaning |
|---|---|---|
| `MIN_ITEMS` | `1` | Minimum number of products for a basket to be kept |
| `MAX_LEN` | `3` | Largest itemset size |
| `SUPPORT_THRESHOLDS` | `0.01, 0.02, 0.03, 0.05` | Minimum support values to compare |
| `FINAL_MIN_SUPPORT` | `0.03` | Minimum support used for the final itemsets and rules (must be one of the values above) |
| `MIN_CONFIDENCE` | `0.3` | Strong rules need at least this confidence |
| `MIN_LIFT` | `1.0` | Strong rules need a lift above this value |

## Using the recommender

```python
from recommender import load_rules, recommend

rules = load_rules("outputs/association_rules.csv")
result = recommend("Some Product Name", rules, top_n=5)
print(result)
```

`recommend()` returns a DataFrame with `Product`, `Support`, `Confidence` and `Lift`, or a text message if there are no recommendations. The product name must match the name in the rules exactly, including capitalization.

## Evaluation and testing

- **Evaluation:** `06_evaluation.py` builds rules on 80% of the invoices and tests them on the other 20%, repeated over 5 random splits. It hides one product from a basket at a time and checks whether it appears in the top K recommendations.
- **Output checks:** `python test_recommender.py` checks the main output files, the rules and `recommend()`.
- **Dashboard testing:** follow [`docs/gui_test_checklist.md`](docs/gui_test_checklist.md) and record problems in [`docs/bug_log.csv`](docs/bug_log.csv).

## Project structure and team

```text
.
├── .devcontainer/
│   └── devcontainer.json      # Dev Container (Python 3.12, port 8501)
├── .streamlit/config.toml     # Dashboard theme
├── charts/                    # Generated PNG charts
├── data/                      # Raw dataset
├── docs/                      # Report, test checklist and bug log
├── outputs/                   # Generated data and tables
├── 01_preprocessing.py
├── 02_outliers_basket.py
├── 03_eda_charts.py
├── 04_apriori.py
├── 05_rules_recommender.py
├── 06_evaluation.py
├── app.py                     # Streamlit dashboard
├── config.py                  # Shared paths and settings
├── helpers.py                 # Shared printing and chart helpers
├── recommender.py             # load_rules() and recommend()
├── requirements.txt
├── run_all.py                 # Runs the whole pipeline
└── test_recommender.py        # Output checks
```

| File | Member | Reads | Writes |
|---|---|---|---|
| `01_preprocessing.py` | Pao | `data/online-retail-raw.csv` | `outputs/cleaned_data.csv`, `outputs/preprocessing_documentation.xlsx` |
| `02_outliers_basket.py` | Pearl | `outputs/cleaned_data.csv` | `outputs/basket_onehot.csv` and `.pkl`, `outputs/outlier_documentation.xlsx`, `charts/outliers_*.png` |
| `03_eda_charts.py` | Dean | `outputs/cleaned_data.csv` | `outputs/data_quality.csv`, `dataset_summary.csv`, `numeric_stats.csv`, `top10_by_*.csv`, `charts/top10_*.png` |
| `04_apriori.py` | Julianne | `outputs/basket_onehot.csv` | `outputs/minsupport_comparison.csv`, `outputs/frequent_itemsets.csv` |
| `05_rules_recommender.py` | MJ | `outputs/frequent_itemsets.csv`, `recommender.py` | `outputs/association_rules.csv` |
| `06_evaluation.py` | Anne | `outputs/association_rules.csv`, `outputs/basket_onehot.csv` | `outputs/evaluation_*.csv`, `charts/eval_*.png`, `docs/evaluation_report.md` |
| `recommender.py` | MJ | | Provides `load_rules()` and `recommend()` |
| `test_recommender.py` | Anne / everyone | Main files in `outputs/` | Checks only |
| `app.py` | Jeff | `outputs/`, `charts/`, `docs/evaluation_report.md` | Dashboard (may create `.streamlit/config.toml`) |# Apriori Data Mining: Cross-Selling Recommender

A Python project that uses the **Apriori algorithm** to find products that are often bought together in retail transactions, turns them into association rules, and recommends products for cross-selling. The results are shown in **Crossify**, a Streamlit dashboard.

## Contents

- [How it works](#how-it-works)
- [Getting started](#getting-started)
- [Running the pipeline](#running-the-pipeline)
- [Dashboard](#dashboard)
- [Configuration](#configuration)
- [Using the recommender](#using-the-recommender)
- [Evaluation and testing](#evaluation-and-testing)
- [Project structure and team](#project-structure-and-team)

## How it works

1. **Preprocessing:** remove missing, duplicate, cancelled and invalid transactions
2. **Outliers and basket:** remove non-product rows, cap outliers and build a one-hot basket (one row per invoice)
3. **Exploratory analysis:** data quality checks, summary tables and top-product charts
4. **Apriori:** compare minimum support values and mine frequent itemsets
5. **Association rules:** keep strong rules by confidence and lift
6. **Evaluation:** measure Hit Rate@K against a popularity baseline

## Getting started

### Requirements

- Python 3.10 or newer (on Windows, tick "Add Python to PATH" during installation)
- Visual Studio Code with the **Python** and **Jupyter** extensions (recommended)
- Git, to clone the repository
- Docker Desktop and the VS Code **Dev Containers** extension (only if you use the Dev Container)

The raw dataset (5,000 rows) is included as `data/online-retail-raw.csv`. To use your own data, replace that file.

The dataset needs these columns: `InvoiceNo`, `StockCode`, `Description`, `Quantity`, `InvoiceDate`, `UnitPrice`, `CustomerID`, `Country`.

### Clone the repository

```bash
git clone https://github.com/jeffersonarnaiz1211/Apriori-Data-Mining.git
cd Apriori-Data-Mining
```

Then choose **one** of the two setups below.

### Option A: Dev Container (recommended)

The Dev Container gives every team member the same environment, so you do not need to install Python or create a virtual environment.

| Item | Details |
|---|---|
| Config file | `.devcontainer/devcontainer.json` |
| Base image | `mcr.microsoft.com/devcontainers/python:1-3.12-bookworm` (Python 3.12) |
| Packages | Installed from `requirements.txt` when the container is created |
| VS Code extensions | Python, Pylance, Jupyter |
| Forwarded port | `8501` (Streamlit dashboard) |

1. Start **Docker Desktop** and wait until it is running.
2. Open the cloned folder in VS Code (`code .`).
3. Click **Reopen in Container** when VS Code asks, or press `Ctrl+Shift+P` and run **Dev Containers: Reopen in Container**.
4. Wait for the first build (a few minutes).
5. Use the VS Code terminal, which is already inside the container, to run the commands in the sections below.

Notes:

- Skip Option B. The container is your environment.
- When the dashboard starts, VS Code shows a notification for port `8501`. Click **Open in Browser**, or open <http://localhost:8501>. You can also use the **Ports** tab.
- Your files are shared with the container, so `outputs/`, `charts/` and `docs/` are kept after a rebuild.
- After changing `requirements.txt` or `.devcontainer/devcontainer.json`, run **Dev Containers: Rebuild Container**.
- To return to your normal setup, run **Dev Containers: Reopen Folder Locally**.

| Problem | What to do |
|---|---|
| "Cannot connect to the Docker daemon" | Start Docker Desktop, then reopen in the container |
| Dashboard does not open | Check the **Ports** tab for `8501` and open the link there |
| A package is missing | Run `python -m pip install -r requirements.txt`, or rebuild the container |

### Option B: Local virtual environment

In VS Code, open the cloned folder with **File > Open Folder**, then open the terminal with ``Ctrl+` ``.

Create a virtual environment:

```bash
python -m venv venv
```

Activate it:

```bash
# Windows
venv\Scripts\activate

# macOS / Linux
source venv/bin/activate
```

Install the dependencies:

```bash
pip install -r requirements.txt
```

In VS Code, press `Ctrl+Shift+P`, choose **Python: Select Interpreter** and pick the one inside `venv`.

## Running the pipeline

Run everything in order, including the output checks:

```bash
python run_all.py
```

Or run one step at a time:

```bash
python 01_preprocessing.py
python 02_outliers_basket.py
python 03_eda_charts.py
python 04_apriori.py
python 05_rules_recommender.py
python 06_evaluation.py
python test_recommender.py
```

Files `01` to `06` contain `# %%` markers, so VS Code shows **Run Cell** buttons for running them section by section.

> **Note:** `06_evaluation.py` (also run by `run_all.py`) overwrites `docs/evaluation_report.md`. Back up your edited report before rerunning, then copy it back so the dashboard shows your version.

## Dashboard

After the pipeline has created `outputs/` and `charts/`, start the dashboard:

```bash
python -m streamlit run app.py
```

It opens in your browser at <http://localhost:8501>. In the Dev Container, use the port `8501` notification or the **Ports** tab.

| Page | What it shows |
|---|---|
| Overview | Key numbers, dataset summary, data quality and cleaning results |
| Charts | Exploratory and outlier charts |
| Frequent Itemsets | Filterable itemsets, top-itemsets chart and minimum support comparison |
| Association Rules | Filterable and sortable rules with a scatter plot |
| Recommender | Cross-selling suggestions for a chosen product |
| Evaluation | Hit Rate@K, rule statistics and the evaluation report |

- The dashboard reads the pipeline's files and does not rerun the pipeline.
- The sidebar shows a green or red dot for each required data file. If a file is missing, a message is shown.
- After rerunning any step, press **Reload data** in the sidebar.
- To add an interpretation under a chart on the Charts page, save a text file with the same name, for example `charts/top10_products_quantity.txt`.

## Configuration

Shared settings are in `config.py`, so change them in one place only.

| Setting | Default | Meaning |
|---|---|---|
| `MIN_ITEMS` | `1` | Minimum number of products for a basket to be kept |
| `MAX_LEN` | `3` | Largest itemset size |
| `SUPPORT_THRESHOLDS` | `0.01, 0.02, 0.03, 0.05` | Minimum support values to compare |
| `FINAL_MIN_SUPPORT` | `0.03` | Minimum support used for the final itemsets and rules (must be one of the values above) |
| `MIN_CONFIDENCE` | `0.3` | Strong rules need at least this confidence |
| `MIN_LIFT` | `1.0` | Strong rules need a lift above this value |

## Using the recommender

```python
from recommender import load_rules, recommend

rules = load_rules("outputs/association_rules.csv")
result = recommend("Some Product Name", rules, top_n=5)
print(result)
```

`recommend()` returns a DataFrame with `Product`, `Support`, `Confidence` and `Lift`, or a text message if there are no recommendations. The product name must match the name in the rules exactly, including capitalization.

## Evaluation and testing

- **Evaluation:** `06_evaluation.py` builds rules on 80% of the invoices and tests them on the other 20%, repeated over 5 random splits. It hides one product from a basket at a time and checks whether it appears in the top K recommendations.
- **Output checks:** `python test_recommender.py` checks the main output files, the rules and `recommend()`.
- **Dashboard testing:** follow [`docs/gui_test_checklist.md`](docs/gui_test_checklist.md) and record problems in [`docs/bug_log.csv`](docs/bug_log.csv).

## Project structure and team

```text
.
├── .devcontainer/
│   └── devcontainer.json      # Dev Container (Python 3.12, port 8501)
├── .streamlit/config.toml     # Dashboard theme
├── charts/                    # Generated PNG charts
├── data/                      # Raw dataset
├── docs/                      # Report, test checklist and bug log
├── outputs/                   # Generated data and tables
├── 01_preprocessing.py
├── 02_outliers_basket.py
├── 03_eda_charts.py
├── 04_apriori.py
├── 05_rules_recommender.py
├── 06_evaluation.py
├── app.py                     # Streamlit dashboard
├── config.py                  # Shared paths and settings
├── helpers.py                 # Shared printing and chart helpers
├── recommender.py             # load_rules() and recommend()
├── requirements.txt
├── run_all.py                 # Runs the whole pipeline
└── test_recommender.py        # Output checks
```

| File | Member | Reads | Writes |
|---|---|---|---|
| `01_preprocessing.py` | Paolo | `data/online-retail-raw.csv` | `outputs/cleaned_data.csv`, `outputs/preprocessing_documentation.xlsx` |
| `02_outliers_basket.py` | Pearl | `outputs/cleaned_data.csv` | `outputs/basket_onehot.csv` and `.pkl`, `outputs/outlier_documentation.xlsx`, `charts/outliers_*.png` |
| `03_eda_charts.py` | Dean | `outputs/cleaned_data.csv` | `outputs/data_quality.csv`, `dataset_summary.csv`, `numeric_stats.csv`, `top10_by_*.csv`, `charts/top10_*.png` |
| `04_apriori.py` | Julianne | `outputs/basket_onehot.csv` | `outputs/minsupport_comparison.csv`, `outputs/frequent_itemsets.csv` |
| `05_rules_recommender.py` | MJ | `outputs/frequent_itemsets.csv`, `recommender.py` | `outputs/association_rules.csv` |
| `06_evaluation.py` | Anne | `outputs/association_rules.csv`, `outputs/basket_onehot.csv` | `outputs/evaluation_*.csv`, `charts/eval_*.png`, `docs/evaluation_report.md` |
| `recommender.py` | MJ | | Provides `load_rules()` and `recommend()` |
| `test_recommender.py` | Anne / everyone | Main files in `outputs/` | Checks only |
| `app.py` | Jeff | `outputs/`, `charts/`, `docs/evaluation_report.md` | Dashboard (may create `.streamlit/config.toml`) |
