"""DEAN: Exploratory data analysis and visualization.
Input : outputs/cleaned_data.csv (from Pao)
Output: outputs/data_quality.csv, dataset_summary.csv, numeric_stats.csv,
        top10_by_quantity.csv, top10_by_revenue.csv, charts/top10_products_*.png
"""
import sys

import pandas as pd
import matplotlib.pyplot as plt

from config import OUT_DIR, TEXT_COLUMNS
from helpers import BLUE, FuncFormatter, INK, TEAL, save_chart, show

# %% Load the cleaned dataset
cleaned_file = OUT_DIR / "cleaned_data.csv"
if not cleaned_file.exists():
    sys.exit("outputs/cleaned_data.csv not found. Run 01_preprocessing.py first.")

eda = pd.read_csv(cleaned_file, dtype=TEXT_COLUMNS)

# %% Task 1: data quality and dataset summary
quality = pd.DataFrame([
    ["Missing cells", int(eda.isnull().sum().sum())],
    ["Duplicate rows", int(eda.duplicated().sum())],
    ["Cancelled invoices (start with C)", int(eda["InvoiceNo"].astype(str).str.startswith("C").sum())],
    ["Quantity <= 0", int((eda["Quantity"] <= 0).sum())],
    ["UnitPrice <= 0", int((eda["UnitPrice"] <= 0).sum())],
    ["CustomerID = 'Unknown'", int((eda["CustomerID"] == "Unknown").sum())],
], columns=["Check", "Count"])

# Keep real products only: drop non-product rows (POST, DOT, M, C2 ...)
products = eda[eda["StockCode"].str.match(r"^\d{5}")].copy()
products["Revenue"] = products["Quantity"] * products["UnitPrice"]

# Dates are parsed so the first/last dates are real dates (text sorting would give wrong answers)
dates = pd.to_datetime(products["InvoiceDate"], format="%m/%d/%Y %H:%M", errors="coerce")
if dates.isna().all():
    dates = pd.to_datetime(products["InvoiceDate"], errors="coerce")

summary = pd.DataFrame([
    ["Rows in cleaned data", len(eda)],
    ["Non-product rows excluded", len(eda) - len(products)],
    ["Product rows analysed", len(products)],
    ["Invoices", products["InvoiceNo"].nunique()],
    ["Distinct products", products["Description"].nunique()],
    ["Countries", products["Country"].nunique()],
    ["First date", str(dates.min())],
    ["Last date", str(dates.max())],
    ["Total revenue (GBP)", round(products["Revenue"].sum(), 2)],
    ["Avg items per invoice", round(products.groupby("InvoiceNo").size().mean(), 2)],
], columns=["Metric", "Value"])

stats = products[["Quantity", "UnitPrice", "Revenue"]].describe().round(2)

show(quality, "Data quality checks")
show(summary, "Dataset summary")
show(stats, "Numeric statistics")

quality.to_csv(OUT_DIR / "data_quality.csv", index=False)
summary.to_csv(OUT_DIR / "dataset_summary.csv", index=False)
stats.to_csv(OUT_DIR / "numeric_stats.csv")

# %% Task 2: top-selling products
top_qty = products.groupby("Description")["Quantity"].sum().nlargest(10)
top_rev = products.groupby("Description")["Revenue"].sum().nlargest(10)

qty_table = top_qty.reset_index()
qty_table.columns = ["Product", "Units sold"]
qty_table.insert(0, "Rank", range(1, len(qty_table) + 1))
rev_table = top_rev.round(2).reset_index()
rev_table.columns = ["Product", "Revenue (£)"]
rev_table.insert(0, "Rank", range(1, len(rev_table) + 1))
show(qty_table, "Top 10 by quantity")
show(rev_table, "Top 10 by revenue")

print("Products in both lists:", sorted(set(top_qty.index) & set(top_rev.index)))
print("Top-10 revenue share: {:.1%}".format(top_rev.sum() / products["Revenue"].sum()))
top_qty.to_csv(OUT_DIR / "top10_by_quantity.csv")
top_rev.round(2).to_csv(OUT_DIR / "top10_by_revenue.csv")


def top_bar(series, title, xlabel, filename, color, label_fmt):
    s = series.sort_values()
    fig, ax = plt.subplots(figsize=(11, 6.5))
    ax.barh(s.index, s.values, color=color, height=0.65)
    ax.set_title(title, loc="left")
    ax.set_xlabel(xlabel)
    ax.set_ylabel("Product")
    ax.grid(axis="y", visible=False)
    for i, v in enumerate(s.values):
        ax.text(v + s.max() * 0.01, i, label_fmt(v), va="center", fontsize=11, color=INK)
    ax.set_xlim(0, s.max() * 1.12)
    ax.xaxis.set_major_formatter(FuncFormatter(lambda x, _: f"{x:,.0f}"))
    save_chart(fig, filename)


top_bar(top_qty, "Top 10 Products by Quantity Sold", "Units sold",
        "top10_products_quantity.png", BLUE, lambda v: f"{v:,.0f}")
top_bar(top_rev, "Top 10 Products by Revenue (Quantity × UnitPrice)", "Revenue (£)",
        "top10_products_revenue.png", TEAL, lambda v: f"£{v:,.0f}")
