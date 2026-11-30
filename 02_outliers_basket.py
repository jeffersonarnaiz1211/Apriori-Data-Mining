"""PEARL: Outlier detection and data transformation.
Input : outputs/cleaned_data.csv (from Pao)
Output: outputs/basket_onehot.csv, outputs/basket_onehot.pkl, outputs/outlier_documentation.xlsx,
        charts/outliers_before.png, charts/outliers_before_after.png
"""
import sys

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from config import MIN_ITEMS, OUT_DIR, TEXT_COLUMNS
from helpers import save_chart, show

# %% Load Pao's cleaned data
cleaned_file = OUT_DIR / "cleaned_data.csv"
if not cleaned_file.exists():
    sys.exit("outputs/cleaned_data.csv not found. Run 01_preprocessing.py first.")

cleaned = pd.read_csv(cleaned_file, dtype=TEXT_COLUMNS)
data = cleaned.copy()
data["Quantity"] = pd.to_numeric(data["Quantity"], errors="coerce")
data["UnitPrice"] = pd.to_numeric(data["UnitPrice"], errors="coerce")
data["InvoiceNo"] = data["InvoiceNo"].astype("string").str.strip()
data["Description"] = data["Description"].astype("string").str.strip().str.title()

rows_received = len(data)
print("Rows received from Pao:", rows_received)
print("Invoices:", data["InvoiceNo"].nunique(), "| Products:", data["Description"].nunique())

# %% 1. Detect outliers using IQR (before treatment)
def iqr_bounds(series):
    q1, q3 = series.quantile(0.25), series.quantile(0.75)
    iqr = q3 - q1
    return q1, q3, iqr, q1 - 1.5 * iqr, q3 + 1.5 * iqr


def iqr_summary(df, cols):
    rows = []
    for col in cols:
        q1, q3, iqr, low, high = iqr_bounds(df[col])
        n_out = int(((df[col] < low) | (df[col] > high)).sum())
        rows.append([col, q1, q3, iqr, low, high, n_out, round(n_out / len(df) * 100, 2)])
    return pd.DataFrame(rows, columns=["Column", "Q1", "Q3", "IQR", "Lower Fence",
                                       "Upper Fence", "Outlier Count", "Outlier %"])


outlier_before = iqr_summary(data, ["Quantity", "UnitPrice"])
show(outlier_before, "IQR outliers before treatment")

fig, axes = plt.subplots(1, 2, figsize=(12, 4))
for ax, col in zip(axes, ["Quantity", "UnitPrice"]):
    sns.boxplot(x=data[col], ax=ax)
    ax.set_xscale("log")
    ax.set_title(f"{col}: before treatment (log scale)")
save_chart(fig, "outliers_before.png")

# %% 2. Investigate unusual quantities and prices
show_cols = [c for c in ["InvoiceNo", "Description", "Quantity", "UnitPrice"] if c in data.columns]
show(data.nlargest(10, "Quantity")[show_cols], "Top 10 largest quantities")
show(data.nlargest(10, "UnitPrice")[show_cols], "Top 10 highest unit prices")

# Rows that are not real products (fees, postage, manual entries, etc.)
non_product_pattern = (r"^(?:postage|dotcom postage|manual|carriage|discount|samples?|"
                       r"bank charges|amazon fee|cruk commission|adjust.*)$")
non_product_mask = data["Description"].str.contains(non_product_pattern, case=False,
                                                    regex=True, na=False)
print("Non-product rows found:", int(non_product_mask.sum()))
show(data.loc[non_product_mask, "Description"].value_counts().to_frame("Rows"))

# Products that cause the most quantity outliers (likely bulk or wholesale buys)
_, _, _, q_low, q_high = iqr_bounds(data["Quantity"])
show(data.loc[data["Quantity"] > q_high, "Description"].value_counts().head(10).to_frame("High-quantity rows"))

# %% 3. Treatment decisions
# Decision 1: remove non-product rows
non_product_removed = int(non_product_mask.sum())
data = data.loc[~non_product_mask].copy()

# Decision 2: cap Quantity and UnitPrice at the IQR fences (winsorizing)
for col in ["Quantity", "UnitPrice"]:
    _, _, _, low, high = iqr_bounds(data[col])
    data[col + "_Capped"] = data[col].clip(lower=low, upper=high)

capped_quantity = int((data["Quantity"] != data["Quantity_Capped"]).sum())
capped_price = int((data["UnitPrice"] != data["UnitPrice_Capped"]).sum())
print("Non-product rows removed:", non_product_removed)
print("Quantity values capped:", capped_quantity)
print("UnitPrice values capped:", capped_price)
print("Rows after treatment:", len(data))

decisions = pd.DataFrame([
    ["Non-product rows (postage, fees, manual)", "Removed", "Not real products; they would create meaningless rules.", non_product_removed],
    ["Quantity outliers", "Capped at upper IQR fence", "Possible genuine bulk orders; keep the product in the basket.", capped_quantity],
    ["UnitPrice outliers", "Capped at upper IQR fence", "Expensive items can be valid; limit their influence.", capped_price],
], columns=["Issue", "Action", "Reason", "Rows Affected"])
show(decisions, "Treatment decisions")

# %% 4. After treatment
outlier_after = iqr_summary(data.rename(columns={"Quantity_Capped": "Quantity (capped)",
                                                 "UnitPrice_Capped": "UnitPrice (capped)"}),
                            ["Quantity (capped)", "UnitPrice (capped)"])
show(outlier_after, "IQR outliers after treatment")

fig, axes = plt.subplots(2, 2, figsize=(12, 7))
for i, col in enumerate(["Quantity", "UnitPrice"]):
    sns.boxplot(x=data[col], ax=axes[0, i])
    axes[0, i].set_title(f"{col}: before (log scale)")
    axes[0, i].set_xscale("log")
    sns.boxplot(x=data[col + "_Capped"], ax=axes[1, i])
    axes[1, i].set_title(f"{col}: after capping")
save_chart(fig, "outliers_before_after.png")

# %% 5. Categorical encoding
encoding_tables = {}
for col in ["Description", "Country"]:
    if col in data.columns:
        cat = data[col].astype("category")
        data[col + "_Encoded"] = cat.cat.codes
        encoding_tables[col] = pd.DataFrame({col: cat.cat.categories,
                                             "Code": range(len(cat.cat.categories))})
        print(f"{col}: {len(cat.cat.categories)} unique values encoded")

show(data[[c for c in data.columns if c.endswith("_Encoded")]].head())

# %% 6. Basket format (one row per invoice, one column per product)
basket = (data.groupby(["InvoiceNo", "Description"])["Quantity_Capped"]
              .sum()
              .unstack()
              .fillna(0))
basket.columns.name = None
print("Basket shape (invoices x products):", basket.shape)
show(basket.iloc[:5, :8])

# %% 7. One-hot encoding (1 and 0)
basket_onehot = (basket > 0).astype(int)   # 1 = product in basket, 0 = not
items_per_basket = basket_onehot.sum(axis=1)
basket_onehot = basket_onehot.loc[items_per_basket >= MIN_ITEMS]

print("One-hot shape:", basket_onehot.shape)
print("Single-item baskets:", int((items_per_basket == 1).sum()))
print("Average items per basket:", round(items_per_basket.mean(), 2))
print("Products bought in only 1 basket:", int((basket_onehot.sum() == 1).sum()))

assert set(np.unique(basket_onehot.values)) <= {0, 1}, "Basket must contain only 1 and 0"
assert basket_onehot.index.is_unique
assert basket_onehot.sum(axis=1).min() >= 1
print("Validation passed: one row per invoice, one column per product, values are only 1 and 0.")
show(basket_onehot.iloc[:5, :8])

# %% 8. Save deliverables
basket_summary = pd.DataFrame([
    ["Rows received from Pao", rows_received],
    ["Non-product rows removed", non_product_removed],
    ["Rows used to build the basket", len(data)],
    ["Invoices (basket rows)", basket_onehot.shape[0]],
    ["Products (basket columns)", basket_onehot.shape[1]],
    ["Average items per basket", round(float(items_per_basket.mean()), 2)],
    ["Single-item baskets", int((items_per_basket == 1).sum())],
], columns=["Metric", "Value"])

basket_onehot.to_pickle(OUT_DIR / "basket_onehot.pkl")
basket_onehot.to_csv(OUT_DIR / "basket_onehot.csv")

with pd.ExcelWriter(OUT_DIR / "outlier_documentation.xlsx", engine="openpyxl") as writer:
    outlier_before.to_excel(writer, sheet_name="Outlier_Before", index=False)
    outlier_after.to_excel(writer, sheet_name="Outlier_After", index=False)
    decisions.to_excel(writer, sheet_name="Decisions", index=False)
    basket_summary.to_excel(writer, sheet_name="Basket_Summary", index=False)
    for name, table in encoding_tables.items():
        table.to_excel(writer, sheet_name=f"Encoding_{name}"[:31], index=False)

show(basket_summary, "Basket summary")
print("\nSaved outputs/basket_onehot.csv, basket_onehot.pkl and outlier_documentation.xlsx")
