"""PAO: Data preprocessing and documentation.
Input : data/online-retail-raw.csv
Output: outputs/cleaned_data.csv, outputs/preprocessing_documentation.xlsx
"""
import sys

import pandas as pd

from config import OUT_DIR, RAW_FILE
from helpers import show

# %% Inspect the original dataset
if not RAW_FILE.exists():
    sys.exit(f"Raw dataset not found: {RAW_FILE}\nPut online-retail-raw.csv inside the 'data' folder.")

df = pd.read_csv(RAW_FILE, dtype={"InvoiceNo": str, "StockCode": str})
print(df.head())
print("Original shape:", df.shape)
df.info()
show(df.describe(include="all"), "Describe")
print("\nMissing values per column:")
show(df.isnull().sum().to_frame("Missing Values"))
print("Duplicate rows:", df.duplicated().sum())

# %% Record original statistics and make a separate working copy
required = ["InvoiceNo", "Description", "Quantity", "UnitPrice", "CustomerID"]
missing_columns = [c for c in required if c not in df.columns]
if missing_columns:
    raise ValueError(f"Missing required columns: {missing_columns}")

raw_rows = len(df)
raw_columns = len(df.columns)
raw_missing = int(df.isnull().sum().sum())
raw_duplicates = int(df.duplicated().sum())
raw_missing_by_column = df.isnull().sum()

cleaned = df.copy()
for col in ["InvoiceNo", "Description", "StockCode", "Country"]:
    if col in cleaned.columns:
        cleaned[col] = cleaned[col].astype("string").str.strip()

# Drop rows with missing InvoiceNo or Description
before = len(cleaned)
cleaned = cleaned.dropna(subset=["InvoiceNo", "Description"]).copy()
missing_required_removed = before - len(cleaned)

# Remove exact duplicate records
before = len(cleaned)
cleaned = cleaned.drop_duplicates().copy()
duplicates_removed = before - len(cleaned)

# Remove cancelled invoices beginning with C
cancel_mask = cleaned["InvoiceNo"].str.upper().str.startswith("C", na=False)
cancelled_removed = int(cancel_mask.sum())
cleaned = cleaned.loc[~cancel_mask].copy()

# Remove rows with Quantity <= 0 or UnitPrice <= 0
quantity = pd.to_numeric(cleaned["Quantity"], errors="coerce")
unit_price = pd.to_numeric(cleaned["UnitPrice"], errors="coerce")
invalid_mask = quantity.le(0) | unit_price.le(0)
invalid_removed = int(invalid_mask.sum())
cleaned = cleaned.loc[~invalid_mask].copy()

# Standardize descriptions and fill missing CustomerID.
# CustomerID is converted to text first: recent pandas versions refuse to put the
# word "Unknown" into a numeric column.
cleaned["Description"] = cleaned["Description"].astype("string").str.strip().str.title()
customer_missing_filled = int(cleaned["CustomerID"].isna().sum())
cleaned["CustomerID"] = (pd.to_numeric(cleaned["CustomerID"], errors="coerce")
                           .astype("Int64").astype("string").fillna("Unknown"))

print("Rows removed for missing InvoiceNo/Description:", missing_required_removed)
print("Duplicate rows removed:", duplicates_removed)
print("Cancelled transactions removed:", cancelled_removed)
print("Invalid transactions removed:", invalid_removed)
print("CustomerID values filled as Unknown:", customer_missing_filled)

# %% Validate the cleaned dataset
final_rows = len(cleaned)
final_missing = int(cleaned.isnull().sum().sum())
final_duplicates = int(cleaned.duplicated().sum())
final_cancelled = int(cleaned["InvoiceNo"].str.upper().str.startswith("C", na=False).sum())
q = pd.to_numeric(cleaned["Quantity"], errors="coerce")
p = pd.to_numeric(cleaned["UnitPrice"], errors="coerce")
final_invalid = int((q.le(0) | p.le(0)).sum())

print("Cleaned shape:", cleaned.shape)
print("Missing cells:", final_missing)
print("Duplicate rows:", final_duplicates)
print("Cancelled invoices:", final_cancelled)
print("Invalid rows:", final_invalid)

assert final_missing == 0
assert final_duplicates == 0
assert final_cancelled == 0
assert final_invalid == 0
print("All validation checks passed.")

# %% Before-and-after documentation
summary = pd.DataFrame([
    ["Original row count", raw_rows],
    ["Original column count", raw_columns],
    ["Original missing cells", raw_missing],
    ["Original exact duplicate rows", raw_duplicates],
    ["Rows removed: missing InvoiceNo or Description", missing_required_removed],
    ["Rows removed: duplicate records", duplicates_removed],
    ["Rows removed: cancelled invoices", cancelled_removed],
    ["Rows removed: invalid Quantity or UnitPrice", invalid_removed],
    ["Rows in cleaned dataset", final_rows],
    ["Missing CustomerID values filled as 'Unknown'", customer_missing_filled],
    ["Final missing cells", final_missing],
    ["Final duplicate rows", final_duplicates],
    ["Final cancelled invoices", final_cancelled],
    ["Final invalid rows", final_invalid],
], columns=["Metric", "Value"])

missing_detail = pd.DataFrame({
    "Column": raw_missing_by_column.index,
    "Missing Values": raw_missing_by_column.values,
})

decisions = pd.DataFrame([
    ["Missing InvoiceNo", "Drop row", "InvoiceNo is needed to identify a transaction."],
    ["Missing Description", "Drop row", "The task guide instructs dropping rows with missing product descriptions."],
    ["Missing CustomerID", "Fill with Unknown", "Keep otherwise valid transactions when customer identity is unavailable."],
    ["Duplicates", "Drop exact duplicates", "Avoid counting the same complete record more than once."],
    ["Cancelled invoices", "Remove InvoiceNo starting with C", "Identifies cancelled transactions."],
    ["Invalid Quantity or UnitPrice", "Remove values <= 0", "Keep only positive-quantity, positive-price sales."],
    ["Product descriptions", "Strip spaces and title-case", "Standardize product names."],
], columns=["Issue", "Action", "Reason"])

show(summary, "Before / after summary")

# %% Save deliverables
cleaned.to_csv(OUT_DIR / "cleaned_data.csv", index=False)

with pd.ExcelWriter(OUT_DIR / "preprocessing_documentation.xlsx", engine="openpyxl") as writer:
    summary.to_excel(writer, sheet_name="Before_After_Summary", index=False)
    missing_detail.to_excel(writer, sheet_name="Original_Missing_Values", index=False)
    decisions.to_excel(writer, sheet_name="Cleaning_Decisions", index=False)

print("\nSaved outputs/cleaned_data.csv and outputs/preprocessing_documentation.xlsx")
