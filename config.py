"""Shared paths and team-agreed parameters. Every script imports from here."""
from pathlib import Path

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"        # put the raw CSV here
OUT_DIR = ROOT / "outputs"      # cleaned data, basket, itemsets, rules, Excel documentation
CHART_DIR = ROOT / "charts"    # PNG charts (Jeff's GUI reads these)
DOCS_DIR = ROOT / "docs"        # documentation files
RAW_FILE = DATA_DIR / "online-retail-raw.csv"

for _folder in (DATA_DIR, OUT_DIR, CHART_DIR, DOCS_DIR):
    _folder.mkdir(exist_ok=True)

# Parameters the whole team must share
MIN_ITEMS = 1                         # Pearl: 2 would drop single-item baskets (agree with Julianne)
MAX_LEN = 3                           # Julianne: largest itemset size
SUPPORT_THRESHOLDS = [0.01, 0.02, 0.03, 0.05]
FINAL_MIN_SUPPORT = 0.03              # Julianne's final choice, also used by MJ
MIN_CONFIDENCE = 0.3                  # MJ: strong-rule filter
MIN_LIFT = 1.0                        # MJ: strong-rule filter

# Text columns must be read as text (a code like 22773 would otherwise become a number)
TEXT_COLUMNS = {"InvoiceNo": str, "StockCode": str, "Description": str, "Country": str}
