"""Quick check of all outputs before building the GUI.  Run:  python test_recommender.py"""
import pandas as pd

from config import FINAL_MIN_SUPPORT, OUT_DIR
from recommender import load_rules, recommend

REQUIRED = ["cleaned_data.csv", "basket_onehot.csv", "frequent_itemsets.csv", "association_rules.csv"]
missing = [f for f in REQUIRED if not (OUT_DIR / f).exists()]
if missing:
    raise SystemExit(f"Missing files in outputs/: {missing}. Run run_all.py first.")
print("1. All required files found in outputs/.")

basket = pd.read_csv(OUT_DIR / "basket_onehot.csv", index_col=0)
values = set(pd.unique(basket.values.ravel()))
assert values <= {0, 1, True, False}, f"Basket has values other than 0/1: {values}"
print(f"2. Basket OK: {basket.shape[0]} invoices x {basket.shape[1]} products, only 1 and 0.")

itemsets = pd.read_csv(OUT_DIR / "frequent_itemsets.csv")
assert itemsets["support"].min() >= FINAL_MIN_SUPPORT - 1e-9, "Itemsets are below the agreed min support"
print(f"3. Frequent itemsets OK: {len(itemsets)} rows, all with support >= {FINAL_MIN_SUPPORT}.")

rules = load_rules(OUT_DIR / "association_rules.csv")
assert (rules["lift"] > 1).all(), "Found a rule with lift <= 1"
print(f"4. Strong rules loaded: {len(rules)} (all with lift > 1).")
if rules.empty:
    raise SystemExit("No rules found. Check min support / confidence / lift in config.py.")

all_products = set(basket.columns)
unknown = {p for ant in rules["antecedents"] for p in ant} - all_products
assert not unknown, f"Rule products not found in the basket (check ' + ' inside names): {list(unknown)[:3]}"
print("5. Every product in the rules exists in the basket.")

products = sorted({p for ant in rules["antecedents"] for p in ant})[:3] + ["Non-Existent Product Example"]
print("\n6. Testing recommend():")
for product in products:
    result = recommend(product, rules, top_n=5)
    print(f"\n--- {product} ---")
    print(result.to_string(index=False) if isinstance(result, pd.DataFrame) else result)

print("\nAll tests finished without errors.")
