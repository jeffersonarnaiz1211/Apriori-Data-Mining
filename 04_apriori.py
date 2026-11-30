"""JULIANNE: Apriori algorithm.
Input : outputs/basket_onehot.csv (from Pearl)
Output: outputs/minsupport_comparison.csv, outputs/frequent_itemsets.csv
"""
import sys

import pandas as pd
from mlxtend.frequent_patterns import apriori

from config import FINAL_MIN_SUPPORT, MAX_LEN, OUT_DIR, SUPPORT_THRESHOLDS
from helpers import show

# %% Load the one-hot basket (InvoiceNo is the index)
basket_file = OUT_DIR / "basket_onehot.csv"
if not basket_file.exists():
    sys.exit("outputs/basket_onehot.csv not found. Run 02_outliers_basket.py first.")

basket = pd.read_csv(basket_file, index_col=0).astype(bool)
print("Basket shape (invoices x products):", basket.shape)

# %% Experiment with minimum support
results, rows = {}, []
for s in SUPPORT_THRESHOLDS:
    fi = apriori(basket, min_support=s, use_colnames=True, max_len=MAX_LEN)
    fi["length"] = fi["itemsets"].apply(len)
    results[s] = fi
    counts = fi["length"].value_counts()
    rows.append([s, int(-(-s * len(basket) // 1)), len(fi),
                 counts.get(1, 0), counts.get(2, 0), counts.get(3, 0)])

comparison = pd.DataFrame(rows, columns=["min_support", "min_invoices", "total_itemsets",
                                         "1-item", "2-item", "3-item"])
show(comparison, "Minimum support comparison")
comparison.to_csv(OUT_DIR / "minsupport_comparison.csv", index=False)

# %% Final itemsets (MJ uses the same support value from config.py)
frequent_itemsets = results[FINAL_MIN_SUPPORT].copy()
frequent_itemsets = frequent_itemsets.sort_values(
    ["support", "length"], ascending=[False, True]).reset_index(drop=True)

print("Final min_support:", FINAL_MIN_SUPPORT, "| itemsets:", len(frequent_itemsets))
show(frequent_itemsets.groupby("length")["support"].agg(["count", "max", "min"]))


def pretty(fi):
    out = fi.copy()
    out["itemsets"] = out["itemsets"].apply(lambda s: " + ".join(sorted(s)))
    out["invoices"] = (out["support"] * len(basket)).round().astype(int)
    return out


for L in [1, 2, 3]:
    show(pretty(frequent_itemsets[frequent_itemsets["length"] == L]).head(10).reset_index(drop=True),
         f"Top {L}-item itemsets")

# %% Save
to_save = pretty(frequent_itemsets)[["support", "itemsets", "length"]]
to_save.to_csv(OUT_DIR / "frequent_itemsets.csv", index=False)
print("Saved outputs/frequent_itemsets.csv with min_support =", FINAL_MIN_SUPPORT)
