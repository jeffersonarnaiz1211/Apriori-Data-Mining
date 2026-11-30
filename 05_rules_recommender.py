"""MJ: Association rules and recommendation system.
Input : outputs/frequent_itemsets.csv (from Julianne), recommender.py
Output: outputs/association_rules.csv
"""
import sys

import pandas as pd
from mlxtend.frequent_patterns import association_rules

from config import FINAL_MIN_SUPPORT, MIN_CONFIDENCE, MIN_LIFT, OUT_DIR
from helpers import show
from recommender import load_rules, recommend

# %% 1. Rebuild the frozensets from frequent_itemsets.csv
itemsets_file = OUT_DIR / "frequent_itemsets.csv"
if not itemsets_file.exists():
    sys.exit("outputs/frequent_itemsets.csv not found. Run 04_apriori.py first.")

fi = pd.read_csv(itemsets_file)
fi["itemsets"] = fi["itemsets"].apply(lambda s: frozenset(s.split(" + ")))

# %% 2. Generate association rules
# support_only=True avoids errors when single items are missing due to min_support pruning.
# It does not calculate lift and confidence, so they are calculated manually:
#   confidence(A->C) = support(A U C) / support(A)
#   lift(A->C)       = support(A U C) / (support(A) * support(C))
rules = association_rules(fi, metric="support", min_threshold=FINAL_MIN_SUPPORT, support_only=True)

support_dict = dict(zip(fi["itemsets"], fi["support"]))
rules["support_A"] = rules["antecedents"].apply(lambda x: support_dict.get(x, 0.0))
rules["support_C"] = rules["consequents"].apply(lambda x: support_dict.get(x, 0.0))

rules = rules[(rules["support_A"] > 0) & (rules["support_C"] > 0)].copy()
rules["confidence"] = rules["support"] / rules["support_A"]
rules["lift"] = rules["support"] / (rules["support_A"] * rules["support_C"])
print("Rules before filtering:", len(rules))

# %% 3. Filter strong rules
strong_rules = rules[(rules["confidence"] >= MIN_CONFIDENCE) & (rules["lift"] > MIN_LIFT)].copy()
strong_rules = strong_rules.sort_values(by="lift", ascending=False).reset_index(drop=True)

strong_rules_display = strong_rules.copy()
strong_rules_display["antecedents"] = strong_rules_display["antecedents"].apply(lambda x: " + ".join(sorted(x)))
strong_rules_display["consequents"] = strong_rules_display["consequents"].apply(lambda x: " + ".join(sorted(x)))

strong_rules_display.to_csv(OUT_DIR / "association_rules.csv", index=False)
print(f"Generated {len(strong_rules_display)} strong association rules "
      f"(confidence >= {MIN_CONFIDENCE}, lift > {MIN_LIFT}) and saved to outputs/association_rules.csv")
show(strong_rules_display[["antecedents", "consequents", "support", "confidence", "lift"]].head(10),
     "Top 10 strong rules")

# %% 4. Test the recommender (reload the CSV the same way Jeff's GUI will)
if strong_rules_display.empty:
    sys.exit("No strong rules were found. Try a lower min support in config.py "
             "(then re-run 04_apriori.py and this step).")

rules_for_eval = load_rules(OUT_DIR / "association_rules.csv")
test_products = list(dict.fromkeys(p for ant in rules_for_eval["antecedents"] for p in sorted(ant)))[:4]
test_products.append("Non-existent Product Example")

print("\n=== Testing Product Recommendations ===")
for prod in test_products:
    print(f"\nRecommendations for: {prod}")
    res = recommend(prod, rules_for_eval, top_n=5)
    show(res)
    print("-" * 50)
