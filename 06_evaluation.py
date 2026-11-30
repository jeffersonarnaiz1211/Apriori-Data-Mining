"""ANNE: Model evaluation and documentation.
Input : outputs/association_rules.csv (MJ), outputs/basket_onehot.csv (Pearl)
Output: outputs/evaluation_*.csv, charts/eval_*.png, docs/evaluation_report.md (a DRAFT to edit)

How Hit Rate@K is measured (leave-one-out on held-out baskets)
  1. Split the invoices into train (80%) and test (20%); the rules are built on TRAIN only.
  2. For every test basket with 2+ products, hide one product at a time (each hidden product is one test case).
  3. Give the remaining products to recommend() and check whether the hidden product is in the top K.
  Hit Rate@K = hits / number of test cases.
  recommend() takes ONE product, so two ways of using it are reported:
    - basket-level : recommend() is called for every visible product and the results are merged
                     (best lift, then confidence, per candidate; products already in the basket are skipped)
    - single-item  : recommend() is called for ONE random visible product (what the dashboard does)
  A "most popular products" baseline is reported too, so the rules can be compared with a no-learning guess.
  The split is repeated N_SPLITS times with different random seeds because the dataset is small.
"""
import sys

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from mlxtend.frequent_patterns import apriori, association_rules

from config import (DOCS_DIR, FINAL_MIN_SUPPORT, MAX_LEN, MIN_CONFIDENCE, MIN_LIFT, OUT_DIR)
from helpers import BLUE, INK, TEAL, save_chart, show
from recommender import recommend

TEST_SIZE = 0.2          # share of invoices held out for testing
N_SPLITS = 5             # number of random train/test splits
BASE_SEED = 42
KS = [1, 3, 5, 10]       # Hit Rate@K values to report (5 is the project target)
TOP_CANDIDATES = 50      # how many recommendations to request per product before merging

# %% Load the files from MJ and Pearl
rules_file = OUT_DIR / "association_rules.csv"
basket_file = OUT_DIR / "basket_onehot.csv"
for f in (rules_file, basket_file):
    if not f.exists():
        sys.exit(f"{f.name} not found in outputs/. Run the earlier steps first (python run_all.py).")

rules_all = pd.read_csv(rules_file)
if rules_all.empty:
    sys.exit("association_rules.csv has no rules, so there is nothing to evaluate. "
             "Lower FINAL_MIN_SUPPORT in config.py and re-run steps 04 and 05.")
basket = pd.read_csv(basket_file, index_col=0).astype(bool)
print(f"Rules: {len(rules_all)} | Basket: {basket.shape[0]} invoices x {basket.shape[1]} products")

# %% 1. Rule quality: summary statistics, top rules, charts
rule_stats = rules_all[["support", "confidence", "lift"]].describe().round(4)
show(rule_stats, "Summary statistics of the strong rules")
rule_stats.to_csv(OUT_DIR / "evaluation_rule_stats.csv")

top_rules = rules_all.sort_values("lift", ascending=False).head(10)[
    ["antecedents", "consequents", "support", "confidence", "lift"]]
show(top_rules, "Top 10 rules by lift")
top_rules.to_csv(OUT_DIR / "evaluation_top_rules.csv", index=False)

buckets = pd.cut(rules_all["lift"], [1, 2, 3, 5, np.inf], right=False, labels=["1-2", "2-3", "3-5", "5+"])
lift_buckets = buckets.value_counts().reindex(["1-2", "2-3", "3-5", "5+"]).fillna(0).astype(int)
lift_buckets = lift_buckets.rename_axis("lift range").reset_index(name="rules")
show(lift_buckets, "Rules by lift range")
lift_buckets.to_csv(OUT_DIR / "evaluation_lift_buckets.csv", index=False)

plot = rules_all.sample(min(len(rules_all), 5000), random_state=1)
fig, ax = plt.subplots(figsize=(8, 5))
points = ax.scatter(plot["support"], plot["confidence"], c=plot["lift"], cmap="viridis", alpha=0.8, s=24)
fig.colorbar(points, label="lift")
ax.set_xlabel("Support")
ax.set_ylabel("Confidence")
ax.set_title("Association rules: support vs confidence (colour = lift)")
save_chart(fig, "eval_rules_scatter.png")

fig, axes = plt.subplots(1, 2, figsize=(11, 4))
axes[0].hist(rules_all["confidence"], bins=20, color=BLUE)
axes[0].set_title("Confidence of the rules")
axes[0].set_xlabel("Confidence")
axes[0].set_ylabel("Number of rules")
axes[1].hist(rules_all["lift"], bins=20, color=TEAL)
axes[1].set_title("Lift of the rules")
axes[1].set_xlabel("Lift")
axes[1].set_ylabel("Number of rules")
save_chart(fig, "eval_rule_distributions.png")


# %% 2. Train/test evaluation (same parameters as Julianne and MJ, taken from config.py)
def mine_rules(train_basket):
    """Apriori + strong rules with the SAME formulas and thresholds as Julianne's and MJ's steps."""
    empty = pd.DataFrame(columns=["antecedents", "consequents", "support", "confidence", "lift"])
    fi = apriori(train_basket, min_support=FINAL_MIN_SUPPORT, use_colnames=True, max_len=MAX_LEN)
    if fi.empty:
        return empty
    rules = association_rules(fi, metric="support", min_threshold=FINAL_MIN_SUPPORT, support_only=True)
    if rules.empty:
        return empty
    supports = dict(zip(fi["itemsets"], fi["support"]))
    rules["support_A"] = rules["antecedents"].map(lambda x: supports.get(x, 0.0))
    rules["support_C"] = rules["consequents"].map(lambda x: supports.get(x, 0.0))
    rules = rules[(rules["support_A"] > 0) & (rules["support_C"] > 0)].copy()
    rules["confidence"] = rules["support"] / rules["support_A"]
    rules["lift"] = rules["support"] / (rules["support_A"] * rules["support_C"])
    strong = rules[(rules["confidence"] >= MIN_CONFIDENCE) & (rules["lift"] > MIN_LIFT)]
    return strong.sort_values("lift", ascending=False).reset_index(drop=True)


def run_split(seed):
    rng = np.random.default_rng(seed)
    order = rng.permutation(len(basket))
    n_test = max(1, int(round(len(basket) * TEST_SIZE)))
    test, train = basket.iloc[order[:n_test]], basket.iloc[order[n_test:]]
    assert set(test.index).isdisjoint(train.index), "Train and test must not share invoices"

    rules = mine_rules(train)                              # rules are built on TRAIN only
    popularity_order = list(train.sum().sort_values(ascending=False).index)
    rule_items = {p for ant in rules["antecedents"] for p in ant}
    cache = {}

    def lookup(item):
        """recommend() results for one product (cached; products without rules give nothing)."""
        if item not in rule_items:
            return []
        if item not in cache:
            result = recommend(item, rules, top_n=TOP_CANDIDATES)
            cache[item] = ([(r.Product, r.Lift, r.Confidence) for r in result.itertuples()]
                           if isinstance(result, pd.DataFrame) else [])
        return cache[item]

    hits = {name: {k: 0 for k in KS} for name in ("basket", "single", "popularity")}
    covered = {"basket": 0, "single": 0}
    cases = 0
    for i in range(len(test)):
        items = list(test.columns[test.iloc[i].values])
        if len(items) < 2:
            continue                                       # nothing left to give to the recommender
        for hidden in items:
            visible = [x for x in items if x != hidden]
            visible_set = set(visible)
            cases += 1

            scores = {}                                    # basket-level: merge recommend() for every visible product
            for v in visible:
                for product, lift, conf in lookup(v):
                    if product not in visible_set and (product not in scores or (lift, conf) > scores[product]):
                        scores[product] = (lift, conf)
            ranked = sorted(scores, key=scores.get, reverse=True)
            covered["basket"] += bool(ranked)

            seed_item = visible[int(rng.integers(len(visible)))]    # single-item: what the dashboard does
            single = [p for p, _, _ in lookup(seed_item)]
            covered["single"] += bool(single)

            popular = []                                   # popularity baseline: most bought products not yet in the basket
            for p in popularity_order:
                if p not in visible_set:
                    popular.append(p)
                    if len(popular) == max(KS):
                        break

            for k in KS:
                hits["basket"][k] += hidden in ranked[:k]
                hits["single"][k] += hidden in single[:k]
                hits["popularity"][k] += hidden in popular[:k]

    row = {"split": seed, "train_invoices": len(train), "test_invoices": len(test),
           "rules_on_train": len(rules), "test_cases": cases}
    for name in hits:
        for k in KS:
            row[f"HR@{k} {name}"] = hits[name][k] / cases if cases else np.nan
    for name in covered:
        row[f"coverage {name}"] = covered[name] / cases if cases else np.nan
    return row


print(f"\nEvaluating {N_SPLITS} random splits ({int((1 - TEST_SIZE) * 100)}% train / {int(TEST_SIZE * 100)}% test)...")
per_split = pd.DataFrame([run_split(BASE_SEED + i) for i in range(N_SPLITS)])
show(per_split.round(3), "Results per split")
per_split.to_csv(OUT_DIR / "evaluation_per_split.csv", index=False)

labels = {"basket": "rules, basket-level", "single": "rules, single-item (dashboard style)",
          "popularity": "popularity baseline"}
rows = []
for name, label in labels.items():
    for k in KS:
        col = f"HR@{k} {name}"
        rows.append([f"Hit Rate@{k} - {label}", per_split[col].mean(), per_split[col].std(ddof=0)])
for name in ("basket", "single"):
    col = f"coverage {name}"
    rows.append([f"Coverage - {labels[name]}", per_split[col].mean(), per_split[col].std(ddof=0)])
rows.append(["Strong rules built on train (average)", per_split["rules_on_train"].mean(),
             per_split["rules_on_train"].std(ddof=0)])
rows.append(["Test cases per split (average)", per_split["test_cases"].mean(),
             per_split["test_cases"].std(ddof=0)])
summary = pd.DataFrame(rows, columns=["Metric", "Mean", "Std"]).round(4)
show(summary, "Evaluation summary (mean and std over the splits)")
summary.to_csv(OUT_DIR / "evaluation_summary.csv", index=False)

hr_by_k = pd.DataFrame({"K": KS})
for name, label in labels.items():
    hr_by_k[label + " (mean)"] = [per_split[f"HR@{k} {name}"].mean() for k in KS]
    hr_by_k[label + " (std)"] = [per_split[f"HR@{k} {name}"].std(ddof=0) for k in KS]
hr_by_k.round(4).to_csv(OUT_DIR / "evaluation_hit_rate_by_k.csv", index=False)

fig, ax = plt.subplots(figsize=(9, 5))
width = 0.26
for j, (name, label) in enumerate(labels.items()):
    means = [per_split[f"HR@{k} {name}"].mean() for k in KS]
    stds = [per_split[f"HR@{k} {name}"].std(ddof=0) for k in KS]
    ax.bar(np.arange(len(KS)) + (j - 1) * width, means, width, yerr=stds, capsize=3,
           label=label, color=[BLUE, TEAL, "#9ca3af"][j])
ax.set_xticks(np.arange(len(KS)))
ax.set_xticklabels([f"@{k}" for k in KS])
ax.set_xlabel("K (number of recommendations)")
ax.set_ylabel("Hit Rate")
ax.set_title("Hit Rate@K: rules vs popularity baseline (mean over splits, bars = std)")
ax.legend()
save_chart(fig, "eval_hit_rate_by_k.png")

# %% 3. Draft of the results and discussion (Anne must review and edit it)
def mean_of(metric):
    return float(summary.loc[summary["Metric"] == metric, "Mean"].iloc[0])


hr5_rules = mean_of("Hit Rate@5 - rules, basket-level")
hr5_single = mean_of("Hit Rate@5 - rules, single-item (dashboard style)")
hr5_pop = mean_of("Hit Rate@5 - popularity baseline")
cov_basket = mean_of("Coverage - rules, basket-level")
cov_single = mean_of("Coverage - rules, single-item (dashboard style)")

if hr5_rules > hr5_pop + 0.02:
    comparison = "higher than the popularity baseline, so the rules add value beyond recommending best sellers"
elif hr5_rules >= hr5_pop - 0.02:
    comparison = ("about the same as the popularity baseline, so the rules do not clearly beat simply "
                  "recommending best sellers (a sign of popular-item bias and sparse data)")
else:
    comparison = "lower than the popularity baseline, so recommending best sellers worked better than the rules"

density = float(basket.values.mean())
single_product = int((basket.sum() == 1).sum())
n_inv, n_prod = basket.shape
lift_median = float(rules_all["lift"].median())
conf_median = float(rules_all["confidence"].median())

report = f"""# Evaluation Report (DRAFT - Anne: review, correct and add your own analysis)

## 1. Parameters used (same as Julianne and MJ, from config.py)
- Minimum support: {FINAL_MIN_SUPPORT}
- Maximum itemset size: {MAX_LEN}
- Strong rules: confidence >= {MIN_CONFIDENCE} and lift > {MIN_LIFT}
- Dataset: {n_inv:,} invoices (baskets) x {n_prod:,} products

## 2. Quality of the association rules
- Number of strong rules: {len(rules_all):,}
- Median confidence: {conf_median:.2f} | median lift: {lift_median:.2f}
- Full statistics: outputs/evaluation_rule_stats.csv; top rules: outputs/evaluation_top_rules.csv
- Charts: charts/eval_rules_scatter.png (support vs confidence, colour = lift), charts/eval_rule_distributions.png

TODO (Anne): interpret the top rules in business terms (which products are naturally bought together and why).

## 3. Recommendation performance (Hit Rate@K)
Method: invoices were split {int((1 - TEST_SIZE) * 100)}% train / {int(TEST_SIZE * 100)}% test, repeated {N_SPLITS} times with different random seeds.
Rules were built on the training invoices only. In every test basket with two or more products, each product was hidden once;
the remaining products were given to `recommend()` and a hit was counted when the hidden product appeared in the top K.
Hit Rate@K = hits / number of test cases.

| Method | Hit Rate@5 |
|---|---|
| Rules, basket-level (recommend() for every product in the basket, merged) | {hr5_rules:.3f} |
| Rules, single-item (one random product, like the dashboard) | {hr5_single:.3f} |
| Popularity baseline (best sellers not already in the basket) | {hr5_pop:.3f} |

- The basket-level Hit Rate@5 is {comparison}.
- Coverage (test cases where the rules produced at least one recommendation): {cov_basket:.0%} basket-level, {cov_single:.0%} single-item.
- Charts and tables: charts/eval_hit_rate_by_k.png, outputs/evaluation_summary.csv, outputs/evaluation_per_split.csv

## 4. Discussion and limitations
- **Small, sparse dataset:** only {n_inv:,} baskets and {n_prod:,} products; {single_product:,} products appear in a single basket and the
  basket table is {1 - density:.1%} zeros. Most product pairs are never seen together, so each rule rests on only a handful of baskets.
- **Small test sets and random splits:** each test set holds only about {int(per_split['test_invoices'].mean())} invoices, so the results change from split to split
  (see the Std column in outputs/evaluation_summary.csv). Treat them as indicative, not exact.
- **Popular-item bias:** support-based mining favours products that are bought often. Compare the rules with the popularity baseline above.
- **Lift favours rare products:** ranking by lift can put products bought in only a few baskets at the top, because a few co-purchases give a very high lift.
- **Coverage:** products without any rule cannot be recommended at all.
- **One dataset, one period:** results may not transfer to other shops or seasons.
- **Offline evaluation:** Hit Rate measures whether past purchases are predicted, not whether customers would actually buy a recommended product.

## 5. Possible improvements (TODO: Anne to choose and edit)
- A larger dataset (more invoices) would give more rules and more stable results.
- Try a lower minimum support or a lower confidence threshold and compare the Hit Rate.
- Combine the rules with a popularity fallback for products that have no rules.
"""
DOCS_DIR.mkdir(exist_ok=True)
(DOCS_DIR / "evaluation_report.md").write_text(report, encoding="utf-8")
print("\nSaved outputs/evaluation_*.csv, charts/eval_*.png and docs/evaluation_report.md (draft)")
