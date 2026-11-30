# Evaluation Report (DRAFT - Anne: review, correct and add your own analysis)

## 1. Parameters used (same as Julianne and MJ, from config.py)
- Minimum support: 0.03
- Maximum itemset size: 3
- Strong rules: confidence >= 0.3 and lift > 1.0
- Dataset: 158 invoices (baskets) x 2,017 products

## 2. Quality of the association rules
- Number of strong rules: 307
- Median confidence: 0.56 | median lift: 9.29
- Full statistics: outputs/evaluation_rule_stats.csv; top rules: outputs/evaluation_top_rules.csv
- Charts: charts/eval_rules_scatter.png (support vs confidence, colour = lift), charts/eval_rule_distributions.png

TODO (Anne): interpret the top rules in business terms (which products are naturally bought together and why).

## 3. Recommendation performance (Hit Rate@K)
Method: invoices were split 80% train / 20% test, repeated 5 times with different random seeds.
Rules were built on the training invoices only. In every test basket with two or more products, each product was hidden once;
the remaining products were given to `recommend()` and a hit was counted when the hidden product appeared in the top K.
Hit Rate@K = hits / number of test cases.

| Method | Hit Rate@5 |
|---|---|
| Rules, basket-level (recommend() for every product in the basket, merged) | 0.028 |
| Rules, single-item (one random product, like the dashboard) | 0.004 |
| Popularity baseline (best sellers not already in the basket) | 0.019 |

- The basket-level Hit Rate@5 is about the same as the popularity baseline, so the rules do not clearly beat simply recommending best sellers (a sign of popular-item bias and sparse data).
- Coverage (test cases where the rules produced at least one recommendation): 92% basket-level, 15% single-item.
- Charts and tables: charts/eval_hit_rate_by_k.png, outputs/evaluation_summary.csv, outputs/evaluation_per_split.csv

## 4. Discussion and limitations
- **Small, sparse dataset:** only 158 baskets and 2,017 products; 904 products appear in a single basket and the
  basket table is 98.5% zeros. Most product pairs are never seen together, so each rule rests on only a handful of baskets.
- **Small test sets and random splits:** each test set holds only about 32 invoices, so the results change from split to split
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
