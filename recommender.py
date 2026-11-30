"""Product recommender built on the association rules (used by MJ's tests, Anne's evaluation and Jeff's GUI)."""
import pandas as pd


def load_rules(path):
    """Load association_rules.csv and turn the text columns back into real sets.

    The CSV stores rules as text such as "Mug + Pen"; recommend() needs sets.
    """
    rules = pd.read_csv(path)
    for col in ("antecedents", "consequents"):
        rules[col] = rules[col].apply(lambda s: frozenset(str(s).split(" + ")))
    return rules


def recommend(product_name, rules_df, top_n=5):
    """
    Finds rules where the given product is in the antecedents
    and returns the consequents ranked by lift and confidence.
    """
    # Filter rules where the product is in the antecedents
    matched_rules = rules_df[rules_df['antecedents'].apply(lambda ant: product_name in ant)]

    if matched_rules.empty:
        return f"No recommendations available for '{product_name}'."

    # Sort by lift and then confidence
    sorted_rules = matched_rules.sort_values(by=['lift', 'confidence'], ascending=[False, False])

    # Extract recommended products from consequents
    recommendations = []
    seen = set()
    seen.add(product_name)

    for _, row in sorted_rules.iterrows():
        consequent_items = row['consequents']
        for item in consequent_items:
            if item not in seen:
                seen.add(item)
                recommendations.append({
                    'Product': item,
                    'Support': round(row['support'], 4),
                    'Confidence': round(row['confidence'], 4),
                    'Lift': round(row['lift'], 4)
                })
                if len(recommendations) == top_n:
                    break
        if len(recommendations) == top_n:
            break

    if not recommendations:
        return f"No unique recommendations available for '{product_name}'."

    return pd.DataFrame(recommendations)
