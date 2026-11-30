# Dashboard test checklist (Anne)

Mark each line Pass / Fail. For every Fail, add a row to `docs/bug_log.csv` with the owner.
Who usually owns what: data cleaning = Pao, outliers and basket = Pearl, charts = Dean, itemsets = Julianne,
rules and recommend() = MJ, the app itself = Jeff.

## A. Fresh start (use a clean copy of the project folder on a different laptop if possible)
- [ ] Followed README steps 1-2 (venv + `pip install -r requirements.txt`) without errors
- [ ] `python run_all.py` finishes with "All steps finished" (note the time)
- [ ] `python -m streamlit run app.py` opens the dashboard in the browser

## B. Sidebar
- [ ] Every data file shows a green check; chart images are counted
- [ ] "Reload data" works and does not crash

## C. Overview
- [ ] Metrics show numbers (no "n/a")
- [ ] Invoices (baskets) = number of rows in `outputs/basket_onehot.csv`; Strong rules = rows in `outputs/association_rules.csv`
- [ ] Data quality checks show 0 problems (only "CustomerID = Unknown" may be above 0)
- [ ] The "before and after" expander opens and the numbers look reasonable

## D. Charts
- [ ] Every chart displays (no broken images), titles and labels are readable
- [ ] The interpretation under each chart makes sense (if a .txt file was added)

## E. Frequent Itemsets
- [ ] Itemset size filter, minimum support slider and product search each change the table
- [ ] The count "Showing X of Y" is correct; support values are >= the final min support
- [ ] CSV download opens in Excel; the top-itemsets chart matches the table
- [ ] The min-support comparison table is present

## F. Association Rules
- [ ] Confidence and lift sliders, sorting and search work; empty results show a message, not an error
- [ ] The "strongest rule" sentence matches the first row of the table
- [ ] Scatter plot displays; CSV download works

## G. Recommender
- [ ] Choose a product, press Recommend: a table appears and the selected product is not in its own results
- [ ] Changing "how many recommendations" changes the number of rows
- [ ] Untick "Only show products that have recommendations", pick a product without rules: a friendly message appears
- [ ] Results match `recommend()` run directly in Python for the same product
- [ ] Test at least 5 different products (write them in the bug log if any look wrong)

## H. Evaluation tab
- [ ] Hit Rate@5 values match `outputs/evaluation_summary.csv`
- [ ] Charts and the draft report display

## I. Robustness
- [ ] Temporarily rename `outputs/association_rules.csv`: the app shows a message and does not crash (rename it back)
- [ ] Temporarily empty a CSV file: the app shows a message and does not crash (restore it)
- [ ] Refresh the browser page: everything still works
