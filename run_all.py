"""Run the whole pipeline in order:  python run_all.py"""
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
STEPS = [
    ("                          DATA PREPROCESSING", "01_preprocessing.py"),
    ("                     OUTLIERS AND BASKET CLEANING", "02_outliers_basket.py"),
    ("                           EDA AND CHARTS", "03_eda_charts.py"),
    ("                          APRIORI ALGORITHM", "04_apriori.py"),
    ("                 ASSOCIATION RULES AND RECOMMENDATIONS", "05_rules_recommender.py"),
    ("                            EVALUATION", "06_evaluation.py"),
    ("                 TESTING AND FINAL RECOMMENDATIONS", "test_recommender.py"),
]

env = dict(os.environ, PYTHONIOENCODING="utf-8")
start = time.time()
for label, script in STEPS:
    print("\n" + "=" * 70 + f"\n{label}\n" + "=" * 70, flush=True)
    result = subprocess.run([sys.executable, str(ROOT / script)], cwd=ROOT, env=env)
    if result.returncode != 0:
        sys.exit(f"\nStopped: {script} failed (see the error above).")

print(f"\nAll steps finished in {time.time() - start:.1f}s. Results are in outputs/ and charts/.")
