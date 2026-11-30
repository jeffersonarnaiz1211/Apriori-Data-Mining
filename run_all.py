"""Run the whole pipeline in order:  python run_all.py"""
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
STEPS = [
    ("Pao      - data preprocessing", "01_preprocessing.py"),
    ("Pearl    - outliers and basket", "02_outliers_basket.py"),
    ("Dean     - EDA and charts", "03_eda_charts.py"),
    ("Julianne - Apriori", "04_apriori.py"),
    ("MJ       - rules and recommender", "05_rules_recommender.py"),
    ("Anne     - recommender", "06_evaluation.py"),
    ("Test     - check all outputs", "test_recommender.py"),
]

env = dict(os.environ, PYTHONIOENCODING="utf-8")
start = time.time()
for label, script in STEPS:
    print("\n" + "=" * 70 + f"\n{label}  ({script})\n" + "=" * 70, flush=True)
    result = subprocess.run([sys.executable, str(ROOT / script)], cwd=ROOT, env=env)
    if result.returncode != 0:
        sys.exit(f"\nStopped: {script} failed (see the error above).")

print(f"\nAll steps finished in {time.time() - start:.1f}s. Results are in outputs/ and charts/.")
