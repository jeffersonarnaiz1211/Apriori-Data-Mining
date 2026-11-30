"""Small helpers shared by all steps: printing tables, chart style, saving charts."""
import sys

import matplotlib
matplotlib.use("Agg")                    # save charts as PNG files instead of opening windows
import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.ticker import FuncFormatter  # noqa: F401  (used by the chart steps)

from config import CHART_DIR, ROOT

try:                                     # avoid errors printing symbols like the pound sign on Windows
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass

INK, BLUE, TEAL = "#1f2937", "#2563eb", "#0d9488"
plt.rcParams.update({
    "figure.dpi": 100, "font.size": 12, "axes.titlesize": 15, "axes.titleweight": "bold",
    "axes.labelsize": 12, "axes.spines.top": False, "axes.spines.right": False,
    "axes.edgecolor": "#9ca3af", "axes.labelcolor": INK, "text.color": INK,
    "xtick.color": INK, "ytick.color": INK, "axes.grid": True, "grid.color": "#e5e7eb",
})


def show(obj, title=None):
    """Replacement for Colab's display(): print a table (or value) with a title."""
    if title:
        print(f"\n--- {title} ---")
    with pd.option_context("display.width", 200, "display.max_columns", 30,
                           "display.max_colwidth", 60):
        print(obj)


def save_chart(fig, filename):
    """Save a figure into the charts folder as a PNG."""
    fig.tight_layout()
    path = CHART_DIR / filename
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print("Saved chart:", path.relative_to(ROOT))
