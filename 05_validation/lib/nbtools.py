"""Build and execute the per-analysis notebooks.

Each analysis has a compute script (scripts/Ax_*.py) that writes results/<analysis>/;
the notebook only LOADS those results, draws the figures inline and states the numbers.
"""
from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import nbformat as nbf

ROOT = Path(__file__).resolve().parents[1]          # 05_validation/
NB_DIR = ROOT / "notebooks"

SETUP = r'''
import sys, json, warnings
from pathlib import Path
ROOT = Path.cwd().parent if Path.cwd().name == "notebooks" else Path.cwd()
sys.path.insert(0, str(ROOT / "lib"))
warnings.filterwarnings("ignore")
import numpy as np, pandas as pd, matplotlib.pyplot as plt
from IPython.display import display, Markdown, Image
pd.set_option("display.width", 220); pd.set_option("display.max_columns", 40)
plt.rcParams.update({"figure.dpi": 110, "savefig.dpi": 300, "font.size": 10,
                     "axes.spines.top": False, "axes.spines.right": False})
'''.strip()


def placeholder_banner(text):
    # explicit dark text: without it, dark-theme viewers render white text on the pale background (unreadable)
    return ("<div style='background:#fff3cd;color:#3d2c00;border:2px solid #d39e00;padding:8px;"
            f"font-weight:bold'>PLACEHOLDER: {text}</div>")


def build(name, cells, execute=True, timeout=3600):
    """cells: list of ('md'|'code', source). Writes notebooks/<name>.ipynb and executes it."""
    nb = nbf.v4.new_notebook()
    nb.metadata["kernelspec"] = {"name": "mrf", "display_name": "mrf (Python 3.11)", "language": "python"}
    nb.cells = [nbf.v4.new_code_cell(SETUP)]
    for kind, src in cells:
        nb.cells.append(nbf.v4.new_markdown_cell(src.strip()) if kind == "md"
                        else nbf.v4.new_code_cell(src.strip()))
    NB_DIR.mkdir(parents=True, exist_ok=True)
    path = NB_DIR / f"{name}.ipynb"
    nbf.write(nb, path)
    if execute:
        r = subprocess.run([sys.executable, "-m", "jupyter", "nbconvert", "--to", "notebook",
                            "--execute", "--inplace", "--ExecutePreprocessor.kernel_name=mrf", f"--ExecutePreprocessor.timeout={timeout}",
                            str(path)], capture_output=True, text=True, cwd=str(NB_DIR))
        if r.returncode != 0:
            print(r.stderr[-4000:])
            raise RuntimeError(f"notebook {name} failed")
    return path


def save_fig(fig, outdir, stem):
    outdir = Path(outdir); outdir.mkdir(parents=True, exist_ok=True)
    fig.savefig(outdir / f"{stem}.png", dpi=300, bbox_inches="tight")
    fig.savefig(outdir / f"{stem}.pdf", bbox_inches="tight")
