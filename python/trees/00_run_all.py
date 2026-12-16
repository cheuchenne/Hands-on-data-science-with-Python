"""Fit and assess the tree methods."""

from pathlib import Path
import runpy

HERE = Path(__file__).resolve().parent
if __name__ == "__main__":
    runpy.run_path(str(HERE / "02_assess_trees.py"), run_name="__main__")
