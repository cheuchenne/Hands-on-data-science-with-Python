"""Project root so scripts work from any working directory."""

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = ROOT / "data" / "raw" / "telco" / "telco_customers.csv"
FIGURES = ROOT / "figures"


def ensure_figures() -> Path:
    FIGURES.mkdir(parents=True, exist_ok=True)
    return FIGURES
