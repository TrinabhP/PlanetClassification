from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
SPLIT_DIR = ROOT / "splits"


def load_splits(include_test=False):
    """All rows from splits.csv. Test rows are excluded unless explicitly requested."""
    df = pd.read_csv(SPLIT_DIR / "splits.csv")
    if not include_test:
        df = df[df.split != "test"].reset_index(drop=True)
    return df


def get_train(seed=None, budget="all"):
    """Training rows for a label budget (10/50/200 per class) and seed, or the full train split."""
    if budget == "all":
        df = load_splits()
        return df[df.split == "train"].reset_index(drop=True)
    b = pd.read_csv(SPLIT_DIR / "budgets.csv")
    return b[(b.seed == seed) & (b.budget == budget)].reset_index(drop=True)


def get_val():
    df = load_splits()
    return df[df.split == "val"].reset_index(drop=True)


CLASSES = sorted(pd.read_csv(SPLIT_DIR / "splits.csv").class_name.unique())