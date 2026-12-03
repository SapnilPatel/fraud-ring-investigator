"""Step 3 - supervised baseline: XGBoost per-account classifier.

Run:  python -m src.baseline

Same per-account features as the ring detector, but this model is trained on labels.
Time-based split: it learns from the train window (Sep 1-6) and is scored on the test window
(Sep 7 onward). Features and labels in each window come only from that window's transfers,
so nothing from the test days leaks into training.
"""
from pathlib import Path

import pandas as pd
from xgboost import XGBClassifier

from src.features import FEATURE_COLUMNS

DATA_DIR = Path("data/processed")
SCORES_PATH = DATA_DIR / "xgb_scores.parquet"


def load_window(window: str, data_dir: Path = DATA_DIR) -> pd.DataFrame:
    """Features joined with labels for one time window."""
    features = pd.read_parquet(data_dir / f"account_features_{window}.parquet")
    labels = pd.read_parquet(data_dir / f"account_labels_{window}.parquet")
    return features.merge(labels, on="account")


def train_model(train: pd.DataFrame) -> XGBClassifier:
    """Default-ish XGBoost. Laundering accounts are rare, so positives are up-weighted."""
    positives = int(train["is_laundering"].sum())
    model = XGBClassifier(
        n_estimators=300,
        max_depth=6,
        learning_rate=0.1,
        subsample=0.8,
        colsample_bytree=0.8,
        scale_pos_weight=(len(train) - positives) / positives,
        eval_metric="aucpr",
        random_state=42,
        n_jobs=-1,
    )
    model.fit(train[FEATURE_COLUMNS], train["is_laundering"])
    return model


def main() -> None:
    train, test = load_window("train"), load_window("test")
    model = train_model(train)
    scores = test[["account", "is_laundering"]].copy()
    scores["xgb_score"] = model.predict_proba(test[FEATURE_COLUMNS])[:, 1]
    scores.to_parquet(SCORES_PATH, index=False)

    print(f"train: {len(train)} accounts, {int(train['is_laundering'].sum())} laundering")
    print(f"test:  {len(test)} accounts, {int(test['is_laundering'].sum())} laundering")
    importance = pd.Series(model.feature_importances_, index=FEATURE_COLUMNS).sort_values(ascending=False)
    print("top features:", importance.head(6).round(3).to_dict())


if __name__ == "__main__":
    main()
