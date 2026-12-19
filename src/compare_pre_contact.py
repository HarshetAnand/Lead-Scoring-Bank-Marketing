"""
Compare the original lead scoring model (with call duration) against a
pre-contact version (without call duration).

Usage (from the repo root):
    python src/compare_pre_contact.py
"""
import os
import sys

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import feature_engineering as fe

ORIG_CAT = fe.get_categorical_features
ORIG_NUM = fe.get_numerical_features


def run(df, drop_duration):
    if drop_duration:
        fe.get_categorical_features = lambda: [c for c in ORIG_CAT() if c != 'duration_bucket']
        fe.get_numerical_features = lambda: [c for c in ORIG_NUM() if c != 'duration']
    else:
        fe.get_categorical_features = ORIG_CAT
        fe.get_numerical_features = ORIG_NUM

    import importlib
    import model
    importlib.reload(model)
    from scoring import score_leads, success_rate_by_tier

    pipeline, X_test, y_test, proba, metrics = model.train_model(df)
    scored = score_leads(proba, y_test.values)

    label = "WITHOUT duration (pre-contact)" if drop_duration else "WITH duration (original)"
    print("=" * 60)
    print(label)
    print("=" * 60)
    print(f"Test AUC:      {metrics['test_auc']:.3f}")
    print(f"5-fold CV AUC: {metrics['cv_mean_auc']:.3f} +/- {metrics['cv_std_auc']:.3f}")

    print("\nConversion rate by tier:")
    print(success_rate_by_tier(scored).to_string(index=False))

    ranked = scored.sort_values('probability', ascending=False).reset_index(drop=True)
    total = ranked['actual_outcome'].sum()
    base = ranked['actual_outcome'].mean()
    n = len(ranked)
    top10 = ranked.iloc[: n // 10]['actual_outcome'].mean()
    print(f"\nBaseline conversion rate: {base:.1%}")
    print(f"Top 10% conversion rate:  {top10:.1%} ({top10 / base:.1f}x baseline)")
    for pct in (20, 30):
        share = ranked.iloc[: n * pct // 100]['actual_outcome'].sum() / total
        print(f"Top {pct}% of leads capture {share:.0%} of conversions")

    print(f"\nAverage model 'probability': {proba.mean():.1%} vs actual rate {base:.1%}")

    # Time-based check: the file is ordered by date (May 2008 to November 2010),
    # so train on the first 80% of rows and test on the last 20%.
    d = fe.engineer_features(df)
    y = (d['y'].astype(str).str.lower() == 'yes').astype(int)
    cols = fe.get_categorical_features() + fe.get_numerical_features()
    cut = int(len(d) * 0.8)
    time_pipe = model.build_pipeline()
    time_pipe.fit(d[cols].iloc[:cut], y.iloc[:cut])
    time_auc = roc_auc_score(y.iloc[cut:], time_pipe.predict_proba(d[cols].iloc[cut:])[:, 1])
    print(f"Time-based AUC (train on first 80% of rows, test on last 20%): {time_auc:.3f}")
    print()


if __name__ == '__main__':
    path = sys.argv[1] if len(sys.argv) > 1 else 'data/bank-full.csv'
    df = pd.read_csv(path, sep=';')
    run(df, drop_duration=False)
    run(df, drop_duration=True)
