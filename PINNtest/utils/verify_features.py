"""
Utility to verify that training and inference use identical feature ordering.
Run this before training and before deployment:
    python utils/verify_features.py
"""
import numpy as np
import pandas as pd


GROUPED_ORDER = (
    [f'vm_{i}' for i in range(39)] +
    [f'p_{i}'  for i in range(39)] +
    [f'q_{i}'  for i in range(39)]
)


def verify_csv_columns(csv_path: str) -> bool:
    """Check that a CSV file contains all expected feature columns."""
    df      = pd.read_csv(csv_path, nrows=1)   # only read header
    missing = [c for c in GROUPED_ORDER if c not in df.columns]

    if missing:
        print(f"❌ Missing columns in {csv_path}: {missing[:5]}")
        return False

    print(f"✓ {csv_path}: all 117 feature columns present")
    print(f"  First 3 features: {GROUPED_ORDER[:3]}")
    print(f"  Last  3 features: {GROUPED_ORDER[-3:]}")
    return True


def verify_feature_slice(X_sample: np.ndarray) -> None:
    """
    Given one feature vector of length 117, print value ranges
    for each feature group to sanity-check the ordering.
    """
    assert len(X_sample) == 117, \
        f"Expected 117 features, got {len(X_sample)}"

    vm = X_sample[0:39]
    p  = X_sample[39:78]
    q  = X_sample[78:117]

    print(f"vm range: [{vm.min():.3f}, {vm.max():.3f}]  "
          f"(expected ~0.1 to ~1.3 pu)")
    print(f"p  range: [{p.min():.3f},  {p.max():.3f}]  "
          f"(expected ~-13 to ~13 pu)")
    print(f"q  range: [{q.min():.3f},  {q.max():.3f}]  "
          f"(expected ~-13 to ~13 pu)")

    # Sanity check: vm values should be positive and near 1.0
    if vm.min() < 0:
        print("⚠️  WARNING: negative vm values — possible column mismatch!")
    elif vm.min() > 2.0:
        print("⚠️  WARNING: very large vm values — possible column mismatch!")
    else:
        print("✓ vm values look physically reasonable")


if __name__ == '__main__':
    print("=== Feature Order Verification ===\n")

    # Check training data
    verify_csv_columns('final_data/ieee39_final_dataset.csv')
    print()

    # Check demo data
    verify_csv_columns('DEMO_PERFECT.csv')
    print()

    # Check a sample from demo data
    df     = pd.read_csv('DEMO_PERFECT.csv')
    sample = df[GROUPED_ORDER].iloc[0].values
    print("Sample 0 feature ranges:")
    verify_feature_slice(sample)