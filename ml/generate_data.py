"""Create synthetic sewing machine readings. No real machine or person is involved."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from features import FEATURES, TARGET


def make_data(rows: int, seed: int) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    df = pd.DataFrame({
        "motor_temp_c": rng.normal(55, 8, rows),
        "vibration_mm_s": rng.gamma(4.0, 0.6, rows),
        "motor_current_a": rng.normal(2.5, 0.4, rows),
        "thread_breaks_per_hour": rng.poisson(2.5, rows),
        "hours_since_service": rng.uniform(0, 600, rows),
    })
    # Hot, shaking, overdue machines that keep breaking thread are riskier. The
    # random term means that no model can be perfect, as with real sensors.
    score = (0.14 * (df.motor_temp_c - 55) + 1.2 * (df.vibration_mm_s - 2.4)
             + 0.8 * (df.motor_current_a - 2.5) + 0.45 * (df.thread_breaks_per_hour - 2.5)
             + 0.006 * (df.hours_since_service - 300) - 2.2)
    df[TARGET] = (score + rng.logistic(0, 0.6, rows) > 0).astype(int)
    return df[FEATURES + [TARGET]].round(3)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", default="data")
    args = parser.parse_args()
    out = Path(args.out)
    (out / "train").mkdir(parents=True, exist_ok=True)
    (out / "test").mkdir(parents=True, exist_ok=True)
    make_data(4000, seed=1).to_csv(out / "train" / "train.csv", index=False)
    make_data(1000, seed=2).to_csv(out / "test" / "test.csv", index=False)
    print("Wrote synthetic data to", out)
