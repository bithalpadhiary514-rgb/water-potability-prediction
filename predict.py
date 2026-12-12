"""Predict water potability for one sample using the saved model.

Usage:
    python predict.py                      # runs the built-in example
    python predict.py --ph 7.1 --hardness 190 --solids 18500 --chloramines 7.2 \
        --sulfate 330 --conductivity 420 --organic_carbon 14 \
        --trihalomethanes 66 --turbidity 3.9

Any value you leave out is treated as missing and filled with the training median
by the pipeline. This is a learning tool, NOT a substitute for laboratory testing.
"""
import argparse
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

FEATURES = ["ph", "Hardness", "Solids", "Chloramines", "Sulfate",
            "Conductivity", "Organic_carbon", "Trihalomethanes", "Turbidity"]
DEFAULT = dict(zip(FEATURES, [7.1, 190.0, 18500.0, 7.2, 330.0, 420.0, 14.0, 66.0, 3.9]))

parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
for f in FEATURES:
    parser.add_argument(f"--{f.lower()}", type=float, default=None)
args = parser.parse_args()

values = {f: getattr(args, f.lower()) for f in FEATURES}
if all(v is None for v in values.values()):
    values = DEFAULT
    print("No values given - using the built-in example reading.\n")
sample = pd.DataFrame([{k: (np.nan if v is None else v) for k, v in values.items()}])

model = joblib.load(Path(__file__).parent / "models" / "best_model.joblib")
proba = model.predict_proba(sample)[0]
label = "POTABLE (1)" if proba[1] >= 0.5 else "NON-POTABLE (0)"

print(sample.T.rename(columns={0: "value"}))
print(f"\nPrediction: {label}")
print(f"P(non-potable) = {proba[0]:.2f} | P(potable) = {proba[1]:.2f}")
print("\nWARNING: screening hint only - always rely on official laboratory testing.")
