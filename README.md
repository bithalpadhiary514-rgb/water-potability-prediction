# Water Quality Prediction and Analysis

VOIS AICTE Batch 2 (2026–2027) – Major Project

Predicts whether a water sample is **potable (1)** or **non-potable (0)** from nine water-quality measurements, using scikit-learn pipelines and three classification models.

> ⚠️ **Learning project only.** Predictions are not proof that water is safe and must never replace official laboratory testing.

## Dataset
`data/water_potability.csv` – 3,276 samples, 9 features (`ph`, `Hardness`, `Solids`, `Chloramines`, `Sulfate`, `Conductivity`, `Organic_carbon`, `Trihalomethanes`, `Turbidity`) and the target `Potability`.
- Missing values: `ph` 491, `Sulfate` 781, `Trihalomethanes` 162 · Duplicates: 0
- Class balance: 61% non-potable (1,998) / 39% potable (1,278)

## Approach
1. Inspect and clean (missing values, duplicates, range checks)
2. Visualize (class balance, missing values, distributions, boxplots, correlations)
3. Stratified 80/20 train-test split **before** any preprocessing (no leakage)
4. Pipelines: median imputation (+ scaling for Logistic Regression), `class_weight="balanced"`
5. Tune with 5-fold stratified CV (F1) on training data only
6. Evaluate on the test set, inspect feature importance, test a sample reading, save models

## Results (test set, 656 samples)
| Model | Accuracy | Precision | Recall | F1 |
|---|---|---|---|---|
| Logistic Regression | 0.530 | 0.422 | 0.547 | 0.476 |
| Decision Tree | 0.608 | 0.498 | 0.395 | 0.440 |
| **Random Forest** | **0.654** | **0.568** | 0.473 | **0.516** |

The majority-class baseline accuracy is 0.610, so the gain over guessing is small: features correlate only weakly with potability (|r| < 0.04). `ph` and `Sulfate` rank highest in feature importance, but importance is spread across all nine features.

## Limitations
- Modest performance; both false-safe and false-unsafe predictions occur
- Only nine measurements (no bacteria, heavy metals, pesticides)
- Data origin and labelling standard are undocumented
- ~24% of `Sulfate` and ~15% of `ph` values were imputed
- Not a substitute for laboratory testing

## Project structure
```
├── Water_Quality_Prediction.ipynb   # main notebook (run top to bottom)
├── predict.py                       # score a single sample with the saved model
├── requirements.txt
├── data/water_potability.csv
├── models/                          # saved pipelines (.joblib)
├── figures/                         # charts exported by the notebook
├── results/                         # model_comparison.csv, feature_importance.csv
└── presentation/                    # editable PPTX
```

## How to run
```bash
git clone https://github.com/bithalpadhiary514-rgb/water-potability-prediction.git
cd water-potability-prediction
pip install -r requirements.txt
jupyter notebook Water_Quality_Prediction.ipynb     # or: jupyter lab
python predict.py                                   # sample prediction
python predict.py --ph 7.1 --hardness 190 --solids 18500 --chloramines 7.2 \
  --sulfate 330 --conductivity 420 --organic_carbon 14 --trihalomethanes 66 --turbidity 3.9
```
Models were trained with scikit-learn 1.9.1; use a similar version to load the `.joblib` files.

## Author
Bithal Padhiary · Kalinga Institute of Industrial Technology · AICTE Student ID: STU6d5e871693017179147509 · bithalpadhiary514@gmail.com
