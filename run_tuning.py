"""Run hyperparameter tuning to improve model performance."""
import warnings
warnings.filterwarnings("ignore")

import pandas as pd
import numpy as np

from src.config import TRAIN_FEATURES, MODELS_DIR
from src.data_loader import load_processed_features, get_train_test_split
from src.train import tune_model, cross_validate_model, train_final_model
from src.evaluate import evaluate_model, plot_feature_importance

print("Loading processed features...")
train_df, test_df = load_processed_features()

X, y = get_train_test_split(train_df)
cat_cols = X.select_dtypes(include="object").columns.tolist()
X = X.drop(columns=cat_cols)
X = X.replace([np.inf, -np.inf], np.nan).fillna(X.median()).fillna(0)

print(f"Features: {X.shape}")

# Tune LightGBM with more trials
print("\n=== TUNING LightGBM ===")
lgbm_result = tune_model("lightgbm", X, y, n_trials=30)
print(f"Best LightGBM score: {lgbm_result['best_score']:.4f}")
print(f"Best params: {lgbm_result['best_params']}")

# Cross-validate with best params
print("\n=== CV with tuned LightGBM ===")
cv_result = cross_validate_model("lightgbm", X, y, params=lgbm_result["best_params"])
print(f"Tuned LightGBM ROC-AUC: {cv_result['mean_score']:.4f} (+/- {cv_result['std_score']:.4f})")

# Evaluate
metrics = evaluate_model("lightgbm_tuned", y.values, cv_result["oof_predictions"])

# Train final tuned model
print("\nTraining final tuned LightGBM...")
final_model = train_final_model("lightgbm", X, y, params=lgbm_result["best_params"],
                                 save_path=MODELS_DIR / "best_lightgbm_tuned.joblib")
fi_df = plot_feature_importance(final_model, X.columns.tolist(), "lightgbm_tuned")
print("\nTop 10 features:")
print(fi_df.head(10).to_string(index=False))

print(f"\n=== TUNING COMPLETE ===")
print(f"Final ROC-AUC: {cv_result['mean_score']:.4f}")
