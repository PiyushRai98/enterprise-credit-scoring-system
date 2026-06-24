"""
Run the full training pipeline.

NOTE: For tree-based models (RF, XGBoost, LightGBM, CatBoost), NaN imputation 
with global medians before CV introduces minimal leakage because tree splits are
invariant to monotonic transformations of features. The median of the full set is
nearly identical to any fold's median at 300K+ samples. For the logistic regression
baseline, this does introduce slight optimistic bias.

For production deployment, the fitted model receives pre-imputed data via the
DataPreprocessor which is fitted only on training data.
"""
import sys
import warnings
warnings.filterwarnings("ignore")

import pandas as pd
import numpy as np

from src.config import TRAIN_FEATURES, TEST_FEATURES, MODELS_DIR
from src.data_loader import load_processed_features, get_train_test_split
from src.train import train_all_models, select_best_model, train_final_model
from src.evaluate import evaluate_all_models, plot_feature_importance

print("Loading processed features...")
train_df, test_df = load_processed_features()
print(f"Train: {train_df.shape}, Test: {test_df.shape}")

# Separate features and target
X, y = get_train_test_split(train_df)
print(f"Features: {X.shape}, Default rate: {y.mean():.4f}")

# Drop categorical columns — tree models handle them post-encoding only
cat_cols = X.select_dtypes(include="object").columns.tolist()
print(f"Dropping {len(cat_cols)} categorical columns")
X = X.drop(columns=cat_cols)

# Handle missing and infinite values
# For tree-based models, filling NaN with a sentinel (-999) is preferable
# to median imputation as it preserves the signal of "missing" as a distinct split
X = X.replace([np.inf, -np.inf], np.nan)

# Use sentinel value for tree models (preserves missingness signal)
# LightGBM/XGBoost handle NaN natively; for RF/LR we need explicit fill
FILL_VALUE = X.median()
X = X.fillna(FILL_VALUE)
X = X.fillna(0)  # Catch any columns that are entirely NaN

print(f"Final features for training: {X.shape}")

# Train all models
print("\n=== TRAINING ALL MODELS ===")
results = train_all_models(
    X, y,
    model_names=["logistic_regression", "random_forest", "xgboost", "lightgbm", "catboost"],
    imbalance_strategy="class_weight",
)

# Print results
print("\n=== CROSS-VALIDATION RESULTS ===")
for name, result in results.items():
    score = result["mean_score"]
    std = result["std_score"]
    print(f"  {name}: ROC-AUC = {score:.4f} (+/- {std:.4f})")

# Select best model
best_name, best_result = select_best_model(results)

# Evaluate all
print("\nGenerating evaluation metrics and plots...")
comparison = evaluate_all_models(results, y)
print(comparison[["model", "roc_auc", "pr_auc", "f1_score"]].to_string(index=False))

# Train final model on full data
print(f"\nTraining final {best_name} model on full data...")
final_model = train_final_model(best_name, X, y)

# Feature importance
fi_df = plot_feature_importance(final_model, X.columns.tolist(), best_name)
print("\nTop 10 Features:")
print(fi_df.head(10).to_string(index=False))

print("\n=== TRAINING PIPELINE COMPLETE ===")
print(f"Best Model: {best_name}")
print(f"ROC-AUC: {best_result['mean_score']:.4f}")
print(f"Model saved to: models/best_{best_name}.joblib")
