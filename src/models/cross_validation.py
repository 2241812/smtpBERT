"""
K-fold cross-validation for model evaluation.
Implements stratified k-fold cross-validation as specified in the paper.
"""

import json
import os
import time
import numpy as np
import pandas as pd
from typing import Dict, Any, List, Tuple
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
from sklearn.preprocessing import StandardScaler

from . import baseline_models
from .config import *
from .data import load_training_data
from .evaluation import create_or_load_fixed_eval_indices


def run_kfold_cross_validation(
    model_type: str = "all",
    n_splits: int = 5,
    random_state: int = RANDOM_SEED
) -> Dict[str, Any]:
    """
    Run stratified k-fold cross-validation for specified model type.
    
    Args:
        model_type: "all", "baseline", "distilbert", "lr", "rf", "xgb"
        n_splits: Number of folds (default: 5 as per paper)
        random_state: Random seed for reproducibility
        
    Returns:
        Dictionary containing mean and std of metrics across folds
    """
    print(f"Starting {n_splits}-fold cross-validation for {model_type}")
    
    # Load full training data
    train_dataset, _ = load_training_data(TRAIN_DATA_PATH, TEST_DATA_PATH)
    train_df = pd.DataFrame({
        'url': train_dataset['url'],
        'label': train_dataset['label']
    })
    
    # Prepare features for baseline models
    train_urls = train_df['url'].tolist()
    train_labels = train_df['label'].values
    
    # Initialize StratifiedKFold
    skf = StratifiedKFold(
        n_splits=n_splits,
        shuffle=True,
        random_state=random_state
    )
    
    # Store results from each fold
    fold_results = []
    
    for fold_idx, (train_idx, val_idx) in enumerate(skf.split(train_urls, train_labels)):
        print(f"\nFold {fold_idx + 1}/{n_splits}")
        
        # Split data for this fold
        X_train_fold = [train_urls[i] for i in train_idx]
        X_val_fold = [train_urls[i] for i in val_idx]
        y_train_fold = np.array([train_labels[i] for i in train_idx])
        y_val_fold = np.array([train_labels[i] for i in val_idx])
        
        # Prepare features for this fold
        _, X_train_features, X_val_features = baseline_models.prepare_features(X_train_fold, X_val_fold)
        
        fold_result = {"fold": fold_idx + 1}
        
        # Evaluate based on model type
        if model_type in ["all", "baseline", "lr"]:
            lr_model, lr_scaler, lr_metrics = baseline_models.run_logistic_regression(
                X_train_features, X_val_features, y_train_fold, y_val_fold
            )
            fold_result["logistic_regression"] = lr_metrics
            
        if model_type in ["all", "baseline", "rf"]:
            rf_model, rf_metrics = baseline_models.run_random_forest(
                X_train_features, X_val_features, y_train_fold, y_val_fold
            )
            fold_result["random_forest"] = rf_metrics
            
        if model_type in ["all", "baseline", "xgb"]:
            xgb_model, xgb_metrics = baseline_models.run_xgboost(
                X_train_features, X_val_features, y_train_fold, y_val_fold
            )
            fold_result["xgboost"] = xgb_metrics
            
        if model_type in ["all", "distilbert"]:
            # For DistilBERT, we'd need to save/load models for each fold
            # This is computationally expensive, so we'll handle it separately
            # For now, we'll note that DistilBERT CV would be done separately
            fold_result["distilbert"] = {"status": "skipped_in_baseline_cv"}
            
        fold_results.append(fold_result)
        
        print(f"Completed fold {fold_idx + 1}")
    
    # Aggregate results across folds
    aggregated = _aggregate_fold_results(fold_results, model_type)
    
    print(f"\n{n_splits}-fold cross-validation completed for {model_type}")
    return aggregated


def _aggregate_fold_results(
    fold_results: List[Dict[str, Any]], 
    model_type: str
) -> Dict[str, Any]:
    """
    Aggregate results from multiple folds, computing mean and standard deviation.
    """
    aggregated = {
        "n_splits": len(fold_results),
        "model_type": model_type,
        "folds": fold_results
    }
    
    # Define metrics to aggregate
    metrics_to_aggregate = [
        "accuracy", "precision", "recall", "f1"
    ]
    
    # Define model types to check
    model_types = ["logistic_regression", "random_forest", "xgboost", "distilbert"]
    
    for model_name in model_types:
        if model_type in ["all", "baseline"] or model_name in model_type:
            model_results = []
            for fold in fold_results:
                if model_name in fold and isinstance(fold[model_name], dict):
                    model_results.append(fold[model_name])
                    
            if model_results:
                aggregated[model_name] = {}
                for metric in metrics_to_aggregate:
                    values = []
                    for result in model_results:
                        if metric in result:
                            # Handle string metrics like "85.23%"
                            val = result[metric]
                            if isinstance(val, str) and val.endswith('%'):
                                val = float(val.rstrip('%'))
                            elif isinstance(val, (int, float)):
                                val = float(val)
                            else:
                                continue
                            values.append(val)
                    
                    if values:
                        aggregated[model_name][f"mean_{metric}"] = np.mean(values)
                        aggregated[model_name][f"std_{metric}"] = np.std(values)
                        aggregated[model_name][f"{metric}_values"] = values
    
    return aggregated


def run_baseline_kfold() -> Dict[str, Any]:
    """
    Run k-fold cross-validation specifically for baseline models.
    """
    return run_kfold_cross_validation(model_type="baseline")


if __name__ == "__main__":
    # Test the cross-validation function
    print("Testing K-fold cross-validation...")
    results = run_baseline_kfold()
    print(json.dumps(results, indent=2))
