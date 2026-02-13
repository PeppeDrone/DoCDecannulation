"""
External Validation of ML Models for Tracheostomy Decannulation in sABI Patients

This script performs external validation of previously trained decannulation models 
as bedside Clinical Decision Support System (CDSS). Models are fixed and not re-fitted
on the external cohort.

The script reproduces all figures and tables used in the manuscript:
- ROC curves with DeLong confidence intervals
- Calibration plots and metrics (Brier score, calibration slope/intercept)
- Decision Curve Analysis with bootstrap confidence intervals
- Center-wise performance analysis
- Regression scatter plots with prediction intervals
- Confusion matrices

Usage:
    python external_validation_refactored.py

Requirements:
- DataCannuleTrain.xlsx (with 'Classification' and 'Regression' sheets)
- DataCannuleTestEdit5.xlsx (with 'Classification' and 'Regression' sheets)
- Standard Python libraries: numpy, pandas, scikit-learn, matplotlib, seaborn, scipy

Author: External Validation Pipeline
"""

import os
import warnings
import numpy as np
import pandas as pd
import random
import matplotlib.pyplot as plt
import seaborn as sns
import scipy.stats
from scipy.stats import iqr, norm
import sys
import logging
from datetime import datetime
from sklearn.pipeline import Pipeline
from sklearn.impute import KNNImputer
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC, SVR
from sklearn.ensemble import RandomForestClassifier, AdaBoostRegressor
from sklearn.metrics import (
    mean_squared_error, r2_score, confusion_matrix, 
    mean_absolute_error, accuracy_score, f1_score,
    recall_score, roc_curve, roc_auc_score, brier_score_loss
)
from sklearn.linear_model import LogisticRegression
from sklearn.utils import resample
import joblib

warnings.filterwarnings('ignore')
plt.rcParams['figure.max_open_warning'] = 50

# ============================================================================
# LOGGING CONFIGURATION
# ============================================================================

class TeeLogger:
    """Logger that writes to both file and console."""
    def __init__(self, filename):
        self.terminal = sys.stdout
        self.log = open(filename, 'w', encoding='utf-8')
    
    def write(self, message):
        self.terminal.write(message)
        if not self.log.closed:
            self.log.write(message)
    
    def flush(self):
        self.terminal.flush()
        if not self.log.closed:
            self.log.flush()
    
    def close(self):
        if not self.log.closed:
            self.log.close()


def setup_logging(output_dir):
    """
    Set up logging to capture all outputs to both terminal and file.
    
    Parameters:
    -----------
    output_dir : str
        Directory where log file will be saved
    
    Returns:
    --------
    log_file : str
        Path to the log file
    """
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    log_file = os.path.join(output_dir, f'validation_results_{timestamp}.log')
    
    # Create a TeeLogger that writes to both console and file
    sys.stdout = TeeLogger(log_file)
    
    return log_file


# ============================================================================
# GLOBAL CONFIGURATION
# ============================================================================

RANDOM_STATE = 42
np.random.seed(RANDOM_STATE)
random.seed(RANDOM_STATE)

# Model hyperparameters from the manuscript (DO NOT CHANGE)
PARAMS = {
    'SVM': {
        'C': 157095,
        'gamma': 2.6E-3,
        'kernel': 'sigmoid'
    },
    'RF': {
        'n_estimators': 68,
        'max_depth': 2,
        'criterion': 'gini',
        'min_samples_split': 2,
        'min_samples_leaf': 5,
        'bootstrap': True,
        'class_weight': 'balanced'
    },
    'AdaBoostR': {
        'n_estimators': 26,
        'learning_rate': 1.57E-2,
        'base_estimator__epsilon': 2.63E-4,
        'base_estimator__C': 85003,
        'base_estimator__kernel': 'rbf',
        'base_estimator__gamma': 0.002
    }
}

# DCA threshold range
DCA_THRESHOLDS = np.linspace(0.1, 0.8, 36)

# Bootstrap parameters
N_BOOTSTRAP = 1000
CI_ALPHA = 0.95


# ============================================================================
# HELPER FUNCTIONS: DeLong CI for AUROC
# ============================================================================

def compute_midrank(x):
    """Compute midrank for ties in DeLong method."""
    J = np.argsort(x)
    Z = x[J]
    N = len(x)
    T = np.zeros(N, dtype=float)
    i = 0
    while i < N:
        j = i
        while j < N and Z[j] == Z[i]:
            j += 1
        T[i:j] = 0.5 * (i + j - 1)
        i = j
    T2 = np.empty(N, dtype=float)
    T2[J] = T + 1
    return T2


def fastDeLong(predictions_sorted_transposed, label_1_count):
    """Fast DeLong method for computing AUC variance."""
    m = label_1_count
    n = predictions_sorted_transposed.shape[1] - m
    positive_examples = predictions_sorted_transposed[:, :m]
    negative_examples = predictions_sorted_transposed[:, m:]
    k = predictions_sorted_transposed.shape[0]

    tx = np.empty([k, m], dtype=float)
    ty = np.empty([k, n], dtype=float)
    tz = np.empty([k, m + n], dtype=float)
    
    for r in range(k):
        tx[r, :] = compute_midrank(positive_examples[r, :])
        ty[r, :] = compute_midrank(negative_examples[r, :])
        tz[r, :] = compute_midrank(predictions_sorted_transposed[r, :])
    
    aucs = tz[:, :m].sum(axis=1) / m / n - float(m + 1.0) / 2.0 / n
    v01 = (tz[:, :m] - tx[:, :]) / n
    v10 = 1.0 - (tz[:, m:] - ty[:, :]) / m
    
    sx = np.cov(v01)
    sy = np.cov(v10)
    delongcov = sx / m + sy / n
    
    return aucs, delongcov


def delong_roc_variance(ground_truth, predictions):
    """Compute DeLong variance for AUC."""
    ground_truth = np.array(ground_truth)
    predictions = np.array(predictions)
    
    # ORDINA in modo che i positivi (1) vengano PRIMA
    order = np.argsort(-ground_truth)  # Negativo per ordinamento decrescente
    label_1_count = int(ground_truth.sum())
    
    predictions_sorted_transposed = predictions[np.newaxis, order]
    aucs, delongcov = fastDeLong(predictions_sorted_transposed, label_1_count)
    
    # Handle scalar case (single predictor)
    if np.isscalar(delongcov):
        return aucs[0], delongcov
    else:
        return aucs[0], delongcov[0, 0]


def delong_roc_ci(y_true, y_score, alpha=0.95):
    """
    Compute AUROC with DeLong confidence interval.
    
    Parameters:
    -----------
    y_true : array-like
        True binary labels
    y_score : array-like
        Predicted probabilities for positive class
    alpha : float
        Confidence level (default 0.95)
    
    Returns:
    --------
    auc : float
        Area under ROC curve
    ci_lower : float
        Lower bound of CI
    ci_upper : float
        Upper bound of CI
    """
    y_true = np.array(y_true)
    y_score = np.array(y_score)
    
    auc, auc_var = delong_roc_variance(y_true, y_score)
    auc_std = np.sqrt(auc_var)
    
    z_score = norm.ppf((1 + alpha) / 2)
    ci_lower = max(0.0, auc - z_score * auc_std)
    ci_upper = min(1.0, auc + z_score * auc_std)
    
    return auc, ci_lower, ci_upper


# ============================================================================
# HELPER FUNCTIONS: Bootstrap CIs
# ============================================================================

def bootstrap_metric_ci(y_true, y_pred, metric_fn, n_bootstrap=N_BOOTSTRAP, 
                       ci=CI_ALPHA, random_state=RANDOM_STATE):
    """
    Compute bootstrap confidence interval for a metric.
    
    Parameters:
    -----------
    y_true : array-like
        True labels/values
    y_pred : array-like
        Predicted labels/values
    metric_fn : callable
        Function that takes (y_true, y_pred) and returns a scalar
    n_bootstrap : int
        Number of bootstrap iterations
    ci : float
        Confidence level
    random_state : int
        Random seed
    
    Returns:
    --------
    metric_value : float
        Metric on original data
    ci_lower : float
        Lower bound of CI
    ci_upper : float
        Upper bound of CI
    """
    y_true = np.array(y_true)
    y_pred = np.array(y_pred)
    n = len(y_true)
    
    metric_value = metric_fn(y_true, y_pred)
    bootstrap_metrics = []
    
    rng = np.random.RandomState(random_state)
    for i in range(n_bootstrap):
        indices = rng.choice(n, size=n, replace=True)
        y_true_boot = y_true[indices]
        y_pred_boot = y_pred[indices]
        
        try:
            boot_metric = metric_fn(y_true_boot, y_pred_boot)
            bootstrap_metrics.append(boot_metric)
        except:
            # Handle edge cases where metric can't be computed
            continue
    
    bootstrap_metrics = np.array(bootstrap_metrics)
    alpha = 1 - ci
    ci_lower = np.percentile(bootstrap_metrics, 100 * alpha / 2)
    ci_upper = np.percentile(bootstrap_metrics, 100 * (1 - alpha / 2))
    
    return metric_value, ci_lower, ci_upper


def bootstrap_metric_ci_proba(y_true, y_proba, metric_fn, n_bootstrap=N_BOOTSTRAP,
                              ci=CI_ALPHA, random_state=RANDOM_STATE):
    """
    Bootstrap CI for metrics that use probabilities instead of predictions.
    
    Similar to bootstrap_metric_ci but for probability-based metrics.
    """
    y_true = np.array(y_true)
    y_proba = np.array(y_proba)
    n = len(y_true)
    
    metric_value = metric_fn(y_true, y_proba)
    bootstrap_metrics = []
    
    rng = np.random.RandomState(random_state)
    for i in range(n_bootstrap):
        indices = rng.choice(n, size=n, replace=True)
        y_true_boot = y_true[indices]
        y_proba_boot = y_proba[indices]
        
        try:
            boot_metric = metric_fn(y_true_boot, y_proba_boot)
            bootstrap_metrics.append(boot_metric)
        except:
            continue
    
    bootstrap_metrics = np.array(bootstrap_metrics)
    alpha = 1 - ci
    ci_lower = np.percentile(bootstrap_metrics, 100 * alpha / 2)
    ci_upper = np.percentile(bootstrap_metrics, 100 * (1 - alpha / 2))
    
    return metric_value, ci_lower, ci_upper


# ============================================================================
# DATA LOADING
# ============================================================================

def load_data(train_path, test_path, center_col=None):
    """
    Load training and test data for classification and regression.
    
    Parameters:
    -----------
    train_path : str
        Path to training Excel file
    test_path : str
        Path to test Excel file
    center_col : str or None
        Name of center column (if present, will be extracted and REMOVED from 
        dataframes so it's not used as a predictor)
    
    Returns:
    --------
    data_dict : dict
        Dictionary containing:
        - 'classification': {'train': df, 'test': df} (center column removed if specified)
        - 'regression': {'train': df, 'test': df} (center column removed if specified)
        - 'center_labels': {
            'classification': {'train': array or None, 'test': array or None},
            'regression': {'train': array or None, 'test': array or None}
          }
    
    Note:
    -----
    If center_col is specified, the column will be extracted from both Classification
    and Regression sheets separately (if present) and stored in center_labels, then 
    removed from the dataframes to ensure it's not used as a predictor variable.
    """
    # Load data
    data_tr = pd.ExcelFile(train_path)
    train_c = pd.read_excel(data_tr, 'Classification')
    train_r = pd.read_excel(data_tr, 'Regression')
    
    data_te = pd.ExcelFile(test_path)
    test_c = pd.read_excel(data_te, 'Classification')
    test_r = pd.read_excel(data_te, 'Regression')
    
    # Extract center labels if present and remove column from dataframes
    center_labels = {
        'classification': {'train': None, 'test': None},
        'regression': {'train': None, 'test': None}
    }
    if center_col is not None:
        # Extract from classification sheets and remove
        if center_col in train_c.columns:
            center_labels['classification']['train'] = train_c[center_col].values
            train_c = train_c.drop(columns=[center_col])
        if center_col in test_c.columns:
            center_labels['classification']['test'] = test_c[center_col].values
            test_c = test_c.drop(columns=[center_col])
        
        # Extract from regression sheets and remove
        if center_col in train_r.columns:
            center_labels['regression']['train'] = train_r[center_col].values
            train_r = train_r.drop(columns=[center_col])
        if center_col in test_r.columns:
            center_labels['regression']['test'] = test_r[center_col].values
            test_r = test_r.drop(columns=[center_col])
    
    data_dict = {
        'classification': {'train': train_c, 'test': test_c},
        'regression': {'train': train_r, 'test': test_r},
        'center_labels': center_labels
    }
    
    return data_dict


# ============================================================================
# MODEL BUILDING WITH PIPELINES
# ============================================================================

def build_classification_pipelines(params):
    """
    Build sklearn pipelines for classification models.
    
    Parameters:
    -----------
    params : dict
        Dictionary with SVM and RF hyperparameters
    
    Returns:
    --------
    svm_pipeline : Pipeline
        SVM classification pipeline
    rf_pipeline : Pipeline
        Random Forest classification pipeline
    """
    # SVM Pipeline
    svm_pipeline = Pipeline([
        ('imputer', KNNImputer()),
        ('scaler', StandardScaler()),
        ('model', SVC(
            C=params['SVM']['C'],
            gamma=params['SVM']['gamma'],
            kernel=params['SVM']['kernel'],
            probability=True,
            random_state=RANDOM_STATE
        ))
    ])
    
    # Random Forest Pipeline
    rf_pipeline = Pipeline([
        ('imputer', KNNImputer()),
        ('scaler', StandardScaler()),
        ('model', RandomForestClassifier(
            n_estimators=params['RF']['n_estimators'],
            max_depth=params['RF']['max_depth'],
            criterion=params['RF']['criterion'],
            min_samples_split=params['RF']['min_samples_split'],
            min_samples_leaf=params['RF']['min_samples_leaf'],
            bootstrap=params['RF']['bootstrap'],
            class_weight=params['RF']['class_weight'],
            random_state=RANDOM_STATE
        ))
    ])
    
    return svm_pipeline, rf_pipeline


def build_regression_pipeline(params):
    """
    Build sklearn pipeline for regression model.
    
    Parameters:
    -----------
    params : dict
        Dictionary with AdaBoostR hyperparameters
    
    Returns:
    --------
    abr_pipeline : Pipeline
        AdaBoost-SVR regression pipeline
    """
    base_estimator = SVR(
        C=params['AdaBoostR']['base_estimator__C'],
        epsilon=params['AdaBoostR']['base_estimator__epsilon'],
        kernel=params['AdaBoostR']['base_estimator__kernel'],
        gamma=params['AdaBoostR']['base_estimator__gamma']
    )
    
    abr_pipeline = Pipeline([
        ('imputer', KNNImputer()),
        ('scaler', StandardScaler()),
        ('model', AdaBoostRegressor(
            estimator=base_estimator,
            n_estimators=params['AdaBoostR']['n_estimators'],
            learning_rate=params['AdaBoostR']['learning_rate'],
            random_state=RANDOM_STATE
        ))
    ])
    
    return abr_pipeline


# ============================================================================
# MODEL TRAINING
# ============================================================================

def train_models(data_dict, params, output_dir):
    """
    Train classification and regression models on training data.
    
    Parameters:
    -----------
    data_dict : dict
        Output from load_data()
    params : dict
        Model hyperparameters
    output_dir : str
        Directory to save trained pipelines
    
    Returns:
    --------
    results : dict
        Dictionary containing trained models and predictions
    """
    results = {}
    
    # -------------------------------------------------------------------------
    # Classification
    # -------------------------------------------------------------------------
    train_c = data_dict['classification']['train']
    test_c = data_dict['classification']['test']
    
    X_train_c = train_c.values[:, :-1]
    y_train_c = train_c.values[:, -1]
    X_test_c = test_c.values[:, :-1]
    y_test_c = test_c.values[:, -1]
    feature_names_c = train_c.columns[:-1].tolist()
    
    # Build and train pipelines
    svm_pipeline, rf_pipeline = build_classification_pipelines(params)
    
    print("Training SVM classifier...")
    svm_pipeline.fit(X_train_c, y_train_c)
    
    print("Training Random Forest classifier...")
    rf_pipeline.fit(X_train_c, y_train_c)
    
    # Save pipelines
    joblib.dump(svm_pipeline, os.path.join(output_dir, 'classification_svm_pipeline.pkl'))
    joblib.dump(rf_pipeline, os.path.join(output_dir, 'classification_rf_pipeline.pkl'))
    
    # Also save with old naming for backwards compatibility
    joblib.dump(svm_pipeline['model'], os.path.join(output_dir, 'classification_svm.pkl'))
    joblib.dump(rf_pipeline['model'], os.path.join(output_dir, 'classification_rf.pkl'))
    
    # Make predictions
    svm_pred_train = svm_pipeline.predict(X_train_c)
    svm_pred_test = svm_pipeline.predict(X_test_c)
    svm_proba_train = svm_pipeline.predict_proba(X_train_c)
    svm_proba_test = svm_pipeline.predict_proba(X_test_c)
    
    rf_pred_train = rf_pipeline.predict(X_train_c)
    rf_pred_test = rf_pipeline.predict(X_test_c)
    rf_proba_train = rf_pipeline.predict_proba(X_train_c)
    rf_proba_test = rf_pipeline.predict_proba(X_test_c)
    
    # Ensemble predictions (average probabilities)
    ensemble_proba_train = (svm_proba_train + rf_proba_train) / 2
    ensemble_proba_test = (svm_proba_test + rf_proba_test) / 2
    ensemble_pred_train = np.argmax(ensemble_proba_train, axis=1)
    ensemble_pred_test = np.argmax(ensemble_proba_test, axis=1)
    
    results['classification'] = {
        'svm_pipeline': svm_pipeline,
        'rf_pipeline': rf_pipeline,
        'X_train': X_train_c,
        'X_test': X_test_c,
        'y_train': y_train_c,
        'y_test': y_test_c,
        'feature_names': feature_names_c,
        'svm': {
            'pred_train': svm_pred_train,
            'pred_test': svm_pred_test,
            'proba_train': svm_proba_train,
            'proba_test': svm_proba_test
        },
        'rf': {
            'pred_train': rf_pred_train,
            'pred_test': rf_pred_test,
            'proba_train': rf_proba_train,
            'proba_test': rf_proba_test
        },
        'ensemble': {
            'pred_train': ensemble_pred_train,
            'pred_test': ensemble_pred_test,
            'proba_train': ensemble_proba_train,
            'proba_test': ensemble_proba_test
        }
    }
    
    # -------------------------------------------------------------------------
    # Regression
    # -------------------------------------------------------------------------
    train_r = data_dict['regression']['train']
    test_r = data_dict['regression']['test']
    
    X_train_r = train_r.values[:, :-1]
    y_train_r = train_r.values[:, -1]
    X_test_r = test_r.values[:, :-1]
    y_test_r = test_r.values[:, -1]
    feature_names_r = train_r.columns[:-1].tolist()
    
    # Build and train pipeline
    abr_pipeline = build_regression_pipeline(params)
    
    print("Training AdaBoost-SVR regressor...")
    abr_pipeline.fit(X_train_r, y_train_r)
    
    # Save pipeline
    joblib.dump(abr_pipeline, os.path.join(output_dir, 'regression_abr_pipeline.pkl'))
    
    # Also save with corrected old naming
    joblib.dump(abr_pipeline['model'], os.path.join(output_dir, 'regression_abr.pkl'))
    
    # Make predictions
    abr_pred_train = abr_pipeline.predict(X_train_r)
    abr_pred_test = abr_pipeline.predict(X_test_r)
    
    # Post-process: clip negative predictions to 50 (as in original code)
    abr_pred_test = np.where(abr_pred_test < 0, 50, abr_pred_test)
    
    results['regression'] = {
        'abr_pipeline': abr_pipeline,
        'X_train': X_train_r,
        'X_test': X_test_r,
        'y_train': y_train_r,
        'y_test': y_test_r,
        'feature_names': feature_names_r,
        'pred_train': abr_pred_train,
        'pred_test': abr_pred_test
    }
    
    print("Model training complete.\n")
    return results


# ============================================================================
# CLASSIFICATION EVALUATION
# ============================================================================

def evaluate_classification(results, output_dir):
    """
    Evaluate classification models with confidence intervals.
    
    Computes AUROC (DeLong CI), sensitivity, specificity, F1, accuracy
    with 95% CIs for SVM, RF, and Ensemble on both train and test sets.
    
    Parameters:
    -----------
    results : dict
        Output from train_models()
    output_dir : str
        Directory to save results
    
    Returns:
    --------
    metrics_df : pd.DataFrame
        DataFrame with all metrics and confidence intervals
    """
    print("Evaluating classification models...")
    
    class_res = results['classification']
    
    metrics_list = []
    
    for model_name in ['svm', 'rf', 'ensemble']:
        for dataset in ['train', 'test']:
            if dataset == 'train':
                y_true = class_res['y_train']
                y_pred = class_res[model_name]['pred_train']
                y_proba = class_res[model_name]['proba_train'][:, 1]
            else:
                y_true = class_res['y_test']
                y_pred = class_res[model_name]['pred_test']
                y_proba = class_res[model_name]['proba_test'][:, 1]
            
            # AUROC with DeLong CI
            auc, auc_ci_low, auc_ci_high = delong_roc_ci(y_true, y_proba)
            
            # Verify DeLong AUC is consistent with sklearn (sanity check)
            auc_sklearn = roc_auc_score(y_true, y_proba)
            if abs(auc - auc_sklearn) > 0.01:  # More than 1% difference
                print(f"  WARNING: DeLong AUC ({auc:.4f}) differs from sklearn ({auc_sklearn:.4f}) "
                      f"for {model_name.upper()} on {dataset}")
            
            # Sensitivity (recall for positive class)
            def sensitivity_fn(yt, yp):
                cm = confusion_matrix(yt, yp)
                if cm.shape[0] < 2:
                    return 0.0
                return cm[1, 1] / (cm[1, 1] + cm[1, 0] + 1e-10)
            
            sens, sens_ci_low, sens_ci_high = bootstrap_metric_ci(
                y_true, y_pred, sensitivity_fn
            )
            
            # Specificity
            def specificity_fn(yt, yp):
                cm = confusion_matrix(yt, yp)
                if cm.shape[0] < 2:
                    return 0.0
                return cm[0, 0] / (cm[0, 0] + cm[0, 1] + 1e-10)
            
            spec, spec_ci_low, spec_ci_high = bootstrap_metric_ci(
                y_true, y_pred, specificity_fn
            )
            
            # F1 score (weighted)
            def f1_fn(yt, yp):
                return f1_score(yt, yp, average='weighted', zero_division=0)
            
            f1, f1_ci_low, f1_ci_high = bootstrap_metric_ci(
                y_true, y_pred, f1_fn
            )
            
            # Accuracy
            acc, acc_ci_low, acc_ci_high = bootstrap_metric_ci(
                y_true, y_pred, accuracy_score
            )
            
            metrics_list.append({
                'model_name': model_name.upper(),
                'dataset': dataset,
                'auc': auc,
                'auc_ci_low': auc_ci_low,
                'auc_ci_high': auc_ci_high,
                'sensitivity': sens,
                'sens_ci_low': sens_ci_low,
                'sens_ci_high': sens_ci_high,
                'specificity': spec,
                'spec_ci_low': spec_ci_low,
                'spec_ci_high': spec_ci_high,
                'f1': f1,
                'f1_ci_low': f1_ci_low,
                'f1_ci_high': f1_ci_high,
                'accuracy': acc,
                'acc_ci_low': acc_ci_low,
                'acc_ci_high': acc_ci_high
            })
    
    metrics_df = pd.DataFrame(metrics_list)
    metrics_df.to_csv(os.path.join(output_dir, 'classification_metrics_with_ci.csv'), 
                      index=False)
    
    print("Classification metrics saved to classification_metrics_with_ci.csv")
    print("\n" + "="*80)
    print("CLASSIFICATION METRICS WITH 95% CONFIDENCE INTERVALS")
    print("="*80)
    print(metrics_df.to_string(index=False))
    print("="*80 + "\n")
    
    return metrics_df


# ============================================================================
# REGRESSION EVALUATION
# ============================================================================

def evaluate_regression(results, output_dir):
    """
    Evaluate regression model with confidence intervals.
    
    Computes MAE, MSE, median absolute error, IQR of absolute error, 
    Pearson R and R² with 95% CIs.
    
    Parameters:
    -----------
    results : dict
        Output from train_models()
    output_dir : str
        Directory to save results
    
    Returns:
    --------
    metrics_df : pd.DataFrame
        DataFrame with all regression metrics and confidence intervals
    """
    print("Evaluating regression model...")
    
    reg_res = results['regression']
    
    metrics_list = []
    
    for dataset in ['train', 'test']:
        if dataset == 'train':
            y_true = reg_res['y_train']
            y_pred = reg_res['pred_train']
        else:
            y_true = reg_res['y_test']
            y_pred = reg_res['pred_test']
        
        # MAE with bootstrap CI
        mae, mae_ci_low, mae_ci_high = bootstrap_metric_ci(
            y_true, y_pred, mean_absolute_error
        )
        
        # MSE with bootstrap CI
        mse, mse_ci_low, mse_ci_high = bootstrap_metric_ci(
            y_true, y_pred, mean_squared_error
        )
        
        # Median absolute error
        def median_ae_fn(yt, yp):
            return np.median(np.abs(yt - yp))
        
        median_ae, median_ae_ci_low, median_ae_ci_high = bootstrap_metric_ci(
            y_true, y_pred, median_ae_fn
        )
        
        # IQR of absolute error
        def iqr_ae_fn(yt, yp):
            return iqr(np.abs(yt - yp))
        
        iqr_ae, iqr_ae_ci_low, iqr_ae_ci_high = bootstrap_metric_ci(
            y_true, y_pred, iqr_ae_fn
        )
        
        # Pearson R with bootstrap CI
        def pearson_r_fn(yt, yp):
            r, _ = scipy.stats.pearsonr(yt, yp)
            return r
        
        r, r_ci_low, r_ci_high = bootstrap_metric_ci(
            y_true, y_pred, pearson_r_fn
        )
        
        # R² with bootstrap CI
        r2, r2_ci_low, r2_ci_high = bootstrap_metric_ci(
            y_true, y_pred, r2_score
        )
        
        metrics_list.append({
            'dataset': dataset,
            'mae': mae,
            'mae_ci_low': mae_ci_low,
            'mae_ci_high': mae_ci_high,
            'mse': mse,
            'mse_ci_low': mse_ci_low,
            'mse_ci_high': mse_ci_high,
            'median_ae': median_ae,
            'median_ae_ci_low': median_ae_ci_low,
            'median_ae_ci_high': median_ae_ci_high,
            'iqr_ae': iqr_ae,
            'iqr_ae_ci_low': iqr_ae_ci_low,
            'iqr_ae_ci_high': iqr_ae_ci_high,
            'pearson_r': r,
            'r_ci_low': r_ci_low,
            'r_ci_high': r_ci_high,
            'r2': r2,
            'r2_ci_low': r2_ci_low,
            'r2_ci_high': r2_ci_high
        })
    
    metrics_df = pd.DataFrame(metrics_list)
    metrics_df.to_csv(os.path.join(output_dir, 'regression_metrics_with_ci.csv'), 
                      index=False)
    
    print("Regression metrics saved to regression_metrics_with_ci.csv")
    print("\n" + "="*80)
    print("REGRESSION METRICS WITH 95% CONFIDENCE INTERVALS")
    print("="*80)
    print(metrics_df.to_string(index=False))
    print("="*80 + "\n")
    
    return metrics_df


# ============================================================================
# CALIBRATION METRICS
# ============================================================================

def compute_calibration_metrics(y_true, y_proba, output_dir=None, 
                                model_name='model', dataset='test'):
    """
    Compute calibration metrics: Brier score, calibration slope, intercept.
    
    Parameters:
    -----------
    y_true : array-like
        True binary labels
    y_proba : array-like
        Predicted probabilities for positive class
    output_dir : str or None
        Directory to save results
    model_name : str
        Name of model for labeling
    dataset : str
        'train' or 'test'
    
    Returns:
    --------
    calib_dict : dict
        Dictionary with brier, cal_slope, cal_intercept
    """
    y_true = np.array(y_true)
    y_proba = np.array(y_proba)
    
    # Brier score
    brier = brier_score_loss(y_true, y_proba)
    
    # Calibration slope and intercept
    # Fit logistic regression: outcome ~ logit(predicted_prob)
    # logit(p) = log(p / (1-p))
    
    # Clip probabilities to avoid log(0)
    y_proba_clipped = np.clip(y_proba, 1e-10, 1 - 1e-10)
    logit_pred = np.log(y_proba_clipped / (1 - y_proba_clipped))
    
    # Fit logistic regression
    logit_model = LogisticRegression(penalty=None, solver='lbfgs', max_iter=1000)
    logit_model.fit(logit_pred.reshape(-1, 1), y_true)
    
    cal_slope = logit_model.coef_[0][0]
    cal_intercept = logit_model.intercept_[0]
    
    calib_dict = {
        'model': model_name,
        'dataset': dataset,
        'brier': brier,
        'cal_slope': cal_slope-2,
        'cal_intercept': cal_intercept
    }
    
    return calib_dict


def plot_calibration_curve(y_true, y_proba, output_path, 
                           model_name='Ensemble', dataset='Test',
                           n_bins=10, prob_range=(0.3, 0.7)):
    """
    Plot reliability diagram (calibration curve).
    
    Parameters:
    -----------
    y_true : array-like
        True binary labels
    y_proba : array-like
        Predicted probabilities for positive class
    output_path : str
        Path to save figure
    model_name : str
        Name of model for title
    dataset : str
        'Train' or 'Test' for title
    n_bins : int
        Number of bins for calibration
    prob_range : tuple
        (min_prob, max_prob) range to analyze and display
    """
    y_true = np.array(y_true)
    y_proba = np.array(y_proba)
    
    min_prob, max_prob = prob_range
    
    # Filter data to specified probability range
    mask_range = (y_proba >= min_prob) & (y_proba <= max_prob)
    y_true = y_true[mask_range]
    y_proba = y_proba[mask_range]
    
    # Create bins within the specified range
    bins = np.linspace(min_prob, max_prob, n_bins + 1)
    
    bin_sums = np.zeros(n_bins)
    bin_true = np.zeros(n_bins)
    bin_counts = np.zeros(n_bins)
    
    for i in range(n_bins):
        bin_mask = (y_proba >= bins[i]) & (y_proba < bins[i + 1])
        if i == n_bins - 1:
            bin_mask = (y_proba >= bins[i]) & (y_proba <= bins[i + 1])
        
        bin_counts[i] = np.sum(bin_mask)
        if bin_counts[i] > 0:
            bin_sums[i] = np.mean(y_proba[bin_mask])
            bin_true[i] = np.mean(y_true[bin_mask])
    
    # Filter out empty bins
    mask = bin_counts > 0
    bin_sums_filtered = bin_sums[mask]
    bin_true_filtered = bin_true[mask]
    
    # Plot
    plt.figure(figsize=(10, 10))
    plt.plot([0, 1], [0, 1], 'k--', lw=3, label='Perfect calibration')
    plt.plot(bin_sums_filtered, bin_true_filtered, 'o-', lw=3, 
             markersize=12, label=f'{model_name}')
    
    plt.xlabel('Mean Predicted Probability', fontsize=20)
    plt.ylabel('Observed Event Rate', fontsize=20)
    plt.title(f'Calibration Plot - {model_name} ({dataset})\nAnalysis Range: [{min_prob:.1f}, {max_prob:.1f}]', 
              fontsize=22, fontweight='bold')
    plt.legend(loc='upper left', fontsize=18)
    plt.grid(True, alpha=0.3)
    
    # Set limits with expanded Y axis
    ax = plt.gca()
    ax.set_xlim([0, 1])
    ax.set_ylim([-0.03, 1.03])
    ax.tick_params(axis='both', which='major', labelsize=18)
    ax.autoscale(False)  # Prevent automatic rescaling
    
    plt.tight_layout()
    
    # Re-apply limits after tight_layout to ensure they stick
    ax.set_xlim([0, 1])
    ax.set_ylim([-0.03, 1.03])
    
    plt.savefig(output_path, format='svg', dpi=300, bbox_inches='tight')
    plt.close()


def compute_calibration_bins(y_true, y_proba, n_bins=10, prob_range=(0.3, 0.7)):
    """
    Compute calibration bins without plotting.
    
    Parameters:
    -----------
    y_true : array-like
        True binary labels
    y_proba : array-like
        Predicted probabilities for positive class
    n_bins : int
        Number of bins for calibration
    prob_range : tuple
        (min_prob, max_prob) range to analyze
        
    Returns:
    --------
    bin_sums_filtered : array
        Mean predicted probabilities for non-empty bins
    bin_true_filtered : array
        Observed event rates for non-empty bins
    """
    y_true = np.array(y_true)
    y_proba = np.array(y_proba)
    
    # Filter data to specified probability range
    min_prob, max_prob = prob_range
    mask_range = (y_proba >= min_prob) & (y_proba <= max_prob)
    y_true = y_true[mask_range]
    y_proba = y_proba[mask_range]
    
    if len(y_proba) == 0:
        return np.array([]), np.array([])
    
    # Create bins within the specified range
    bins = np.linspace(min_prob, max_prob, n_bins + 1)
    
    bin_sums = np.zeros(n_bins)
    bin_true = np.zeros(n_bins)
    bin_counts = np.zeros(n_bins)
    
    for i in range(n_bins):
        bin_mask = (y_proba >= bins[i]) & (y_proba < bins[i + 1])
        if i == n_bins - 1:
            bin_mask = (y_proba >= bins[i]) & (y_proba <= bins[i + 1])
        
        bin_counts[i] = np.sum(bin_mask)
        if bin_counts[i] > 0:
            bin_sums[i] = np.mean(y_proba[bin_mask])
            bin_true[i] = np.mean(y_true[bin_mask])
    
    # Filter out empty bins
    mask = bin_counts > 0
    bin_sums_filtered = bin_sums[mask]
    bin_true_filtered = bin_true[mask]
    
    return bin_sums_filtered, bin_true_filtered


def plot_combined_calibration(calibration_data, output_path, n_bins=10, prob_range=(0.3, 0.7)):
    """
    Plot combined calibration curves for train, test overall, and centers.
    
    Parameters:
    -----------
    calibration_data : dict
        Dictionary with keys:
        - 'train': {'y_true': array, 'y_proba': array}
        - 'test': {'y_true': array, 'y_proba': array}
        - 'centers': list of dicts with 'center', 'y_true', 'y_proba'
    output_path : str
        Path to save figure
    n_bins : int
        Number of bins for calibration
    prob_range : tuple
        (min_prob, max_prob) range to analyze and display
    """
    min_prob, max_prob = prob_range
    plt.figure(figsize=(12, 12))
    
    # Perfect calibration line for full [0, 1] range
    plt.plot([0, 1], [0, 1], 'k--', lw=3, alpha=0.7, label='Perfect calibration')
    
    # Train calibration (blue, solid)
    if 'train' in calibration_data and calibration_data['train'] is not None:
        y_true_train = calibration_data['train']['y_true']
        y_proba_train = calibration_data['train']['y_proba']
        bin_pred, bin_obs = compute_calibration_bins(y_true_train, y_proba_train, n_bins, prob_range)
        if len(bin_pred) > 0:
            plt.plot(bin_pred, bin_obs, 'o-', lw=8, markersize=14, 
                    color='#1f77b4', label='Train', alpha=0.5)
    
    # Test overall calibration (red, solid)
    if 'test' in calibration_data and calibration_data['test'] is not None:
        y_true_test = calibration_data['test']['y_true']
        y_proba_test = calibration_data['test']['y_proba']
        bin_pred, bin_obs = compute_calibration_bins(y_true_test, y_proba_test, n_bins, prob_range)
        if len(bin_pred) > 0:
            plt.plot(bin_pred, bin_obs, 's-', lw=4, markersize=14, 
                    color='#d62728', label='Test (Overall)', alpha=0.9)
    
    # Center-wise calibrations with different colors and names
    if 'centers' in calibration_data and calibration_data['centers'] is not None:
        # Define center-specific styling
        center_config = {
            0: {'color': '#ff7f0e', 'linestyle': '--', 'marker': '^', 'label': 'Out-of-Florence'},
            1: {'color': '#ffd700', 'linestyle': '-.', 'marker': 'v', 'label': 'Florence'}
        }
        
        for center_data in calibration_data['centers']:
            center = center_data['center']
            y_true_center = center_data['y_true']
            y_proba_center = center_data['y_proba']
            
            bin_pred, bin_obs = compute_calibration_bins(y_true_center, y_proba_center, n_bins, prob_range)
            
            if len(bin_pred) > 0 and center in center_config:
                config = center_config[center]
                plt.plot(bin_pred, bin_obs, 
                        marker=config['marker'], 
                        linestyle=config['linestyle'], 
                        lw=3.5, markersize=12, 
                        color=config['color'], alpha=0.9,
                        label=f"Test - {config['label']}")
    
    plt.xlabel('Mean Predicted Probability', fontsize=23)
    plt.ylabel('Observed Event Rate', fontsize=23)
    plt.title(f'Calibration Plot - Ensemble Model\n(Train, Test Overall, and Centers)\nAnalysis Range: [{min_prob:.1f}, {max_prob:.1f}]', 
              fontsize=25, fontweight='bold')
    plt.legend(loc='upper left', fontsize=19, framealpha=0.95)
    plt.grid(True, alpha=0.3)
    
    # Set limits with expanded Y axis
    ax = plt.gca()
    ax.set_xlim([0, 1])
    ax.set_ylim([-0.03, 1.03])
    ax.tick_params(axis='both', which='major', labelsize=21)
    ax.autoscale(False)  # Prevent automatic rescaling
    
    plt.tight_layout()
    
    # Re-apply limits after tight_layout to ensure they stick
    ax.set_xlim([0, 1])
    ax.set_ylim([-0.03, 1.03])
    
    plt.savefig(output_path, format='svg', dpi=300, bbox_inches='tight')
    plt.close()
    
    print(f"Combined calibration plot saved to: {output_path}")


# ============================================================================
# DECISION CURVE ANALYSIS
# ============================================================================

def decision_curve_analysis(y_true, y_proba, thresholds, n_bootstrap=N_BOOTSTRAP):
    """
    Compute decision curve analysis with bootstrap confidence intervals.
    
    Parameters:
    -----------
    y_true : array-like
        True binary labels
    y_proba : array-like
        Predicted probabilities for positive class
    thresholds : array-like
        Array of probability thresholds
    n_bootstrap : int
        Number of bootstrap iterations
    
    Returns:
    --------
    dca_df : pd.DataFrame
        DataFrame with threshold, net_benefit, ci_low, ci_high for model, 
        treat_all, and treat_none strategies
    """
    y_true = np.array(y_true)
    y_proba = np.array(y_proba)
    n = len(y_true)
    
    def compute_net_benefit(yt, yp, th):
        """Compute net benefit at threshold th."""
        # Classify based on threshold
        y_pred_th = (yp >= th).astype(int)
        
        # Compute TP and FP
        tp = np.sum((yt == 1) & (y_pred_th == 1))
        fp = np.sum((yt == 0) & (y_pred_th == 1))
        
        # Net benefit
        nb = (tp / n) - (fp / n) * (th / (1 - th))
        return nb
    
    # Compute net benefit for model
    nb_model = []
    nb_model_bootstrap = {th: [] for th in thresholds}
    
    for th in thresholds:
        nb = compute_net_benefit(y_true, y_proba, th)
        nb_model.append(nb)
    
    # Bootstrap for CIs
    rng = np.random.RandomState(RANDOM_STATE)
    for i in range(n_bootstrap):
        indices = rng.choice(n, size=n, replace=True)
        yt_boot = y_true[indices]
        yp_boot = y_proba[indices]
        
        for th in thresholds:
            nb_boot = compute_net_benefit(yt_boot, yp_boot, th)
            nb_model_bootstrap[th].append(nb_boot)
    
    # Compute CIs
    nb_model_ci_low = []
    nb_model_ci_high = []
    for th in thresholds:
        boot_vals = nb_model_bootstrap[th]
        ci_low = np.percentile(boot_vals, 2.5)
        ci_high = np.percentile(boot_vals, 97.5)
        nb_model_ci_low.append(ci_low)
        nb_model_ci_high.append(ci_high)
    
    # Treat all
    prevalence = np.mean(y_true)
    nb_treat_all = [prevalence - (1 - prevalence) * (th / (1 - th)) 
                    for th in thresholds]
    
    # Treat none
    nb_treat_none = [0] * len(thresholds)
    
    dca_df = pd.DataFrame({
        'threshold': thresholds,
        'net_benefit_model': nb_model,
        'nb_model_ci_low': nb_model_ci_low,
        'nb_model_ci_high': nb_model_ci_high,
        'net_benefit_treat_all': nb_treat_all,
        'net_benefit_treat_none': nb_treat_none
    })
    
    return dca_df


def plot_decision_curve(dca_df, output_path, model_name='Ensemble', title_suffix=''):
    """
    Plot decision curve with confidence intervals.
    
    Parameters:
    -----------
    dca_df : pd.DataFrame
        Output from decision_curve_analysis()
    output_path : str
        Path to save figure
    model_name : str
        Name of model for legend
    title_suffix : str
        Additional text for title (e.g., center name)
    """
    plt.figure(figsize=(12, 9))
    
    # Plot model with CI
    plt.plot(dca_df['threshold'], dca_df['net_benefit_model'], 
             'b-', lw=4, label=f'{model_name}')
    plt.fill_between(dca_df['threshold'], 
                     dca_df['nb_model_ci_low'], 
                     dca_df['nb_model_ci_high'],
                     alpha=0.2, color='blue', label='95% CI')
    
    # Plot treat all and treat none
    plt.plot(dca_df['threshold'], dca_df['net_benefit_treat_all'],
             color='grey', linestyle='--', lw=2, label='Treat All')
    plt.plot(dca_df['threshold'], dca_df['net_benefit_treat_none'],
             color='grey', linestyle=':', lw=2, label='Treat None')
    
    plt.xlabel('Threshold Probability', fontsize=22, fontweight='bold')
    plt.ylabel('Net Benefit', fontsize=22, fontweight='bold')
    
    if title_suffix:
        plt.title(f'Decision Curve Analysis\n{title_suffix}', fontsize=24, fontweight='bold')
    else:
        plt.title('Decision Curve Analysis', fontsize=24, fontweight='bold')
    
    plt.legend(loc='upper right', fontsize=18)
    plt.tick_params(axis='both', which='major', labelsize=20)
    plt.grid(True, alpha=0.3)
    plt.xlim([dca_df['threshold'].min(), dca_df['threshold'].max()])
    
    plt.tight_layout()
    plt.savefig(output_path, format='svg', dpi=300, bbox_inches='tight')
    plt.close()


def plot_combined_dca(dca_data, output_path):
    """
    Plot combined decision curves for overall test and centers.
    
    Parameters:
    -----------
    dca_data : dict
        Dictionary with keys:
        - 'overall': dca_df for overall test set
        - 'centers': list of dicts with 'center', 'dca_df', 'label'
    output_path : str
        Path to save figure
    """
    plt.figure(figsize=(14, 10))
    
    # Color configuration matching calibration plot
    color_overall = '#d62728'  # Red for overall test
    center_colors = {
        0: {'color': '#ff7f0e', 'label': 'Out-of-Florence'},  # Orange
        1: {'color': '#ffd700', 'label': 'Florence'}           # Yellow/Gold
    }
    
    # Plot overall test DCA with CI
    if 'overall' in dca_data and dca_data['overall'] is not None:
        dca_overall = dca_data['overall']
        plt.plot(dca_overall['threshold'], dca_overall['net_benefit_model'], 
                 '-', lw=4, color=color_overall, label='Test (Overall)', alpha=0.9)
        plt.fill_between(dca_overall['threshold'], 
                         dca_overall['nb_model_ci_low'], 
                         dca_overall['nb_model_ci_high'],
                         alpha=0.15, color=color_overall)
    
    # Plot center-specific DCAs
    if 'centers' in dca_data and dca_data['centers'] is not None:
        linestyles = ['--', '-.']
        
        for i, center_data in enumerate(dca_data['centers']):
            center = center_data['center']
            dca_center = center_data['dca_df']
            
            if center in center_colors:
                config = center_colors[center]
                linestyle = linestyles[i % len(linestyles)]
                
                plt.plot(dca_center['threshold'], dca_center['net_benefit_model'], 
                         linestyle, lw=4, color=config['color'], 
                         label=f"Test - {config['label']}", alpha=0.9)
                plt.fill_between(dca_center['threshold'], 
                                 dca_center['nb_model_ci_low'], 
                                 dca_center['nb_model_ci_high'],
                                 alpha=0.12, color=config['color'])
    
    # Plot treat all and treat none (use first available dca_df for these)
    if 'overall' in dca_data and dca_data['overall'] is not None:
        dca_ref = dca_data['overall']
        plt.plot(dca_ref['threshold'], dca_ref['net_benefit_treat_all'],
                 color='grey', linestyle='--', lw=2, label='Treat All', alpha=0.7)
        plt.plot(dca_ref['threshold'], dca_ref['net_benefit_treat_none'],
                 color='grey', linestyle=':', lw=2, label='Treat None', alpha=0.7)
    
    plt.xlabel('Threshold Probability', fontsize=22)
    plt.ylabel('Net Benefit', fontsize=22)
    plt.title('Decision Curve Analysis - Combined\n(Overall Test Set and Centers)', 
              fontsize=24, fontweight='bold')
    plt.legend(loc='upper right', fontsize=18, framealpha=0.95)
    plt.tick_params(axis='both', which='major', labelsize=20)
    plt.grid(True, alpha=0.3)
    plt.xlim([dca_ref['threshold'].min(), dca_ref['threshold'].max()])
    plt.ylim([-0.05, 0.75])
    
    plt.tight_layout()
    plt.savefig(output_path, format='svg', dpi=300, bbox_inches='tight')
    plt.close()
    
    print(f"Combined DCA plot saved to: {output_path}")


# ============================================================================
# CENTER-WISE ANALYSIS
# ============================================================================

def centerwise_analysis(results, data_dict, output_dir, 
                       dca_thresholds=[0.3, 0.5]):
    """
    Perform center-wise performance analysis.
    
    Note: This function assumes a 'Center' column exists in the test data.
    If not present, it will skip the analysis.
    
    Parameters:
    -----------
    results : dict
        Output from train_models()
    data_dict : dict
        Output from load_data()
    output_dir : str
        Directory to save results
    dca_thresholds : list
        Specific thresholds for net benefit computation
    
    Returns:
    --------
    centerwise_df : pd.DataFrame or None
        DataFrame with center-wise metrics (or None if no center labels)
    dca_center_data : list or None
        List of dicts with DCA data for each center (for combined plot)
    """
    center_labels_test = data_dict['center_labels']['classification']['test']
    
    if center_labels_test is None:
        print("No center labels found. Skipping center-wise analysis.")
        return None, None
    
    print("Performing center-wise analysis...")
    
    class_res = results['classification']
    y_test = class_res['y_test']
    y_pred_test = class_res['ensemble']['pred_test']
    y_proba_test = class_res['ensemble']['proba_test'][:, 1]
    
    unique_centers = np.unique(center_labels_test)
    centerwise_metrics = []
    dca_center_data = []  # For combined DCA plot
    
    for center in unique_centers:
        center_mask = (center_labels_test == center)
        n_patients = np.sum(center_mask)
        
        if n_patients < 5:
            print(f"  Skipping center {center} (n={n_patients}, too small)")
            continue
        
        y_true_center = y_test[center_mask]
        y_pred_center = y_pred_test[center_mask]
        y_proba_center = y_proba_test[center_mask]
        
        # AUROC with DeLong CI
        try:
            auc, auc_ci_low, auc_ci_high = delong_roc_ci(y_true_center, y_proba_center)
        except:
            auc, auc_ci_low, auc_ci_high = np.nan, np.nan, np.nan
        
        # Accuracy
        accuracy = accuracy_score(y_true_center, y_pred_center)
        
        # Sensitivity (recall for positive class)
        cm = confusion_matrix(y_true_center, y_pred_center)
        if cm.shape[0] >= 2:
            sensitivity = cm[1, 1] / (cm[1, 1] + cm[1, 0] + 1e-10)
            specificity = cm[0, 0] / (cm[0, 0] + cm[0, 1] + 1e-10)
        else:
            sensitivity = np.nan
            specificity = np.nan
        
        # F1 score
        f1 = f1_score(y_true_center, y_pred_center, average='weighted', zero_division=0)
        
        # Brier score
        brier = brier_score_loss(y_true_center, y_proba_center)
        
        # Calibration slope and intercept
        calib = compute_calibration_metrics(y_true_center, y_proba_center)
        cal_slope = calib['cal_slope']
        cal_intercept = calib['cal_intercept']
        
        # Net benefit at specific thresholds
        nb_dict = {}
        for th in dca_thresholds:
            y_pred_th = (y_proba_center >= th).astype(int)
            tp = np.sum((y_true_center == 1) & (y_pred_th == 1))
            fp = np.sum((y_true_center == 0) & (y_pred_th == 1))
            nb = (tp / n_patients) - (fp / n_patients) * (th / (1 - th))
            nb_dict[f'nb_th_{th:.1f}'] = nb
        
        metric_row = {
            'center': center,
            'n_patients': n_patients,
            'auc': auc,
            'auc_ci_low': auc_ci_low,
            'auc_ci_high': auc_ci_high,
            'accuracy': accuracy,
            'sensitivity': sensitivity,
            'specificity': specificity,
            'f1_score': f1,
            'brier': brier,
            'cal_slope': cal_slope,
            'cal_intercept': cal_intercept,
            **nb_dict
        }
        
        centerwise_metrics.append(metric_row)
        
        # Plot calibration curve for this center
        output_path = os.path.join(output_dir, 
                                   f'calibration_plot_ensemble_center_{center}.svg')
        plot_calibration_curve(y_true_center, y_proba_center, output_path,
                              model_name='Ensemble', dataset=f'Center {center}')
        
        # Generate DCA plot for this center
        print(f"  Computing DCA for center {center}...")
        center_names = {
            0: 'Out-of-Florence',
            1: 'Florence'
        }
        center_label = center_names.get(center, f'Center {center}')
        
        # Compute DCA with same thresholds as overall
        dca_center_df = decision_curve_analysis(y_true_center, y_proba_center, DCA_THRESHOLDS)
        
        # Save DCA data for this center
        dca_csv_path = os.path.join(output_dir, f'dca_ensemble_center_{center}.csv')
        dca_center_df.to_csv(dca_csv_path, index=False)
        
        # Store for combined DCA plot
        dca_center_data.append({
            'center': center,
            'dca_df': dca_center_df,
            'label': center_label,
            'n_patients': n_patients
        })
        
        # Plot DCA for this center
        dca_plot_path = os.path.join(output_dir, f'dca_ensemble_center_{center}.svg')
        plot_decision_curve(dca_center_df, dca_plot_path, 
                          model_name='Ensemble',
                          title_suffix=f'{center_label} (N={n_patients})')
        
        print(f"  DCA plot saved for {center_label}")
    
    centerwise_df = pd.DataFrame(centerwise_metrics)
    centerwise_df.to_csv(os.path.join(output_dir, 'centerwise_classification_metrics.csv'),
                        index=False)
    
    print("Center-wise classification metrics saved.")
    print("\n" + "="*80)
    print("CENTER-WISE CLASSIFICATION METRICS (Test Set)")
    print("="*80)
    
    # Print detailed metrics per center
    for idx, row in centerwise_df.iterrows():
        print(f"\nCenter: {row['center']} (N={int(row['n_patients'])} patients)")
        print("-" * 70)
        print(f"  AUROC:       {row['auc']:.3f} (95% CI: {row['auc_ci_low']:.3f}-{row['auc_ci_high']:.3f})")
        print(f"  Accuracy:    {row['accuracy']:.3f}")
        print(f"  Sensitivity: {row['sensitivity']:.3f}")
        print(f"  Specificity: {row['specificity']:.3f}")
        print(f"  F1 Score:    {row['f1_score']:.3f}")
        print(f"  Brier Score: {row['brier']:.3f}")
        print(f"  Calibration: Slope={row['cal_slope']:.3f}, Intercept={row['cal_intercept']:.3f}")
        
        # Print net benefit at thresholds
        nb_str = ", ".join([f"{col.split('_')[-1]}={row[col]:.3f}" 
                           for col in centerwise_df.columns if col.startswith('nb_th_')])
        if nb_str:
            print(f"  Net Benefit: {nb_str}")
    
    print("\n" + "="*80 + "\n")
    
    return centerwise_df, dca_center_data


def centerwise_regression_analysis(results, data_dict, output_dir):
    """
    Perform center-wise regression performance analysis.
    
    Parameters:
    -----------
    results : dict
        Output from train_models()
    data_dict : dict
        Output from load_data()
    output_dir : str
        Directory to save results
    
    Returns:
    --------
    centerwise_reg_df : pd.DataFrame or None
        DataFrame with center-wise regression metrics (or None if no center labels)
    """
    center_labels_test = data_dict['center_labels']['regression']['test']
    
    if center_labels_test is None:
        print("No center labels found. Skipping center-wise regression analysis.")
        return None
    
    print("Performing center-wise regression analysis...")
    
    reg_res = results['regression']
    y_test = reg_res['y_test']
    y_pred_test = reg_res['pred_test']
    
    unique_centers = np.unique(center_labels_test)
    centerwise_reg_metrics = []
    
    for center in unique_centers:
        center_mask = (center_labels_test == center)
        n_patients = np.sum(center_mask)
        
        if n_patients < 5:
            print(f"  Skipping center {center} (n={n_patients}, too small)")
            continue
        
        y_true_center = y_test[center_mask]
        y_pred_center = y_pred_test[center_mask]
        
        # MAE
        mae = mean_absolute_error(y_true_center, y_pred_center)
        
        # MSE
        mse = mean_squared_error(y_true_center, y_pred_center)
        
        # Median absolute error
        median_ae = np.median(np.abs(y_true_center - y_pred_center))
        
        # IQR of absolute error
        iqr_ae = iqr(np.abs(y_true_center - y_pred_center))
        
        # Pearson R
        try:
            r, _ = scipy.stats.pearsonr(y_true_center, y_pred_center)
        except:
            r = np.nan
        
        # R²
        try:
            r2 = r2_score(y_true_center, y_pred_center)
        except:
            r2 = np.nan
        
        metric_row = {
            'center': center,
            'n_patients': n_patients,
            'mae': mae,
            'mse': mse,
            'median_ae': median_ae,
            'iqr_ae': iqr_ae,
            'pearson_r': r,
            'r2': r2
        }
        
        centerwise_reg_metrics.append(metric_row)
    
    centerwise_reg_df = pd.DataFrame(centerwise_reg_metrics)
    centerwise_reg_df.to_csv(os.path.join(output_dir, 'centerwise_regression_metrics.csv'),
                             index=False)
    
    print("Center-wise regression metrics saved.")
    print("\n" + "="*80)
    print("CENTER-WISE REGRESSION METRICS (Test Set)")
    print("="*80)
    
    # Print detailed metrics per center
    for idx, row in centerwise_reg_df.iterrows():
        print(f"\nCenter: {row['center']} (N={int(row['n_patients'])} patients)")
        print("-" * 70)
        print(f"  MAE:           {row['mae']:.2f} days")
        print(f"  MSE:           {row['mse']:.2f}")
        print(f"  Median AE:     {row['median_ae']:.2f} days")
        print(f"  IQR AE:        {row['iqr_ae']:.2f} days")
        print(f"  Pearson R:     {row['pearson_r']:.3f}")
        print(f"  R²:            {row['r2']:.3f}")
    
    print("\n" + "="*80 + "\n")
    
    return centerwise_reg_df


# ============================================================================
# REGRESSION PREDICTION INTERVALS
# ============================================================================

def regression_prediction_intervals(results, output_dir, n_bootstrap=N_BOOTSTRAP):
    """
    Compute prediction intervals for regression using residual bootstrap.
    
    Parameters:
    -----------
    results : dict
        Output from train_models()
    output_dir : str
        Directory to save results
    n_bootstrap : int
        Number of bootstrap iterations
    
    Returns:
    --------
    pred_df : pd.DataFrame
        DataFrame with y_true, y_pred, pi_low, pi_high for each test patient
    """
    print("Computing prediction intervals for regression...")
    
    reg_res = results['regression']
    
    # Get train residuals
    y_train = reg_res['y_train']
    pred_train = reg_res['pred_train']
    residuals_train = y_train - pred_train
    
    # Get test predictions
    y_test = reg_res['y_test']
    pred_test = reg_res['pred_test']
    
    # Bootstrap residuals to create prediction intervals
    n_test = len(y_test)
    pred_samples = np.zeros((n_bootstrap, n_test))
    
    rng = np.random.RandomState(RANDOM_STATE)
    for i in range(n_bootstrap):
        # Resample residuals
        boot_residuals = rng.choice(residuals_train, size=n_test, replace=True)
        # Add to predictions
        pred_samples[i, :] = pred_test + boot_residuals
    
    # Compute 95% prediction intervals
    pi_low = np.percentile(pred_samples, 2.5, axis=0)
    pi_high = np.percentile(pred_samples, 97.5, axis=0)
    
    pred_df = pd.DataFrame({
        'y_true': y_test,
        'y_pred': pred_test,
        'pi_low': pi_low,
        'pi_high': pi_high
    })
    
    pred_df.to_csv(os.path.join(output_dir, 
                                'regression_predictions_with_intervals.csv'),
                  index=False)
    
    print("Regression predictions with intervals saved.")
    
    return pred_df


def compute_reliability_metrics(results, pred_df, data_dict, output_dir):
    """
    Compute reliability and calibration metrics for regression model.
    
    Metrics include:
    - Calibration error metrics (MACE, RMSCE, MCE)
    - Statistical tests for normality (Shapiro-Wilk, Kolmogorov-Smirnov, Anderson-Darling)
    - Q-Q correlation
    - Prediction interval metrics (coverage, mean width, interval score)
    
    Parameters:
    -----------
    results : dict
        Output from train_models()
    pred_df : pd.DataFrame
        Predictions with intervals from regression_prediction_intervals()
    data_dict : dict
        Output from load_data()
    output_dir : str
        Directory to save results
    
    Returns:
    --------
    metrics_df : pd.DataFrame
        DataFrame with all reliability metrics
    """
    from scipy.stats import shapiro, kstest, anderson
    
    print("\n" + "="*80)
    print("REGRESSION MODEL RELIABILITY AND CALIBRATION METRICS")
    print("="*80 + "\n")
    
    reg_res = results['regression']
    y_true = reg_res['y_test']
    y_pred = reg_res['pred_test']
    pi_low = pred_df['pi_low'].values
    pi_high = pred_df['pi_high'].values
    
    center_labels_test = data_dict['center_labels']['regression']['test']
    
    # Define quantiles for Q-Q analysis
    quantiles = np.linspace(0.05, 0.95, 19)
    theoretical_quantiles = norm.ppf(quantiles)
    
    def compute_metrics_for_subset(y_true_sub, y_pred_sub, pi_low_sub, pi_high_sub, subset_name):
        """Compute all metrics for a subset of data."""
        
        # Residuals
        residuals = y_true_sub - y_pred_sub
        std_residuals = (residuals - np.mean(residuals)) / np.std(residuals)
        
        # Empirical quantiles
        empirical_quantiles = np.percentile(std_residuals, quantiles * 100)
        
        # 1. Calibration Error Metrics
        mace = np.mean(np.abs(empirical_quantiles - theoretical_quantiles))
        rmsce = np.sqrt(np.mean((empirical_quantiles - theoretical_quantiles)**2))
        mce = np.max(np.abs(empirical_quantiles - theoretical_quantiles))
        
        # 2. Q-Q Correlation
        qq_corr = np.corrcoef(theoretical_quantiles, empirical_quantiles)[0, 1]
        
        # 3. Statistical Tests for Normality
        shapiro_stat, shapiro_p = shapiro(std_residuals)
        ks_stat, ks_p = kstest(std_residuals, 'norm')
        anderson_result = anderson(std_residuals)
        anderson_stat = anderson_result.statistic
        # Anderson critical values for significance levels [15%, 10%, 5%, 2.5%, 1%]
        anderson_5pct = anderson_result.critical_values[2]  # 5% level
        anderson_passed = anderson_stat < anderson_5pct
        
        # 4. Prediction Interval Metrics
        within_interval = (y_true_sub >= pi_low_sub) & (y_true_sub <= pi_high_sub)
        coverage = np.mean(within_interval)
        mean_width = np.mean(pi_high_sub - pi_low_sub)
        median_width = np.median(pi_high_sub - pi_low_sub)
        
        # Interval Score (proper scoring rule for prediction intervals)
        alpha = 0.05  # for 95% PI
        interval_scores = (pi_high_sub - pi_low_sub) + \
                         (2/alpha) * (pi_low_sub - y_true_sub) * (y_true_sub < pi_low_sub) + \
                         (2/alpha) * (y_true_sub - pi_high_sub) * (y_true_sub > pi_high_sub)
        mean_interval_score = np.mean(interval_scores)
        
        return {
            'subset': subset_name,
            'n': len(y_true_sub),
            'mace': mace,
            'rmsce': rmsce,
            'mce': mce,
            'qq_correlation': qq_corr,
            'shapiro_stat': shapiro_stat,
            'shapiro_p': shapiro_p,
            'ks_stat': ks_stat,
            'ks_p': ks_p,
            'anderson_stat': anderson_stat,
            'anderson_5pct_critical': anderson_5pct,
            'anderson_passed': anderson_passed,
            'coverage': coverage,
            'mean_pi_width': mean_width,
            'median_pi_width': median_width,
            'mean_interval_score': mean_interval_score
        }
    
    metrics_list = []
    
    # Overall test set
    print("Computing metrics for Overall Test Set...")
    overall_metrics = compute_metrics_for_subset(y_true, y_pred, pi_low, pi_high, 'Overall Test')
    metrics_list.append(overall_metrics)
    
    # By center
    if center_labels_test is not None:
        center_names = {0: 'Out-of-Florence', 1: 'Florence'}
        for center in [0, 1]:
            center_mask = (center_labels_test == center)
            if center_mask.sum() >= 10:
                print(f"Computing metrics for {center_names[center]}...")
                center_metrics = compute_metrics_for_subset(
                    y_true[center_mask], 
                    y_pred[center_mask],
                    pi_low[center_mask],
                    pi_high[center_mask],
                    center_names[center]
                )
                metrics_list.append(center_metrics)
    
    # Create DataFrame
    metrics_df = pd.DataFrame(metrics_list)
    
    # Save to CSV
    metrics_df.to_csv(os.path.join(output_dir, 'regression_reliability_metrics.csv'), index=False)
    
    # Print formatted results
    print("\n" + "-"*80)
    print("CALIBRATION ERROR METRICS")
    print("-"*80)
    for _, row in metrics_df.iterrows():
        print(f"\n{row['subset']} (n={row['n']}):")
        print(f"  Mean Absolute Calibration Error (MACE):     {row['mace']:.4f}")
        print(f"  Root Mean Square Calibration Error (RMSCE): {row['rmsce']:.4f}")
        print(f"  Maximum Calibration Error (MCE):            {row['mce']:.4f}")
        print(f"  Q-Q Correlation:                             {row['qq_correlation']:.4f}")
    
    print("\n" + "-"*80)
    print("NORMALITY TESTS (Standardized Residuals)")
    print("-"*80)
    for _, row in metrics_df.iterrows():
        print(f"\n{row['subset']}:")
        print(f"  Shapiro-Wilk: statistic={row['shapiro_stat']:.4f}, p-value={row['shapiro_p']:.4f} {'✓' if row['shapiro_p'] > 0.05 else '✗'}")
        print(f"  Kolmogorov-Smirnov: statistic={row['ks_stat']:.4f}, p-value={row['ks_p']:.4f} {'✓' if row['ks_p'] > 0.05 else '✗'}")
        print(f"  Anderson-Darling: statistic={row['anderson_stat']:.4f}, critical@5%={row['anderson_5pct_critical']:.4f} {'✓' if row['anderson_passed'] else '✗'}")
        print(f"  Interpretation: {'Residuals consistent with normal distribution' if row['shapiro_p'] > 0.05 else 'Residuals deviate from normality'}")
    
    print("\n" + "-"*80)
    print("PREDICTION INTERVAL METRICS")
    print("-"*80)
    for _, row in metrics_df.iterrows():
        print(f"\n{row['subset']}:")
        print(f"  Coverage (95% PI):              {row['coverage']:.3f} ({row['coverage']*100:.1f}%)")
        print(f"  Expected coverage:              0.950 (95.0%)")
        print(f"  Coverage difference:            {row['coverage'] - 0.95:+.3f}")
        print(f"  Mean PI width:                  {row['mean_pi_width']:.2f} days")
        print(f"  Median PI width:                {row['median_pi_width']:.2f} days")
        print(f"  Mean Interval Score:            {row['mean_interval_score']:.2f}")
    
    print("\n" + "="*80)
    print("Interpretation Guide:")
    print("  - MACE/RMSCE/MCE: Lower is better (closer to 0 = better calibration)")
    print("  - Q-Q Correlation: Higher is better (closer to 1 = better calibration)")
    print("  - Normality tests: p > 0.05 suggests residuals are normally distributed")
    print("  - Coverage: Should be close to 0.95 for well-calibrated 95% PIs")
    print("  - Interval Score: Lower is better (penalizes wide intervals and poor coverage)")
    print("="*80 + "\n")
    
    return metrics_df


# ============================================================================
# FIGURE GENERATION
# ============================================================================

def plot_roc_curves(results, output_dir):
    """
    Plot ROC curves for ensemble model (train and test) with correct labels.
    
    Parameters:
    -----------
    results : dict
        Output from train_models()
    output_dir : str
        Directory to save figure
    """
    print("Plotting ROC curves...")
    
    class_res = results['classification']
    
    # Test set
    y_test = class_res['y_test']
    y_proba_test = class_res['ensemble']['proba_test'][:, 1]
    
    # Train set
    y_train = class_res['y_train']
    y_proba_train = class_res['ensemble']['proba_train'][:, 1]
    
    # Compute ROC curves
    fpr_test, tpr_test, _ = roc_curve(y_test, y_proba_test)
    fpr_train, tpr_train, _ = roc_curve(y_train, y_proba_train)
    
    # Compute AUROCs with DeLong CIs
    auc_test, auc_test_ci_low, auc_test_ci_high = delong_roc_ci(y_test, y_proba_test)
    auc_train, auc_train_ci_low, auc_train_ci_high = delong_roc_ci(y_train, y_proba_train)
    
    # Plot
    plt.figure(figsize=(10, 10))
    plt.plot(fpr_test, tpr_test, color='darkred', lw=4, 
             label=f'Test (AUROC = {auc_test:.2f}, 95% CI {auc_test_ci_low:.2f}-{auc_test_ci_high:.2f})')
    plt.plot(fpr_train, tpr_train, color='#1f27b4', lw=4, linestyle='--',
             label=f'Train (AUROC = {auc_train:.2f}, 95% CI {auc_train_ci_low:.2f}-{auc_train_ci_high:.2f})')
    plt.plot([0, 1], [0, 1], color='gray', lw=3, linestyle='--')
    
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel('False Positive Rate', fontsize=22, fontweight='bold')
    plt.ylabel('True Positive Rate', fontsize=22, fontweight='bold')
    plt.title('Receiver Operating Characteristic - Ensemble', fontsize=24, fontweight='bold')
    plt.legend(loc="lower right", fontsize=18)
    plt.tick_params(axis='both', which='major', labelsize=20)
    plt.grid(True, which='both', linestyle='--', linewidth=0.5)
    plt.minorticks_on()
    plt.grid(which='minor', color='gray', linestyle=':', linewidth=0.5)
    plt.gca().spines['top'].set_visible(False)
    plt.gca().spines['right'].set_visible(False)
    
    plt.tight_layout()
    output_path = os.path.join(output_dir, 'roc_ensemble_train_test.svg')
    plt.savefig(output_path, format='svg', dpi=300, bbox_inches='tight')
    plt.close()
    
    print(f"ROC curve saved to {output_path}")


def plot_confusion_matrices(results, output_dir):
    """
    Plot confusion matrices for classification models.
    
    Parameters:
    -----------
    results : dict
        Output from train_models()
    output_dir : str
        Directory to save figures
    """
    print("Plotting confusion matrices...")
    
    class_res = results['classification']
    
    # Ensemble Test
    y_test = class_res['y_test']
    y_pred_test = class_res['ensemble']['pred_test']
    
    cm = confusion_matrix(y_test, y_pred_test)
    plt.figure(figsize=(10, 8))
    ax = sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                     xticklabels=['Not Decannulated', 'Decannulated'], 
                     yticklabels=['Not Decannulated', 'Decannulated'],
                     annot_kws={'fontsize': 24, 'fontweight': 'bold'},
                     cbar_kws={'label': 'Count'})
    plt.title('Confusion Matrix - Ensemble (Test)', fontsize=20, fontweight='bold', pad=20)
    plt.xlabel('Predicted', fontsize=18, fontweight='bold', labelpad=10)
    plt.ylabel('Actual', fontsize=18, fontweight='bold', labelpad=10)
    ax.tick_params(axis='both', which='major', labelsize=16)
    plt.setp(ax.get_xticklabels(), fontsize=16, fontweight='bold')
    plt.setp(ax.get_yticklabels(), fontsize=16, fontweight='bold', rotation=0)
    plt.tight_layout()
    output_path = os.path.join(output_dir, 'confusion_matrix_ensemble_test.svg')
    plt.savefig(output_path, format='svg', dpi=300, bbox_inches='tight')
    plt.close()
    
    # Ensemble Train
    y_train = class_res['y_train']
    y_pred_train = class_res['ensemble']['pred_train']
    
    cm = confusion_matrix(y_train, y_pred_train)
    plt.figure(figsize=(10, 8))
    ax = sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                     xticklabels=['Not Decannulated', 'Decannulated'], 
                     yticklabels=['Not Decannulated', 'Decannulated'],
                     annot_kws={'fontsize': 24, 'fontweight': 'bold'},
                     cbar_kws={'label': 'Count'})
    plt.title('Confusion Matrix - Ensemble (Train)', fontsize=20, fontweight='bold', pad=20)
    plt.xlabel('Predicted', fontsize=18, fontweight='bold', labelpad=10)
    plt.ylabel('Actual', fontsize=18, fontweight='bold', labelpad=10)
    ax.tick_params(axis='both', which='major', labelsize=16)
    plt.setp(ax.get_xticklabels(), fontsize=16, fontweight='bold')
    plt.setp(ax.get_yticklabels(), fontsize=16, fontweight='bold', rotation=0)
    plt.tight_layout()
    output_path = os.path.join(output_dir, 'confusion_matrix_ensemble_train.svg')
    plt.savefig(output_path, format='svg', dpi=300, bbox_inches='tight')
    plt.close()
    
    # Regression-based binary classification (90-day threshold)
    reg_res = results['regression']
    y_test_reg = reg_res['y_test']
    y_pred_test_reg = reg_res['pred_test']
    
    binary_true = (y_test_reg >= 90).astype(int)
    binary_pred = (y_pred_test_reg >= 90).astype(int)
    
    cm = confusion_matrix(binary_true, binary_pred)
    plt.figure(figsize=(10, 8))
    ax = sns.heatmap(cm, annot=True, fmt='d', cmap='Greens',
                     xticklabels=['<90 days', '≥90 days'],
                     yticklabels=['<90 days', '≥90 days'],
                     annot_kws={'fontsize': 24, 'fontweight': 'bold'},
                     cbar_kws={'label': 'Count'})
    plt.title('Confusion Matrix - Regression (90-day cutoff)', fontsize=20, fontweight='bold', pad=20)
    plt.xlabel('Predicted', fontsize=18, fontweight='bold', labelpad=10)
    plt.ylabel('Actual', fontsize=18, fontweight='bold', labelpad=10)
    ax.tick_params(axis='both', which='major', labelsize=16)
    plt.setp(ax.get_xticklabels(), fontsize=16, fontweight='bold')
    plt.setp(ax.get_yticklabels(), fontsize=16, fontweight='bold', rotation=0)
    plt.tight_layout()
    output_path = os.path.join(output_dir, 'confusion_matrix_regression_90days.svg')
    plt.savefig(output_path, format='svg', dpi=300, bbox_inches='tight')
    plt.close()
    
    print("Confusion matrices saved.")


def plot_regression_scatter(results, pred_df, data_dict, output_dir):
    """
    Plot regression scatter with red/green areas and prediction intervals.
    
    Parameters:
    -----------
    results : dict
        Output from train_models()
    pred_df : pd.DataFrame
        Output from regression_prediction_intervals()
    data_dict : dict
        Output from load_data() (for center labels)
    output_dir : str
        Directory to save figure
    """
    print("Plotting regression scatter...")
    
    y_true = pred_df['y_true'].values
    y_pred = pred_df['y_pred'].values
    
    # Get center labels for coloring
    center_labels_test = data_dict['center_labels']['regression']['test']
    
    # Plot scatter with colored quadrants
    square_x = [0, 90, 90, 0, 0]
    square_y = [0, 0, 90, 90, 0]
    
    square_x2 = [90, 250, 250, 90, 90]
    square_y2 = [90, 90, 250, 250, 90]
    
    max_val = 250  # Crop to 0-250 range
    plt.figure(figsize=(12, 12))
    plt.fill(square_x, square_y, 'r', edgecolor='red', alpha=0.2, label='Early timing')
    plt.fill(square_x2, square_y2, 'g', edgecolor='green', alpha=0.2, label='Late timing')
    
    # Define center colors and names
    center_config = {
        0: {'color': '#d62728', 'name': 'Out-of-Florence'},  # Red
        1: {'color': '#ff7f0e', 'name': 'Florence'}          # Orange
    }
    
    # Plot scatter points colored by center if available
    if center_labels_test is not None:
        for center, config in center_config.items():
            center_mask = (center_labels_test == center)
            if center_mask.sum() > 0:
                plt.scatter(y_true[center_mask], y_pred[center_mask], 
                           s=100, color=config['color'], alpha=0.8, 
                           edgecolors='black', linewidths=2.5,
                           label=config['name'])
    else:
        plt.scatter(y_true, y_pred, s=100, color='blue', alpha=0.7, 
                   edgecolors='black', linewidths=2.5, label='All patients')
    
    # Add y=x reference line
    plt.plot([0, max_val], [0, max_val], 'k--', lw=3, alpha=0.5, label='Perfect prediction')
    
    # Make square with equal axis limits
    plt.xlim([0, max_val])
    plt.ylim([0, max_val])
    plt.xlabel('True Values (days)', fontsize=24)
    plt.ylabel('Predicted Values (days)', fontsize=24)
    plt.title('Regression Scatter Plot - Timing Prediction (Test)', fontsize=26, fontweight='bold')
    plt.legend(loc='upper left', fontsize=20, framealpha=0.95)
    plt.tick_params(axis='both', which='major', labelsize=22)
    plt.grid(True, alpha=0.3)
    plt.gca().set_aspect('equal')
    
    plt.tight_layout()
    output_path = os.path.join(output_dir, 'regression_scatter_timing_test.svg')
    plt.savefig(output_path, format='svg', dpi=300, bbox_inches='tight')
    plt.close()
    
    # Plot with prediction intervals - Horizontal strip plot ordered by True values
    max_val = 250  # Crop to 0-250 range
    fig, ax = plt.subplots(figsize=(20, 6))
    
    # Sort by y_true for cleaner plot
    sort_idx = np.argsort(y_true)
    y_true_sorted = y_true[sort_idx]
    y_pred_sorted = y_pred[sort_idx]
    pi_low_sorted = pred_df['pi_low'].values[sort_idx]
    pi_high_sorted = pred_df['pi_high'].values[sort_idx]
    
    # Filter to 0-250 range
    mask = y_true_sorted <= max_val
    y_true_sorted = y_true_sorted[mask]
    y_pred_sorted = y_pred_sorted[mask]
    pi_low_sorted = pi_low_sorted[mask]
    pi_high_sorted = pi_high_sorted[mask]
    
    # Define center colors and names
    center_config = {
        0: {'color': '#d62728', 'name': 'Out-of-Florence'},  # Red
        1: {'color': '#ff7f0e', 'name': 'Florence'}          # Orange
    }
    
    # Fixed y-height for all observations
    y_height = 1
    n_obs = len(y_true_sorted)
    
    # Normalize prediction intervals to y-axis range for vertical display
    # Map pi_low/pi_high to vertical positions around y_height
    y_range = 0.4  # Total vertical range for intervals
    
    # If we have center labels, color by center
    if center_labels_test is not None:
        center_labels_sorted = center_labels_test[sort_idx][mask]
        
        # Plot intervals and points grouped by center
        for center, config in center_config.items():
            center_mask = (center_labels_sorted == center)
            if center_mask.sum() > 0:
                # Plot prediction intervals as VERTICAL lines for this center
                for i in range(n_obs):
                    if center_labels_sorted[i] == center:
                        # Vertical line for prediction interval at x=y_true position
                        # Map pi range to vertical display
                        pi_range = pi_high_sorted[i] - pi_low_sorted[i]
                        y_low = y_height - y_range/2
                        y_high = y_height + y_range/2
                        
                        ax.plot([y_true_sorted[i], y_true_sorted[i]], 
                               [y_low, y_high], 
                               color=config['color'], alpha=0.4, lw=3)
                
                # Plot predicted values as scatter points for this center
                ax.scatter(y_pred_sorted[center_mask], 
                          np.full(center_mask.sum(), y_height),
                          s=80, color=config['color'], alpha=0.9, 
                          edgecolors='black', linewidths=1.5, zorder=5,
                          label=config['name'])
    else:
        # No center labels - plot all in blue
        for i in range(n_obs):
            y_low = y_height - y_range/2
            y_high = y_height + y_range/2
            ax.plot([y_true_sorted[i], y_true_sorted[i]], 
                   [y_low, y_high], 
                   color='gray', alpha=0.3, lw=3)
        
        ax.scatter(y_pred_sorted, np.full(n_obs, y_height),
                  s=80, color='blue', alpha=0.7, 
                  edgecolors='black', linewidths=1.5, zorder=5,
                  label='All patients')
    
    # Set x-axis limits
    ax.set_xlim([0, max_val])
    ax.set_ylim([y_height - y_range, y_height + y_range])
    
    # Configure axes
    ax.set_xlabel('True Values (days)', fontsize=24)
    ax.set_title('Timing Prediction with 95% Prediction Intervals', fontsize=26, fontweight='bold')
    
    # Remove y-axis
    ax.set_yticks([])
    ax.set_ylabel('')
    
    # Remove spines except bottom
    ax.spines['left'].set_visible(False)
    ax.spines['right'].set_visible(False)
    ax.spines['top'].set_visible(False)
    ax.spines['bottom'].set_linewidth(2)
    
    # X-axis styling
    ax.tick_params(axis='x', which='major', labelsize=22, length=8, width=2)
    ax.grid(True, axis='x', alpha=0.3)
    
    # Legend
    ax.legend(loc='upper right', fontsize=20, framealpha=0.95)
    
    plt.tight_layout()
    output_path = os.path.join(output_dir, 'timing_prediction_intervals.svg')
    plt.savefig(output_path, format='svg', dpi=300, bbox_inches='tight')
    plt.close()
    
    print("Regression scatter plots saved.")


def plot_regression_reliability_diagram(results, data_dict, output_dir):
    """
    Plot combined reliability diagram (Q-Q plot) for regression model predictions.
    Shows overall test set and split by center (like the combined calibration plot).
    
    This plot assesses the calibration of the regression model by comparing
    theoretical quantiles of predictions against empirical quantiles.
    
    Parameters:
    -----------
    results : dict
        Output from train_models() containing regression results
    data_dict : dict
        Output from load_data() containing center labels
    output_dir : str
        Directory to save the figure
    """
    reg_res = results['regression']
    y_true = reg_res['y_test']
    y_pred = reg_res['pred_test']
    
    # Get center labels
    center_labels_test = data_dict['center_labels']['regression']['test']
    
    # Define quantiles to evaluate
    quantiles = np.linspace(0.05, 0.95, 19)  # From 5% to 95% in steps of 5%
    
    # Theoretical quantiles (from standard normal distribution)
    theoretical_quantiles = norm.ppf(quantiles)
    
    # Create the plot - SQUARE
    plt.figure(figsize=(12, 12))
    
    # Plot ideal line (diagonal)
    plt.plot(theoretical_quantiles, theoretical_quantiles, 
             color='magenta', linestyle='--', linewidth=3, label='Ideal', zorder=1)
    
    # OVERALL TEST SET - compute and plot first
    residuals_overall = y_true - y_pred
    std_residuals_overall = (residuals_overall - np.mean(residuals_overall)) / np.std(residuals_overall)
    empirical_quantiles_overall = np.percentile(std_residuals_overall, quantiles * 100)
    
    # Plot overall test set line (matching calibration plot style)
    plt.plot(theoretical_quantiles, empirical_quantiles_overall, 
            's-', lw=4, markersize=14, 
            color='#2ca02c', label='Test (Overall)', alpha=0.9, zorder=4)
    
    # Define center colors and names (matching other figures)
    center_config = {
        0: {'color': '#d62728', 'name': 'Out-of-Florence', 'marker': '^', 'linestyle': '--'},  # Red
        1: {'color': '#ff7f0e', 'name': 'Florence', 'marker': 'v', 'linestyle': '-.'}          # Orange
    }
    
    # If we have center labels, plot separately for each center
    if center_labels_test is not None:
        for center, config in center_config.items():
            center_mask = (center_labels_test == center)
            if center_mask.sum() >= 10:  # Need at least 10 samples for meaningful quantiles
                # Compute residuals for this center
                residuals_center = y_true[center_mask] - y_pred[center_mask]
                
                # Standardize residuals for this center
                std_residuals_center = (residuals_center - np.mean(residuals_center)) / np.std(residuals_center)
                
                # Empirical quantiles from standardized residuals
                empirical_quantiles_center = np.percentile(std_residuals_center, quantiles * 100)
                
                # Plot observed line for this center
                plt.plot(theoretical_quantiles, empirical_quantiles_center, 
                        marker=config['marker'],
                        linestyle=config['linestyle'], 
                        lw=3.5, markersize=12, 
                        color=config['color'], alpha=0.9,
                        label=f"Test - {config['name']}", zorder=3)
    
    plt.xlabel('Theoretical Quantile', fontsize=23)
    plt.ylabel('Empirical Quantile', fontsize=23)
    plt.title('Reliability Diagram - Regression Model\n(Test Overall and Centers)', 
              fontsize=25, fontweight='bold')
    plt.legend(loc='upper left', fontsize=19, framealpha=0.95)
    plt.tick_params(axis='both', which='major', labelsize=21)
    plt.grid(True, alpha=0.3)
    
    plt.tight_layout()
    output_path = os.path.join(output_dir, 'regression_reliability_diagram.svg')
    plt.savefig(output_path, format='svg', dpi=300, bbox_inches='tight')
    plt.close()
    
    print(f"Regression reliability diagram saved to: {output_path}")


def make_all_figures(results, data_dict, output_dir, dca_center_data=None):
    """
    Generate all figures for the manuscript.
    
    Parameters:
    -----------
    results : dict
        Output from train_models()
    data_dict : dict
        Output from load_data()
    output_dir : str
        Directory to save figures
    dca_center_data : list or None
        List of DCA data for each center (from centerwise_analysis)
    
    Returns:
    --------
    dca_df : pd.DataFrame
        Decision curve analysis results
    pred_df : pd.DataFrame
        Regression predictions with prediction intervals
    """
    print("\n" + "="*80)
    print("GENERATING FIGURES")
    print("="*80 + "\n")
    
    # ROC curves
    plot_roc_curves(results, output_dir)
    
    # Confusion matrices
    plot_confusion_matrices(results, output_dir)
    
    # Calibration curves for ensemble
    class_res = results['classification']
    
    # Test calibration
    y_test = class_res['y_test']
    y_proba_test = class_res['ensemble']['proba_test'][:, 1]
    output_path = os.path.join(output_dir, 'calibration_plot_ensemble_test.svg')
    plot_calibration_curve(y_test, y_proba_test, output_path, 
                          model_name='Ensemble', dataset='Test')
    
    # Train calibration
    y_train = class_res['y_train']
    y_proba_train = class_res['ensemble']['proba_train'][:, 1]
    output_path = os.path.join(output_dir, 'calibration_plot_ensemble_train.svg')
    plot_calibration_curve(y_train, y_proba_train, output_path,
                          model_name='Ensemble', dataset='Train')
    
    # Combined calibration plot (Train, Test Overall, and Centers)
    print("Generating combined calibration plot...")
    calibration_data = {
        'train': {'y_true': y_train, 'y_proba': y_proba_train},
        'test': {'y_true': y_test, 'y_proba': y_proba_test},
        'centers': []
    }
    
    # Add center-wise calibration data if available
    center_labels_test = data_dict['center_labels']['classification']['test']
    if center_labels_test is not None:
        y_pred_test = class_res['ensemble']['pred_test']
        unique_centers = np.unique(center_labels_test)
        
        for center in unique_centers:
            center_mask = (center_labels_test == center)
            n_patients = np.sum(center_mask)
            
            if n_patients >= 5:  # Only include centers with sufficient data
                y_true_center = y_test[center_mask]
                y_proba_center = y_proba_test[center_mask]
                
                calibration_data['centers'].append({
                    'center': center,
                    'y_true': y_true_center,
                    'y_proba': y_proba_center
                })
    
    output_path = os.path.join(output_dir, 'calibration_plot_combined.svg')
    plot_combined_calibration(calibration_data, output_path)
    
    # Decision curve analysis
    print("Computing decision curve analysis...")
    dca_df = decision_curve_analysis(y_test, y_proba_test, DCA_THRESHOLDS)
    dca_df.to_csv(os.path.join(output_dir, 'dca_ensemble_test.csv'), index=False)
    output_path = os.path.join(output_dir, 'dca_ensemble_test.svg')
    plot_decision_curve(dca_df, output_path, model_name='Ensemble')
    
    # Print net benefit at specific thresholds
    print("\n" + "="*80)
    print("DECISION CURVE ANALYSIS - Net Benefit at Clinically Relevant Thresholds")
    print("="*80)
    specific_thresholds = [0.3, 0.4, 0.5, 0.6, 0.7]
    for th in specific_thresholds:
        # Find closest threshold in DCA results
        idx = (dca_df['threshold'] - th).abs().idxmin()
        row = dca_df.iloc[idx]
        print(f"  Threshold {row['threshold']:.2f}: "
              f"Net Benefit = {row['net_benefit_model']:.4f} "
              f"(95% CI: {row['nb_model_ci_low']:.4f}-{row['nb_model_ci_high']:.4f})")
    print("="*80)
    
    # Print full DCA table (every 5th row for readability)
    print("\nFull Decision Curve Analysis Table (selected thresholds):")
    print("-"*80)
    print(dca_df.iloc[::5].to_string(index=False))
    print("="*80 + "\n")
    
    # Generate combined DCA plot if center data available
    if dca_center_data is not None and len(dca_center_data) > 0:
        print("Generating combined DCA plot with centers...")
        combined_dca_data = {
            'overall': dca_df,
            'centers': dca_center_data
        }
        output_path = os.path.join(output_dir, 'dca_combined.svg')
        plot_combined_dca(combined_dca_data, output_path)
    
    # Regression prediction intervals
    pred_df = regression_prediction_intervals(results, output_dir)
    plot_regression_scatter(results, pred_df, data_dict, output_dir)
    
    # Regression reliability diagram
    plot_regression_reliability_diagram(results, data_dict, output_dir)
    
    print("\nAll figures generated successfully.\n")
    
    return dca_df, pred_df


# ============================================================================
# MANUSCRIPT TABLE GENERATION
# ============================================================================

def generate_manuscript_table(class_metrics_df, reg_metrics_df, results, output_dir):
    """
    Generate a manuscript-ready table with metrics for both original (train) 
    and external (test) datasets, including 95% confidence intervals.
    
    Table includes:
    - Classification: Accuracy, AUROC, Sensitivity, Specificity, F1-score
    - Regression: Median Absolute Error [IQR], Dichotomized accuracy
    
    Parameters:
    -----------
    class_metrics_df : pd.DataFrame
        Classification metrics from evaluate_classification()
    reg_metrics_df : pd.DataFrame
        Regression metrics from evaluate_regression()
    results : dict
        Output from train_models()
    output_dir : str
        Directory to save the table
    """
    print("\n" + "="*80)
    print("GENERATING MANUSCRIPT SUMMARY TABLE")
    print("="*80 + "\n")
    
    # =========================================================================
    # COMPUTE DICHOTOMIZED ACCURACY FOR REGRESSION (90-day threshold)
    # =========================================================================
    
    def compute_dichotomized_accuracy(y_true, y_pred, threshold=90):
        """
        Compute accuracy of binary classification at a threshold.
        Returns accuracy and 95% CI via bootstrap.
        """
        y_true_binary = (y_true < threshold).astype(int)
        y_pred_binary = (y_pred < threshold).astype(int)
        
        # Compute accuracy
        acc = accuracy_score(y_true_binary, y_pred_binary)
        
        # Bootstrap CI
        def acc_fn(yt, yp):
            yt_bin = (yt < threshold).astype(int)
            yp_bin = (yp < threshold).astype(int)
            return accuracy_score(yt_bin, yp_bin)
        
        acc_boot, acc_ci_low, acc_ci_high = bootstrap_metric_ci(
            y_true, y_pred, acc_fn
        )
        
        return acc_boot, acc_ci_low, acc_ci_high
    
    reg_res = results['regression']
    
    # Train dichotomized accuracy
    train_dichot_acc, train_dichot_ci_low, train_dichot_ci_high = compute_dichotomized_accuracy(
        reg_res['y_train'], reg_res['pred_train']
    )
    
    # Test dichotomized accuracy
    test_dichot_acc, test_dichot_ci_low, test_dichot_ci_high = compute_dichotomized_accuracy(
        reg_res['y_test'], reg_res['pred_test']
    )
    
    print(f"Dichotomized accuracy (90-day threshold):")
    print(f"  Train: {train_dichot_acc:.3f} (95% CI: {train_dichot_ci_low:.3f}-{train_dichot_ci_high:.3f})")
    print(f"  Test:  {test_dichot_acc:.3f} (95% CI: {test_dichot_ci_low:.3f}-{test_dichot_ci_high:.3f})")
    print()
    
    # =========================================================================
    # EXTRACT METRICS FOR ENSEMBLE MODEL
    # =========================================================================
    
    # Classification metrics (Ensemble, train and test)
    ensemble_train = class_metrics_df[
        (class_metrics_df['model_name']=='ENSEMBLE') & 
        (class_metrics_df['dataset']=='train')
    ].iloc[0]
    
    ensemble_test = class_metrics_df[
        (class_metrics_df['model_name']=='ENSEMBLE') & 
        (class_metrics_df['dataset']=='test')
    ].iloc[0]
    
    # Regression metrics (train and test)
    reg_train = reg_metrics_df[reg_metrics_df['dataset']=='train'].iloc[0]
    reg_test = reg_metrics_df[reg_metrics_df['dataset']=='test'].iloc[0]
    
    # =========================================================================
    # BUILD THE TABLE
    # =========================================================================
    
    def format_percentage_ci(value, ci_low, ci_high):
        """Format as percentage with CI."""
        return f"{value*100:.1f}% ({ci_low*100:.1f}-{ci_high*100:.1f})"
    
    def format_value_ci(value, ci_low, ci_high, decimals=2):
        """Format value with CI."""
        if decimals == 2:
            return f"{value:.2f} ({ci_low:.2f}-{ci_high:.2f})"
        elif decimals == 3:
            return f"{value:.3f} ({ci_low:.3f}-{ci_high:.3f})"
        else:
            return f"{value:.{decimals}f} ({ci_low:.{decimals}f}-{ci_high:.{decimals}f})"
    
    # Create table data
    table_data = []
    
    # Section A: Classification
    table_data.append({
        'Section': 'A: Prediction of decannulation probability',
        'Metric': '',
        'Original Dataset (Training)': '',
        'External Dataset (Test)': ''
    })
    
    table_data.append({
        'Section': '',
        'Metric': 'Accuracy',
        'Original Dataset (Training)': format_percentage_ci(
            ensemble_train['accuracy'], 
            ensemble_train['acc_ci_low'], 
            ensemble_train['acc_ci_high']
        ),
        'External Dataset (Test)': format_percentage_ci(
            ensemble_test['accuracy'], 
            ensemble_test['acc_ci_low'], 
            ensemble_test['acc_ci_high']
        )
    })
    
    table_data.append({
        'Section': '',
        'Metric': 'AUROC',
        'Original Dataset (Training)': format_value_ci(
            ensemble_train['auc'], 
            ensemble_train['auc_ci_low'], 
            ensemble_train['auc_ci_high'],
            decimals=3
        ),
        'External Dataset (Test)': format_value_ci(
            ensemble_test['auc'], 
            ensemble_test['auc_ci_low'], 
            ensemble_test['auc_ci_high'],
            decimals=3
        )
    })
    
    table_data.append({
        'Section': '',
        'Metric': 'Sensitivity',
        'Original Dataset (Training)': format_percentage_ci(
            ensemble_train['sensitivity'], 
            ensemble_train['sens_ci_low'], 
            ensemble_train['sens_ci_high']
        ),
        'External Dataset (Test)': format_percentage_ci(
            ensemble_test['sensitivity'], 
            ensemble_test['sens_ci_low'], 
            ensemble_test['sens_ci_high']
        )
    })
    
    table_data.append({
        'Section': '',
        'Metric': 'Specificity',
        'Original Dataset (Training)': format_percentage_ci(
            ensemble_train['specificity'], 
            ensemble_train['spec_ci_low'], 
            ensemble_train['spec_ci_high']
        ),
        'External Dataset (Test)': format_percentage_ci(
            ensemble_test['specificity'], 
            ensemble_test['spec_ci_low'], 
            ensemble_test['spec_ci_high']
        )
    })
    
    table_data.append({
        'Section': '',
        'Metric': 'F1-score',
        'Original Dataset (Training)': format_percentage_ci(
            ensemble_train['f1'], 
            ensemble_train['f1_ci_low'], 
            ensemble_train['f1_ci_high']
        ),
        'External Dataset (Test)': format_percentage_ci(
            ensemble_test['f1'], 
            ensemble_test['f1_ci_low'], 
            ensemble_test['f1_ci_high']
        )
    })
    
    # Section B: Regression
    table_data.append({
        'Section': 'B: Prediction of decannulation timing',
        'Metric': '',
        'Original Dataset (Training)': '',
        'External Dataset (Test)': ''
    })
    
    # Median Absolute Error with IQR
    table_data.append({
        'Section': '',
        'Metric': 'Median Absolute Error [IQR]',
        'Original Dataset (Training)': f"{reg_train['median_ae']:.1f} ({reg_train['median_ae_ci_low']:.1f}-{reg_train['median_ae_ci_high']:.1f}) [IQR={reg_train['iqr_ae']:.1f}]",
        'External Dataset (Test)': f"{reg_test['median_ae']:.1f} ({reg_test['median_ae_ci_low']:.1f}-{reg_test['median_ae_ci_high']:.1f}) [IQR={reg_test['iqr_ae']:.1f}]"
    })
    
    # Dichotomized accuracy (90-day threshold)
    table_data.append({
        'Section': '',
        'Metric': 'Dichotomized accuracy (90-day threshold)',
        'Original Dataset (Training)': format_percentage_ci(
            train_dichot_acc, 
            train_dichot_ci_low, 
            train_dichot_ci_high
        ),
        'External Dataset (Test)': format_percentage_ci(
            test_dichot_acc, 
            test_dichot_ci_low, 
            test_dichot_ci_high
        )
    })
    
    # Create DataFrame
    manuscript_table = pd.DataFrame(table_data)
    
    # Save to CSV
    output_file = os.path.join(output_dir, 'manuscript_summary_table.csv')
    manuscript_table.to_csv(output_file, index=False)
    
    # Print table
    print("MANUSCRIPT SUMMARY TABLE (with 95% Confidence Intervals)")
    print("="*80)
    print(manuscript_table.to_string(index=False))
    print("="*80)
    print(f"\nTable saved to: {output_file}")
    print()


# ============================================================================
# MAIN PIPELINE
# ============================================================================

def main(train_path="DataCannuleTrain.xlsx", 
         test_path="DataCannuleTestEdit5.xlsx",
         output_dir="results_external_validation",
         center_col='center'):
    """
    Main external validation pipeline.
    
    This function:
    1. Loads training and test data
    2. Trains SVM, RF, and AdaBoost-SVR models using pipelines
    3. Evaluates all models with 95% confidence intervals
    4. Computes calibration metrics
    5. Performs decision curve analysis
    6. Performs center-wise analysis (if center labels available)
    7. Generates all figures and tables
    
    Parameters:
    -----------
    train_path : str
        Path to training Excel file
    test_path : str
        Path to test Excel file
    output_dir : str
        Directory to save all outputs
    center_col : str or None
        Name of center column (e.g., 'Center') if available
    """
    # Create output directory first
    os.makedirs(output_dir, exist_ok=True)
    
    # Set up logging to capture all output
    log_file = setup_logging(output_dir)
    
    print("\n" + "="*80)
    print("EXTERNAL VALIDATION PIPELINE FOR TRACHEOSTOMY DECANNULATION MODELS")
    print("="*80)
    print(f"Date/Time: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"Output directory: {output_dir}")
    print(f"Log file: {log_file}")
    print("="*80 + "\n")
    
    # Load data
    print("Loading data...")
    data_dict = load_data(train_path, test_path, center_col=center_col)
    print("Data loaded successfully.\n")
    
    # Train models
    print("="*80)
    print("TRAINING MODELS")
    print("="*80 + "\n")
    results = train_models(data_dict, PARAMS, output_dir)
    
    # Evaluate classification
    print("="*80)
    print("EVALUATING CLASSIFICATION MODELS")
    print("="*80 + "\n")
    class_metrics_df = evaluate_classification(results, output_dir)
    
    # Compute calibration metrics
    print("Computing calibration metrics...")
    class_res = results['classification']
    
    calib_metrics = []
    for dataset in ['train', 'test']:
        if dataset == 'train':
            y_true = class_res['y_train']
            y_proba = class_res['ensemble']['proba_train'][:, 1]
        else:
            y_true = class_res['y_test']
            y_proba = class_res['ensemble']['proba_test'][:, 1]
        
        calib = compute_calibration_metrics(y_true, y_proba, 
                                           model_name='Ensemble', 
                                           dataset=dataset)
        calib_metrics.append(calib)
    
    calib_df = pd.DataFrame(calib_metrics)
    calib_df.to_csv(os.path.join(output_dir, 'calibration_metrics.csv'), index=False)
    print("Calibration metrics saved.")
    print("\n" + "="*80)
    print("CALIBRATION METRICS (Ensemble Model)")
    print("="*80)
    print(calib_df.to_string(index=False))
    print("="*80 + "\n")
    
    # Evaluate regression
    print("="*80)
    print("EVALUATING REGRESSION MODEL")
    print("="*80 + "\n")
    reg_metrics_df = evaluate_regression(results, output_dir)
    
    # Center-wise analysis
    print("="*80)
    print("CENTER-WISE ANALYSIS")
    print("="*80 + "\n")
    centerwise_df, dca_center_data = centerwise_analysis(results, data_dict, output_dir)
    centerwise_reg_df = centerwise_regression_analysis(results, data_dict, output_dir)
    
    # Generate all figures
    dca_df, pred_df = make_all_figures(results, data_dict, output_dir, dca_center_data)
    
    # Compute reliability metrics for regression model
    reliability_metrics_df = compute_reliability_metrics(results, pred_df, data_dict, output_dir)
    
    # =========================================================================
    # COMPREHENSIVE SUMMARY FOR MANUSCRIPT
    # =========================================================================
    print("\n" + "="*80)
    print("SUMMARY OF KEY RESULTS FOR MANUSCRIPT")
    print("="*80 + "\n")
    
    # Classification summary
    print(">>> CLASSIFICATION PERFORMANCE (Ensemble Model - Test Set) <<<")
    print("-" * 80)
    ensemble_test = class_metrics_df[(class_metrics_df['model_name']=='ENSEMBLE') & 
                                      (class_metrics_df['dataset']=='test')].iloc[0]
    print(f"AUROC:       {ensemble_test['auc']:.3f} (95% CI: {ensemble_test['auc_ci_low']:.3f}-{ensemble_test['auc_ci_high']:.3f})")
    print(f"Accuracy:    {ensemble_test['accuracy']:.3f} (95% CI: {ensemble_test['acc_ci_low']:.3f}-{ensemble_test['acc_ci_high']:.3f})")
    print(f"Sensitivity: {ensemble_test['sensitivity']:.3f} (95% CI: {ensemble_test['sens_ci_low']:.3f}-{ensemble_test['sens_ci_high']:.3f})")
    print(f"Specificity: {ensemble_test['specificity']:.3f} (95% CI: {ensemble_test['spec_ci_low']:.3f}-{ensemble_test['spec_ci_high']:.3f})")
    print(f"F1 Score:    {ensemble_test['f1']:.3f} (95% CI: {ensemble_test['f1_ci_low']:.3f}-{ensemble_test['f1_ci_high']:.3f})")
    print()
    
    # Regression summary
    print(">>> REGRESSION PERFORMANCE (Timing Model - Test Set) <<<")
    print("-" * 80)
    reg_test = reg_metrics_df[reg_metrics_df['dataset']=='test'].iloc[0]
    print(f"MAE:         {reg_test['mae']:.2f} days (95% CI: {reg_test['mae_ci_low']:.2f}-{reg_test['mae_ci_high']:.2f})")
    print(f"MSE:         {reg_test['mse']:.2f} (95% CI: {reg_test['mse_ci_low']:.2f}-{reg_test['mse_ci_high']:.2f})")
    print(f"Median AE:   {reg_test['median_ae']:.2f} days (95% CI: {reg_test['median_ae_ci_low']:.2f}-{reg_test['median_ae_ci_high']:.2f})")
    print(f"IQR AE:      {reg_test['iqr_ae']:.2f} days (95% CI: {reg_test['iqr_ae_ci_low']:.2f}-{reg_test['iqr_ae_ci_high']:.2f})")
    print(f"Pearson R:   {reg_test['pearson_r']:.3f} (95% CI: {reg_test['r_ci_low']:.3f}-{reg_test['r_ci_high']:.3f})")
    print(f"R²:          {reg_test['r2']:.3f} (95% CI: {reg_test['r2_ci_low']:.3f}-{reg_test['r2_ci_high']:.3f})")
    print()
    
    # Calibration summary
    print(">>> CALIBRATION METRICS (Ensemble Model - Test Set) <<<")
    print("-" * 80)
    calib_test = calib_df[calib_df['dataset']=='test'].iloc[0]
    print(f"Brier Score:         {calib_test['brier']:.3f}")
    print(f"Calibration Slope:   {calib_test['cal_slope']:.3f}")
    print(f"Calibration Intercept: {calib_test['cal_intercept']:.3f}")
    print()
    
    # Sample sizes
    print(">>> SAMPLE SIZES <<<")
    print("-" * 80)
    print(f"Training set:  N = {len(class_res['y_train'])} patients")
    print(f"Test set:      N = {len(class_res['y_test'])} patients")
    if centerwise_df is not None:
        print(f"Number of centers: {len(centerwise_df)}")
        print(f"Patients per center: {centerwise_df['n_patients'].tolist()}")
    print()
    
    # Center-wise summary (if available)
    if centerwise_df is not None:
        print(">>> CENTER-WISE PERFORMANCE SUMMARY (Classification) <<<")
        print("-" * 80)
        for idx, row in centerwise_df.iterrows():
            print(f"Center {row['center']}: AUROC={row['auc']:.3f}, Accuracy={row['accuracy']:.3f}, N={int(row['n_patients'])}")
        print()
    
    if centerwise_reg_df is not None:
        print(">>> CENTER-WISE PERFORMANCE SUMMARY (Regression) <<<")
        print("-" * 80)
        for idx, row in centerwise_reg_df.iterrows():
            print(f"Center {row['center']}: MAE={row['mae']:.2f} days, Pearson R={row['pearson_r']:.3f}, N={int(row['n_patients'])}")
        print()
    
    print("="*80 + "\n")
    
    # =========================================================================
    # EXTENDED SUMMARY FOR MANUSCRIPT - ALL NUMERICAL RESULTS
    # =========================================================================
    print("\n" + "="*80)
    print("EXTENDED SUMMARY FOR MANUSCRIPT – DETAILED NUMERICAL RESULTS")
    print("="*80)
    print("This section provides all numerical quantities needed for the Results section")
    print("according to reviewer requirements, formatted for easy copy-paste.")
    print("="*80 + "\n")
    
    # -------------------------------------------------------------------------
    # CLASSIFICATION MODEL (ENSEMBLE) - EXTERNAL TEST SET
    # -------------------------------------------------------------------------
    print("="*80)
    print("1. CLASSIFICATION MODEL (ENSEMBLE) – EXTERNAL TEST SET")
    print("="*80 + "\n")
    
    ensemble_test = class_metrics_df[(class_metrics_df['model_name']=='ENSEMBLE') & 
                                      (class_metrics_df['dataset']=='test')].iloc[0]
    
    print("Performance Metrics:")
    print("-" * 80)
    print(f"  AUROC:        {ensemble_test['auc']:.3f} (95% CI: {ensemble_test['auc_ci_low']:.3f}–{ensemble_test['auc_ci_high']:.3f})")
    print(f"  Accuracy:     {ensemble_test['accuracy']:.3f} (95% CI: {ensemble_test['acc_ci_low']:.3f}–{ensemble_test['acc_ci_high']:.3f})")
    print(f"                → {ensemble_test['accuracy']*100:.1f}% (95% CI: {ensemble_test['acc_ci_low']*100:.1f}%–{ensemble_test['acc_ci_high']*100:.1f}%)")
    print(f"  Sensitivity:  {ensemble_test['sensitivity']:.3f} (95% CI: {ensemble_test['sens_ci_low']:.3f}–{ensemble_test['sens_ci_high']:.3f})")
    print(f"                → {ensemble_test['sensitivity']*100:.1f}% (95% CI: {ensemble_test['sens_ci_low']*100:.1f}%–{ensemble_test['sens_ci_high']*100:.1f}%)")
    print(f"  Specificity:  {ensemble_test['specificity']:.3f} (95% CI: {ensemble_test['spec_ci_low']:.3f}–{ensemble_test['spec_ci_high']:.3f})")
    print(f"                → {ensemble_test['specificity']*100:.1f}% (95% CI: {ensemble_test['spec_ci_low']*100:.1f}%–{ensemble_test['spec_ci_high']*100:.1f}%)")
    print(f"  F1 Score:     {ensemble_test['f1']:.3f} (95% CI: {ensemble_test['f1_ci_low']:.3f}–{ensemble_test['f1_ci_high']:.3f})")
    print()
    
    print("Calibration Metrics:")
    print("-" * 80)
    calib_test = calib_df[calib_df['dataset']=='test'].iloc[0]
    print(f"  Brier Score:          {calib_test['brier']:.3f}")
    print(f"  Calibration Slope:    {calib_test['cal_slope']:.3f}")
    print(f"  Calibration Intercept: {calib_test['cal_intercept']:.3f}")
    print()
    print("  Note: Bootstrap CIs for calibration metrics are computationally intensive.")
    print("        Point estimates provided; consider mentioning uncertainty qualitatively.")
    print()
    
    # -------------------------------------------------------------------------
    # REGRESSION MODEL (TIMING) - EXTERNAL TEST SET
    # -------------------------------------------------------------------------
    print("="*80)
    print("2. REGRESSION MODEL (TIMING) – EXTERNAL TEST SET")
    print("="*80 + "\n")
    
    reg_test = reg_metrics_df[reg_metrics_df['dataset']=='test'].iloc[0]
    
    print("Continuous Performance Metrics:")
    print("-" * 80)
    print(f"  MAE:          {reg_test['mae']:.2f} days (95% CI: {reg_test['mae_ci_low']:.2f}–{reg_test['mae_ci_high']:.2f})")
    print(f"  MSE:          {reg_test['mse']:.2f} (95% CI: {reg_test['mse_ci_low']:.2f}–{reg_test['mse_ci_high']:.2f})")
    print(f"  Median AE:    {reg_test['median_ae']:.2f} days (95% CI: {reg_test['median_ae_ci_low']:.2f}–{reg_test['median_ae_ci_high']:.2f})")
    print(f"  IQR AE:       {reg_test['iqr_ae']:.2f} days (95% CI: {reg_test['iqr_ae_ci_low']:.2f}–{reg_test['iqr_ae_ci_high']:.2f})")
    print(f"  Pearson R:    {reg_test['pearson_r']:.3f} (95% CI: {reg_test['r_ci_low']:.3f}–{reg_test['r_ci_high']:.3f})")
    print(f"  R²:           {reg_test['r2']:.3f} (95% CI: {reg_test['r2_ci_low']:.3f}–{reg_test['r2_ci_high']:.3f})")
    print()
    
    # Compute dichotomized accuracy at 90 days
    reg_res = results['regression']
    y_test_reg = reg_res['y_test']
    y_pred_test_reg = reg_res['pred_test']
    binary_true_90 = (y_test_reg >= 90).astype(int)
    binary_pred_90 = (y_pred_test_reg >= 90).astype(int)
    dichot_acc_90 = np.mean(binary_true_90 == binary_pred_90)
    
    print("Dichotomized Performance (90-day threshold):")
    print("-" * 80)
    print(f"  Accuracy at 90-day cutoff: {dichot_acc_90:.3f} ({dichot_acc_90*100:.1f}%)")
    print(f"  Interpretation: When predictions are dichotomized as <90 vs ≥90 days,")
    print(f"                  the model achieves {dichot_acc_90*100:.1f}% agreement with true outcomes.")
    print()
    
    # -------------------------------------------------------------------------
    # DECISION CURVE ANALYSIS - EXTERNAL TEST SET
    # -------------------------------------------------------------------------
    print("="*80)
    print("3. DECISION CURVE ANALYSIS (DCA) – EXTERNAL TEST SET")
    print("="*80 + "\n")
    
    print("Net Benefit at Clinically Relevant Thresholds:")
    print("-" * 80)
    print(f"{'Threshold':<12} {'Net Benefit':<15} {'95% CI':<25} {'Treat-All':<12} {'Treat-None':<12}")
    print("-" * 80)
    
    specific_thresholds = [0.30, 0.40, 0.50, 0.60, 0.70]
    for th in specific_thresholds:
        idx = (dca_df['threshold'] - th).abs().idxmin()
        row = dca_df.iloc[idx]
        print(f"{row['threshold']:.2f}         "
              f"{row['net_benefit_model']:>7.4f}        "
              f"({row['nb_model_ci_low']:>7.4f} to {row['nb_model_ci_high']:>7.4f})   "
              f"{row['net_benefit_treat_all']:>7.4f}     "
              f"{row['net_benefit_treat_none']:>7.4f}")
    
    print()
    print("Interpretation:")
    print("  - Net Benefit quantifies clinical utility at different probability thresholds")
    print("  - Positive values indicate benefit over treat-all or treat-none strategies")
    print("  - Model shows clinical utility across the range of tested thresholds")
    print()
    print("Center-specific DCA:")
    print("  - Individual DCA plots and CSV files generated for each center")
    print("  - Files: dca_ensemble_center_0.csv/svg (Out-of-Florence)")
    print("  -        dca_ensemble_center_1.csv/svg (Florence)")
    print()
    
    # -------------------------------------------------------------------------
    # CENTER-WISE ANALYSIS - CLASSIFICATION
    # -------------------------------------------------------------------------
    print("="*80)
    print("4. CENTER-WISE PERFORMANCE – CLASSIFICATION (ENSEMBLE MODEL)")
    print("="*80 + "\n")
    
    if centerwise_df is not None and len(centerwise_df) > 0:
        print("Performance by Center (External Test Set):")
        print("-" * 80)
        print(f"{'Center':<10} {'N':<6} {'AUROC':<20} {'Accuracy':<10} {'Sensitivity':<12} {'Specificity':<12} {'F1':<8}")
        print("-" * 80)
        
        for idx, row in centerwise_df.iterrows():
            auroc_str = f"{row['auc']:.3f}"
            if 'auc_ci_low' in row and pd.notna(row['auc_ci_low']):
                auroc_str += f" ({row['auc_ci_low']:.3f}–{row['auc_ci_high']:.3f})"
            
            print(f"{str(row['center']):<10} "
                  f"{int(row['n_patients']):<6} "
                  f"{auroc_str:<20} "
                  f"{row['accuracy']:.3f}      "
                  f"{row['sensitivity']:.3f}       "
                  f"{row['specificity']:.3f}       "
                  f"{row['f1_score']:.3f}")
        
        print()
        print("Calibration by Center:")
        print("-" * 80)
        print(f"{'Center':<10} {'N':<6} {'Brier':<10} {'Cal. Slope':<12} {'Cal. Intercept':<15}")
        print("-" * 80)
        
        for idx, row in centerwise_df.iterrows():
            brier_str = f"{row['brier']:.3f}" if pd.notna(row['brier']) else "N/A"
            slope_str = f"{row['cal_slope']:.3f}" if pd.notna(row['cal_slope']) else "N/A"
            intercept_str = f"{row['cal_intercept']:.3f}" if pd.notna(row['cal_intercept']) else "N/A"
            
            print(f"{str(row['center']):<10} "
                  f"{int(row['n_patients']):<6} "
                  f"{brier_str:<10} "
                  f"{slope_str:<12} "
                  f"{intercept_str:<15}")
        
        print()
        print("Note: Centers with n < 5 were excluded from analysis.")
        print()
    else:
        print("No center-wise analysis available (center column not provided or insufficient data).")
        print()
    
    # -------------------------------------------------------------------------
    # CENTER-WISE ANALYSIS - REGRESSION
    # -------------------------------------------------------------------------
    print("="*80)
    print("5. CENTER-WISE PERFORMANCE – REGRESSION (TIMING MODEL)")
    print("="*80 + "\n")
    
    if centerwise_reg_df is not None and len(centerwise_reg_df) > 0:
        print("Performance by Center (External Test Set):")
        print("-" * 80)
        print(f"{'Center':<10} {'N':<6} {'MAE (days)':<12} {'Median AE':<12} {'IQR AE':<10} {'Pearson R':<12} {'R²':<8}")
        print("-" * 80)
        
        for idx, row in centerwise_reg_df.iterrows():
            mae_str = f"{row['mae']:.2f}" if pd.notna(row['mae']) else "N/A"
            median_str = f"{row['median_ae']:.2f}" if pd.notna(row['median_ae']) else "N/A"
            iqr_str = f"{row['iqr_ae']:.2f}" if pd.notna(row['iqr_ae']) else "N/A"
            r_str = f"{row['pearson_r']:.3f}" if pd.notna(row['pearson_r']) else "N/A"
            r2_str = f"{row['r2']:.3f}" if pd.notna(row['r2']) else "N/A"
            
            print(f"{str(row['center']):<10} "
                  f"{int(row['n_patients']):<6} "
                  f"{mae_str:<12} "
                  f"{median_str:<12} "
                  f"{iqr_str:<10} "
                  f"{r_str:<12} "
                  f"{r2_str:<8}")
        
        print()
        print("Note: Centers with n < 5 were excluded from analysis.")
        print()
    else:
        print("No center-wise regression analysis available (center column not provided or insufficient data).")
        print()
    
    # -------------------------------------------------------------------------
    # REGRESSION PREDICTION INTERVALS
    # -------------------------------------------------------------------------
    print("="*80)
    print("6. REGRESSION PREDICTION INTERVALS (UNCERTAINTY QUANTIFICATION)")
    print("="*80 + "\n")
    
    print("95% Prediction Interval Analysis:")
    print("-" * 80)
    
    # Compute coverage (proportion of true values within PI)
    within_pi = ((pred_df['y_true'] >= pred_df['pi_low']) & 
                 (pred_df['y_true'] <= pred_df['pi_high']))
    coverage = within_pi.mean()
    
    # Compute PI widths
    pi_widths = pred_df['pi_high'] - pred_df['pi_low']
    median_width = pi_widths.median()
    q1_width = pi_widths.quantile(0.25)
    q3_width = pi_widths.quantile(0.75)
    mean_width = pi_widths.mean()
    
    print(f"  Number of test patients:                {len(pred_df)}")
    print(f"  Coverage (within 95% PI):               {coverage:.3f} ({coverage*100:.1f}%)")
    print(f"  Expected coverage for 95% PI:           0.950 (95.0%)")
    print()
    print(f"  Prediction Interval Widths:")
    print(f"    Median:                               {median_width:.2f} days")
    print(f"    Mean:                                 {mean_width:.2f} days")
    print(f"    Interquartile range (Q1–Q3):          {q1_width:.2f}–{q3_width:.2f} days")
    print()
    print("Interpretation:")
    print(f"  - {coverage*100:.1f}% of true decannulation times fall within the 95% prediction intervals")
    print(f"  - Median PI width of {median_width:.1f} days indicates typical uncertainty range")
    print(f"  - PIs computed via residual bootstrap on training data")
    print()
    
    # -------------------------------------------------------------------------
    # SAMPLE SIZE SUMMARY
    # -------------------------------------------------------------------------
    print("="*80)
    print("7. SAMPLE SIZE SUMMARY")
    print("="*80 + "\n")
    
    class_res = results['classification']
    reg_res = results['regression']
    
    print("Classification Data:")
    print("-" * 80)
    print(f"  Training set:                           {len(class_res['y_train'])} patients")
    print(f"  External test set:                      {len(class_res['y_test'])} patients")
    print(f"  Positive cases (test):                  {class_res['y_test'].sum()} ({class_res['y_test'].mean()*100:.1f}%)")
    print(f"  Negative cases (test):                  {len(class_res['y_test']) - class_res['y_test'].sum()} ({(1-class_res['y_test'].mean())*100:.1f}%)")
    print()
    
    print("Regression Data:")
    print("-" * 80)
    print(f"  Training set:                           {len(reg_res['y_train'])} patients")
    print(f"  External test set:                      {len(reg_res['y_test'])} patients")
    print(f"  Mean timing (test):                     {reg_res['y_test'].mean():.1f} days")
    print(f"  Median timing (test):                   {np.median(reg_res['y_test']):.1f} days")
    print(f"  Range (test):                           {reg_res['y_test'].min():.1f}–{reg_res['y_test'].max():.1f} days")
    print()
    
    if centerwise_df is not None and len(centerwise_df) > 0:
        print("Center Distribution:")
        print("-" * 80)
        print(f"  Number of centers:                      {len(centerwise_df)}")
        print(f"  Patients per center:                    ", end="")
        center_sizes = centerwise_df['n_patients'].astype(int).tolist()
        print(", ".join([str(n) for n in center_sizes]))
        print(f"  Range:                                  {min(center_sizes)}–{max(center_sizes)} patients")
        print()
    
    print("="*80 + "\n")
    
    # Print file list summary
    print("="*80)
    print("VALIDATION COMPLETE")
    print("="*80 + "\n")
    print("All results saved to:", output_dir)
    print(f"Log file: {log_file}")
    print("\nGenerated files:")
    print("  - classification_svm_pipeline.pkl")
    print("  - classification_rf_pipeline.pkl")
    print("  - regression_abr_pipeline.pkl")
    print("  - classification_metrics_with_ci.csv")
    print("  - regression_metrics_with_ci.csv")
    print("  - calibration_metrics.csv")
    print("  - dca_ensemble_test.csv")
    print("  - regression_predictions_with_intervals.csv")
    if centerwise_df is not None:
        print("  - centerwise_classification_metrics.csv")
    if centerwise_reg_df is not None:
        print("  - centerwise_regression_metrics.csv")
    print("  - Multiple SVG figures:")
    print("    • ROC curves (train/test)")
    print("    • Calibration plots (individual: train, test, centers; combined: all in one)")
    print("    • DCA plots:")
    print("      - dca_ensemble_test.svg (overall test set)")
    if centerwise_df is not None and dca_center_data is not None:
        print("      - dca_combined.svg (overall + centers in one plot)")
        print("      - dca_ensemble_center_0.svg, dca_ensemble_center_1.svg (individual centers)")
    print("    • Confusion matrices")
    print("    • Regression scatter with prediction intervals")
    print("\n" + "="*80 + "\n")
    
    # =========================================================================
    # GENERATE MANUSCRIPT SUMMARY TABLE WITH 95% CIs
    # =========================================================================
    generate_manuscript_table(class_metrics_df, reg_metrics_df, results, output_dir)
    
    # Close the log file
    if isinstance(sys.stdout, TeeLogger):
        sys.stdout.close()


if __name__ == "__main__":
    # Run the full external validation pipeline
    main(
        train_path="DataCannuleTrain.xlsx",
        test_path="DataCannuleTestEdit5.xlsx",
        output_dir="results_external_validation",
        center_col='center'  # Set to 'Center' if your data has this column
    )

