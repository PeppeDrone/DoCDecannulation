"""
Tracheostomy Decannulation Prediction Tool

This script loads trained ML models and makes predictions for new patients.
It handles both classification (success/failure) and regression (time to decannulation).

Usage:
    python model_use.py input_file.xlsx

Input file should contain sheets named "Classification" and/or "Regression"
with patient data (without the target column).

Output:
    predictions_output.xlsx - Contains predictions for all patients

Author: Decannulation Prediction System
Date: 2025-12-11
"""

import os
import sys
import warnings
import traceback
import pandas as pd
import numpy as np
import joblib
from datetime import datetime

warnings.filterwarnings('ignore')

# ============================================================================
# CONFIGURATION
# ============================================================================

# Expected feature columns for each task
CLASSIFICATION_FEATURES = [
    'Age', 'CRS', 'DRS', 'Disabilita DRS', 'LCF', 'GCS', 'FIM', 
    'Sex', 'Anoxic', 'Other', 'Sopra-Sotto', 'SNG', 'PEG', 
    'UWS', 'MCS', 'EMCS'
]

REGRESSION_FEATURES = [
    'Age', 'BMI', 'CRS', 'LCF', 'FOIS', 'FIM', 
    'Traumatic', 'Hemorrhagic', 'Supratentorial', 
    'SNG', 'Ventilatore', 'UWS', 'EMCS'
]

# Get script directory for relative paths
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))

# Model paths (relative to script location)
MODEL_DIR = os.path.join(SCRIPT_DIR, 'results_external_validation')
CLASSIFICATION_SVM_MODEL = os.path.join(MODEL_DIR, 'classification_svm_pipeline.pkl')
CLASSIFICATION_RF_MODEL = os.path.join(MODEL_DIR, 'classification_rf_pipeline.pkl')
REGRESSION_MODEL = os.path.join(MODEL_DIR, 'regression_abr_pipeline.pkl')

# ============================================================================
# UTILITY FUNCTIONS
# ============================================================================

def print_header():
    """Print welcome header."""
    print("=" * 70)
    print("  TRACHEOSTOMY DECANNULATION PREDICTION SYSTEM")
    print("  Clinical Decision Support System for sABI Patients")
    print("=" * 70)
    print()


def validate_file(file_path):
    """
    Validate that the input file exists and is readable.
    
    Parameters:
    -----------
    file_path : str
        Path to the input Excel file
    
    Returns:
    --------
    bool
        True if file is valid, False otherwise
    """
    if not os.path.exists(file_path):
        print(f"[ERROR] File '{file_path}' not found.")
        return False
    
    if not file_path.endswith(('.xlsx', '.xls')):
        print(f"[ERROR] File must be an Excel file (.xlsx or .xls)")
        return False
    
    return True


def validate_features(df, expected_features, sheet_name):
    """
    Validate that dataframe contains all expected features.
    
    Parameters:
    -----------
    df : pd.DataFrame
        Input dataframe
    expected_features : list
        List of expected column names
    sheet_name : str
        Name of the sheet (for error messages)
    
    Returns:
    --------
    bool
        True if all features present, False otherwise
    """
    # Remove 'target' column if present
    df_cols = [col for col in df.columns if col != 'target']
    missing_features = set(expected_features) - set(df_cols)
    extra_features = set(df_cols) - set(expected_features)
    
    if missing_features:
        print(f"[ERROR] in '{sheet_name}' sheet: Missing required columns:")
        for feat in sorted(missing_features):
            print(f"   - {feat}")
        return False
    
    if extra_features:
        print(f"[WARNING] in '{sheet_name}' sheet: Extra columns found (will be ignored):")
        for feat in sorted(extra_features):
            print(f"   - {feat}")
    
    return True


def load_models():
    """
    Load all trained models.
    
    Returns:
    --------
    dict
        Dictionary containing loaded models, or None if loading fails
    """
    print("[*] Loading trained models...")
    
    models = {}
    
    try:
        # Load classification models
        if os.path.exists(CLASSIFICATION_SVM_MODEL):
            models['svm'] = joblib.load(CLASSIFICATION_SVM_MODEL)
            print(f"   [OK] Loaded SVM classification model")
        else:
            print(f"   [WARNING] SVM model not found at {CLASSIFICATION_SVM_MODEL}")
        
        if os.path.exists(CLASSIFICATION_RF_MODEL):
            models['rf'] = joblib.load(CLASSIFICATION_RF_MODEL)
            print(f"   [OK] Loaded Random Forest classification model")
        else:
            print(f"   [WARNING] Random Forest model not found at {CLASSIFICATION_RF_MODEL}")
        
        # Load regression model
        if os.path.exists(REGRESSION_MODEL):
            models['abr'] = joblib.load(REGRESSION_MODEL)
            print(f"   [OK] Loaded AdaBoost regression model")
        else:
            print(f"   [WARNING] AdaBoost model not found at {REGRESSION_MODEL}")
        
        if not models:
            print("[ERROR] No models could be loaded!")
            return None
        
        print()
        return models
    
    except Exception as e:
        print(f"[ERROR] loading models: {str(e)}")
        traceback.print_exc()
        return None


def load_patient_data(file_path):
    """
    Load patient data from Excel file.
    
    Parameters:
    -----------
    file_path : str
        Path to input Excel file
    
    Returns:
    --------
    tuple
        (classification_data, regression_data, flags)
        flags = [has_classification, has_regression]
    """
    print(f"[*] Loading patient data from: {file_path}")
    
    try:
        excel_file = pd.ExcelFile(file_path)
        sheet_names = excel_file.sheet_names
        print(f"   Found sheets: {', '.join(sheet_names)}")
        
        classification_data = None
        regression_data = None
        has_classification = False
        has_regression = False
        
        # Try to load Classification sheet
        if 'Classification' in sheet_names:
            classification_data = pd.read_excel(excel_file, 'Classification')
            # Remove target column if present
            if 'target' in classification_data.columns:
                classification_data = classification_data.drop(columns=['target'])
            
            if validate_features(classification_data, CLASSIFICATION_FEATURES, 'Classification'):
                # Ensure correct column order
                classification_data = classification_data[CLASSIFICATION_FEATURES]
                has_classification = True
                print(f"   [OK] Loaded Classification data: {len(classification_data)} patients")
                
                # Show missing value statistics
                missing_count = classification_data.isnull().sum().sum()
                if missing_count > 0:
                    print(f"      [INFO] {missing_count} missing values detected (will be imputed)")
            else:
                print(f"   [ERROR] Classification sheet has invalid format")
        
        # Try to load Regression sheet
        if 'Regression' in sheet_names:
            regression_data = pd.read_excel(excel_file, 'Regression')
            # Remove target column if present
            if 'target' in regression_data.columns:
                regression_data = regression_data.drop(columns=['target'])
            
            if validate_features(regression_data, REGRESSION_FEATURES, 'Regression'):
                # Ensure correct column order
                regression_data = regression_data[REGRESSION_FEATURES]
                has_regression = True
                print(f"   [OK] Loaded Regression data: {len(regression_data)} patients")
                
                # Show missing value statistics
                missing_count = regression_data.isnull().sum().sum()
                if missing_count > 0:
                    print(f"      [INFO] {missing_count} missing values detected (will be imputed)")
            else:
                print(f"   [ERROR] Regression sheet has invalid format")
        
        if not has_classification and not has_regression:
            print("[ERROR] No valid data sheets found!")
            print("   Expected: 'Classification' and/or 'Regression' sheets")
            return None, None, [False, False]
        
        print()
        return classification_data, regression_data, [has_classification, has_regression]
    
    except Exception as e:
        print(f"[ERROR] loading patient data: {str(e)}")
        traceback.print_exc()
        return None, None, [False, False]


def make_predictions(classification_data, regression_data, models, flags):
    """
    Make predictions using loaded models.
    
    Parameters:
    -----------
    classification_data : pd.DataFrame or None
        Patient data for classification
    regression_data : pd.DataFrame or None
        Patient data for regression
    models : dict
        Dictionary of loaded models
    flags : list
        [has_classification, has_regression]
    
    Returns:
    --------
    pd.DataFrame
        DataFrame containing predictions
    """
    print("[*] Making predictions...")
    
    results = pd.DataFrame()
    
    try:
        # Classification predictions
        if flags[0] and classification_data is not None:
            print(f"   -> Running classification models...")
            
            # Get predictions from SVM
            if 'svm' in models:
                svm_proba = models['svm'].predict_proba(classification_data)[:, 1]
                print(f"      [OK] SVM predictions complete")
            else:
                print(f"      [WARNING] SVM model not available")
                svm_proba = None
            
            # Get predictions from Random Forest
            if 'rf' in models:
                rf_proba = models['rf'].predict_proba(classification_data)[:, 1]
                print(f"      [OK] Random Forest predictions complete")
            else:
                print(f"      [WARNING] Random Forest model not available")
                rf_proba = None
            
            # Ensemble prediction (average of available models)
            if svm_proba is not None and rf_proba is not None:
                ensemble_proba = (svm_proba + rf_proba) / 2
                print(f"      [OK] Ensemble predictions computed")
            elif svm_proba is not None:
                ensemble_proba = svm_proba
            elif rf_proba is not None:
                ensemble_proba = rf_proba
            else:
                raise ValueError("No classification models available!")
            
            results['Decannulation_Probability'] = ensemble_proba
            results['Decannulation_Prediction'] = (ensemble_proba >= 0.5).astype(int)
            
            print(f"      [OK] Classification complete for {len(classification_data)} patients")
            print(f"         - Mean probability: {ensemble_proba.mean():.3f}")
            print(f"         - Predicted successes: {(ensemble_proba >= 0.5).sum()}/{len(classification_data)}")
        
        # Regression predictions
        if flags[1] and regression_data is not None:
            print(f"   -> Running regression model...")
            
            if 'abr' in models:
                days_pred = models['abr'].predict(regression_data)
                print(f"      [OK] Regression predictions complete")
                
                # Add to results
                if len(results) == 0:
                    results = pd.DataFrame()
                    results['Days_to_Decannulation'] = days_pred
                else:
                    # If we have different number of patients, create separate rows
                    if len(results) != len(days_pred):
                        print(f"      [WARNING] Different number of classification ({len(results)}) "
                              f"and regression ({len(days_pred)}) patients")
                        # Create new dataframe for regression results
                        reg_results = pd.DataFrame()
                        reg_results['Days_to_Decannulation'] = days_pred
                        # Append to results
                        results = pd.concat([results, reg_results], ignore_index=True)
                    else:
                        results['Days_to_Decannulation'] = days_pred
                
                print(f"      [OK] Regression complete for {len(days_pred)} patients")
                print(f"         - Mean predicted days: {days_pred.mean():.1f}")
                print(f"         - Range: {days_pred.min():.1f} - {days_pred.max():.1f} days")
            else:
                print(f"      [WARNING] Regression model not available")
        
        print()
        return results
    
    except Exception as e:
        print(f"[ERROR] making predictions: {str(e)}")
        traceback.print_exc()
        return None


def save_results(results, output_file='predictions_output.xlsx'):
    """
    Save prediction results to Excel file.
    
    Parameters:
    -----------
    results : pd.DataFrame
        Predictions dataframe
    output_file : str
        Output filename
    """
    try:
        results.to_excel(output_file, index=False)
        print(f"[*] Results saved to: {output_file}")
        print(f"   ({len(results)} patients processed)")
        print()
    except Exception as e:
        print(f"[ERROR] saving results: {str(e)}")
        traceback.print_exc()


def print_summary(results, flags):
    """
    Print summary of predictions.
    
    Parameters:
    -----------
    results : pd.DataFrame
        Predictions dataframe
    flags : list
        [has_classification, has_regression]
    """
    print("=" * 70)
    print("  PREDICTION SUMMARY")
    print("=" * 70)
    
    if flags[0] and 'Decannulation_Probability' in results.columns:
        print("\n[*] CLASSIFICATION RESULTS:")
        print(f"   Total patients: {len(results)}")
        probs = results['Decannulation_Probability'].dropna()
        if len(probs) > 0:
            print(f"   Mean probability: {probs.mean():.3f}")
            print(f"   Median probability: {probs.median():.3f}")
            print(f"   Range: {probs.min():.3f} - {probs.max():.3f}")
            print(f"\n   Risk Stratification:")
            print(f"      High success probability (>=0.7): {(probs >= 0.7).sum()} patients")
            print(f"      Moderate probability (0.4-0.7):  {((probs >= 0.4) & (probs < 0.7)).sum()} patients")
            print(f"      Low success probability (<0.4):  {(probs < 0.4).sum()} patients")
    
    if flags[1] and 'Days_to_Decannulation' in results.columns:
        print("\n[*] REGRESSION RESULTS:")
        days = results['Days_to_Decannulation'].dropna()
        if len(days) > 0:
            print(f"   Total patients: {len(days)}")
            print(f"   Mean predicted days: {days.mean():.1f}")
            print(f"   Median predicted days: {days.median():.1f}")
            print(f"   Range: {days.min():.1f} - {days.max():.1f} days")
            print(f"\n   Timeline Distribution:")
            print(f"      Short term (<30 days):    {(days < 30).sum()} patients")
            print(f"      Medium term (30-60 days): {((days >= 30) & (days < 60)).sum()} patients")
            print(f"      Long term (>=60 days):     {(days >= 60).sum()} patients")
    
    print("\n" + "=" * 70)
    print()


def main():
    """Main execution function."""
    print_header()
    
    # Check command line arguments
    if len(sys.argv) < 2:
        # Use default sample file if no argument provided
        # Look for sample file in script directory
        input_file = os.path.join(SCRIPT_DIR, 'patient_input_sample.xlsx')
        
        # Check if default file exists
        if not os.path.exists(input_file):
            # Try current directory
            input_file = 'patient_input_sample.xlsx'
            if not os.path.exists(input_file):
                print("[ERROR] No input file specified and default 'patient_input_sample.xlsx' not found!")
                print("\nUsage:")
                print("   python predict_patient.py <input_file.xlsx>")
                print("\nExample:")
                print("   python predict_patient.py my_patient_data.xlsx")
                print("\nOr create 'patient_input_sample.xlsx' in the script directory or current directory.")
                print()
                sys.exit(1)
        
        print(f"[INFO] No input file specified, using default: {os.path.basename(input_file)}")
        print()
    else:
        input_file = sys.argv[1]
    
    # Validate input file
    if not validate_file(input_file):
        sys.exit(1)
    
    # Load models
    models = load_models()
    if models is None:
        sys.exit(1)
    
    # Load patient data
    classification_data, regression_data, flags = load_patient_data(input_file)
    if not any(flags):
        sys.exit(1)
    
    # Make predictions
    results = make_predictions(classification_data, regression_data, models, flags)
    if results is None or len(results) == 0:
        print("[ERROR] No predictions generated!")
        sys.exit(1)
    
    # Save results
    save_results(results)
    
    # Print summary
    print_summary(results, flags)
    
    print("[SUCCESS] Prediction complete!")
    print()


if __name__ == '__main__':
    main()

