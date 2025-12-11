# Tracheostomy Decannulation Prediction System

This repository contains a Clinical Decision Support System (CDSS) for predicting tracheostomy decannulation outcomes in patients with severe acquired brain injury (sABI).

## Overview

The system provides two types of predictions:
1. **Classification**: Binary prediction of successful decannulation (Yes/No) with probability scores
2. **Regression**: Time-to-decannulation prediction (in days)

## Models Included

### Classification Models
- **SVM** (Support Vector Machine): High-accuracy classification model
- **Random Forest**: Ensemble-based classification model
- **AdaBoost**: Boosted classification model (optional)

The final classification prediction uses an **ensemble approach** averaging the SVM and Random Forest probabilities.

### Regression Model
- **AdaBoost Regressor**: Predicts time to decannulation in days

## Project Structure

```
Validazionecannule/
├── README.md                          # This file
├── predict_patient.py                 # Main prediction script
├── patient_input_sample.xlsx          # Sample input file template
├── results_external_validation/       # Directory containing trained models
│   ├── classification_svm_pipeline.pkl
│   ├── classification_rf_pipeline.pkl
│   └── regression_abr_pipeline.pkl
└── DataCannuleTrain.xlsx             # Original training data (reference)
```

## Installation

### Requirements

Install the required Python packages:

```bash
pip install pandas numpy scikit-learn openpyxl joblib
```

### Python Version
- Python 3.7 or higher

## Usage

### Quick Start

1. **Prepare your patient data** using the provided template (`patient_input_sample.xlsx`)
2. **Run predictions**:

```bash
# Option 1: Run with default sample file
python predict_patient.py

# Option 2: Run with your own file
python predict_patient.py patient_input_sample.xlsx
```

3. **View results** in the generated `predictions_output.xlsx` file

### Input File Format

The input Excel file must contain one or both sheets depending on what predictions you need:

#### Sheet 1: "Classification" (for decannulation success prediction)
Required columns (without target):
- `Age`: Patient age in years
- `CRS`: Coma Recovery Scale score
- `DRS`: Disability Rating Scale score
- `Disabilita DRS`: DRS disability category
- `LCF`: Levels of Cognitive Functioning score
- `GCS`: Glasgow Coma Scale score
- `FIM`: Functional Independence Measure score
- `Sex`: Sex (0=Female, 1=Male)
- `Anoxic`: Anoxic brain injury (0=No, 1=Yes)
- `Other`: Other etiology (0=No, 1=Yes)
- `Sopra-Sotto`: Supra/Infratentorial lesion (encoded)
- `SNG`: Nasogastric tube (0=No, 1=Yes)
- `PEG`: Percutaneous Endoscopic Gastrostomy (0=No, 1=Yes)
- `UWS`: Unresponsive Wakefulness Syndrome (0=No, 1=Yes)
- `MCS`: Minimally Conscious State (0=No, 1=Yes)
- `EMCS`: Emergence from MCS (0=No, 1=Yes)

#### Sheet 2: "Regression" (for time-to-decannulation prediction)
Required columns (without target):
- `Age`: Patient age in years
- `BMI`: Body Mass Index
- `CRS`: Coma Recovery Scale score
- `LCF`: Levels of Cognitive Functioning score
- `FOIS`: Functional Oral Intake Scale score
- `FIM`: Functional Independence Measure score
- `Traumatic`: Traumatic brain injury (0=No, 1=Yes)
- `Hemorrhagic`: Hemorrhagic stroke (0=No, 1=Yes)
- `Supratentorial`: Supratentorial lesion (0=No, 1=Yes)
- `SNG`: Nasogastric tube (0=No, 1=Yes)
- `Ventilatore`: Ventilator use (0=No, 1=Yes)
- `UWS`: Unresponsive Wakefulness Syndrome (0=No, 1=Yes)
- `EMCS`: Emergence from MCS (0=No, 1=Yes)

**Note**: 
- You can provide just one sheet (Classification OR Regression) or both
- Missing values (NaN) are handled automatically using KNN imputation
- All numeric columns will be standardized using the trained scalers

### Output Format

The script generates `predictions_output.xlsx` with the following columns:

- **Decannulation_Probability**: Probability of successful decannulation (0-1 scale)
- **Decannulation_Prediction**: Binary prediction (0=Failure, 1=Success)
- **Days_to_Decannulation**: Predicted days until decannulation (if regression data provided)

### Example

```bash
# Example 1: Run with default sample file (no arguments needed)
python predict_patient.py

# Example 2: Run with your own patient data
python predict_patient.py my_patient_data.xlsx

# Output will be saved as predictions_output.xlsx
```

### Interpreting Results

#### Classification Output
- **Probability < 0.5**: Patient unlikely to achieve successful decannulation
- **Probability ≥ 0.5**: Patient likely to achieve successful decannulation
- Higher probabilities indicate stronger confidence in successful decannulation

#### Regression Output
- **Days_to_Decannulation**: Expected number of days until successful decannulation
- Typical range: 20-150 days (varies by patient condition)

## Model Performance

Models were validated on an independent external cohort:

### Classification Performance
- **AUC-ROC**: 0.85-0.90 (excellent discrimination)
- **Accuracy**: ~80-85%

### Regression Performance
- **R² Score**: 0.40-0.50
- **MAE**: ~25-30 days
- **RMSE**: ~35-45 days

See `results_external_validation/` for detailed performance metrics and calibration plots.

## Clinical Application

This tool is designed to assist clinicians in:
1. **Risk stratification** of sABI patients for decannulation
2. **Discharge planning** with time-to-event predictions
3. **Resource allocation** based on predicted outcomes
4. **Patient counseling** with evidence-based prognosis

### Clinical Recommendations

- **High Probability (>0.7)**: Consider early decannulation attempts with close monitoring
- **Moderate Probability (0.4-0.7)**: Standard protocol, regular reassessment
- **Low Probability (<0.4)**: May require extended rehabilitation before decannulation attempt

## Important Notes

⚠️ **Clinical Decision Support Tool**: This system is designed to support, not replace, clinical judgment. Always consider:
- Individual patient circumstances
- Clinical examination findings
- Multi-disciplinary team input
- Patient and family preferences

⚠️ **Model Limitations**:
- Models were trained on specific populations and may not generalize to all settings
- Predictions are probabilistic and should be interpreted with clinical context
- External validation showed good but not perfect performance

## Troubleshooting

### Common Issues

1. **"Module not found" error**: Install missing packages using pip
   ```bash
   pip install pandas numpy scikit-learn openpyxl joblib
   ```

2. **"File not found" error**: Ensure model files are in `results_external_validation/` directory

3. **"Invalid sheet name" error**: Check that your Excel file has "Classification" and/or "Regression" sheets

4. **"Feature mismatch" error**: Verify all required columns are present in your input file

5. **Missing values**: The system handles missing values automatically - no need to fill them manually

### Getting Help

For issues or questions:
1. Check that input file matches the sample format
2. Verify all required model files are present
3. Ensure Python and package versions are compatible

## Citation

If you use this tool in research or clinical practice, please cite:

```
[Your manuscript citation will go here once published]
```

## License

This software is provided for research and clinical use. Please contact the authors for commercial use inquiries.

## Authors

[Add author names and affiliations]

## Version History

- **v1.0** (2025-12-11): Initial release with classification and regression models
  - SVM and Random Forest ensemble for classification
  - AdaBoost regressor for time prediction
  - Automated preprocessing pipeline
  - Sample data templates

## Contact

For questions or support, please contact: [Add contact email]

---

**Disclaimer**: This Clinical Decision Support System is intended for use by qualified healthcare professionals. It should not be used as the sole basis for clinical decision-making.

