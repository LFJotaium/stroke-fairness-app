# EquiStroke AI — Stroke Risk Prediction & Algorithmic Fairness

Final project for the course **Applied Ethics in AI Systems Development** (אתיקה יישומית בפיתוח מערכות AI).  
**Students:** Malek Abu Shah (214230617), Abed Abo Asba (324227581)  
**Submission Date:** 30.12.26

## Overview
This project audits and mitigates algorithmic bias in clinical stroke risk prediction using the public **Kaggle Stroke Prediction Dataset** (`N = 5,109` after cleaning, `4.87%` positive class). We compare Pre-processing (SMOTE, Hybrid Sampling), In-processing (Cost-Sensitive Weighted Loss), Post-processing (Cohort Threshold Calibration), and a combined approach against formal accuracy and fairness acceptance criteria, and deploy the winning model in a lightweight Python web application (`app.py`) with Linear SHAP explanations.

## Model Requirements
- **Accuracy:** `>= 85.0%`
- **Recall (TPR):** `>= 50.0%`
- **Equal Opportunity Gap (Max ΔTPR, Gender & Residence):** `<= 8.0%` *(Age Group is monitored clinically due to the 7× biological stroke-rate difference: 15.5% vs 2.2%)*
- **Disparate Impact (Gender & Residence):** `>= 0.80`

## Results Summary (Stratified 80/20 Split, Test N = 1,022)
| Model | Selected Parameter | Accuracy | Recall | F1 | ROC-AUC | Gender ΔTPR | Residence ΔTPR | DI (G / R) | Status |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Baseline | τ = 0.50 (global) | 95.2% | 2.0% | 3.9% | 85.4% | 4.2% | 3.6% | 0.00 / 0.00 | FAIL |
| SMOTE | ratio = 0.25, k = 5 | 88.6% | 36.0% | 23.7% | 84.7% | 10.9% | 0.6% | 0.82 / 0.97 | FAIL |
| Hybrid Sampling | Keep 75% + SMOTE | 85.1% | 60.0% | 28.3% | 85.0% | 11.2% | 9.7% | 0.96 / 0.90 | FAIL |
| In-processing | w_FN = 0.35×IR | 86.3% | 60.0% | 30.0% | 85.3% | 11.2% | 1.6% | 0.93 / 0.87 | FAIL |
| Post-processing | Cohort calib (52%) | 86.7% | 52.0% | 27.7% | 85.4% | 11.9% | 3.6% | 0.99 / 0.93 | FAIL |
| **Champion (Combined)** | **w = 0.35×IR · τ = 54%** | **86.5%** | **56.0%** | **28.9%** | **85.3%** | **3.5%** | **5.5%** | **0.98 / 0.96** | **PASS** |

## How to Run

### 1. Run the Clinical Web App
```bash
pip install -r requirements.txt
python3 app.py
```
Then open `http://localhost:3000` in your browser to enter patient clinical features, compare the winning model against the baseline, and inspect the Linear SHAP feature contributions.

### 2. Run the Full Analysis Notebook
Open `4_fairness_stroke_pipeline.ipynb` in Jupyter or Google Colab (with `healthcare-dataset-stroke-data.csv` in the same folder) and run all cells to reproduce the EDA, confusion matrices, parameter sweeps, and fairness audit.

## Project Files
- `app.py` — Standalone Python web application serving the winning model + Linear SHAP explanations
- `4_fairness_stroke_pipeline.ipynb` — Full EDA, baseline audit, hyperparameter sweeps, and fairness evaluation notebook
- `healthcare-dataset-stroke-data.csv` — Kaggle Stroke Prediction Dataset
- `2_EquiStroke_Final_Report.docx` — Written project report
- `3_EquiStroke_Presentation.pptx` — Defense presentation
- `1_system_link.txt` — Links and submission summary
- `requirements.txt` — Python dependencies

## References
- **Dataset:** Kaggle Stroke Prediction Dataset (`fedesoriano`): https://www.kaggle.com/datasets/fedesoriano/stroke-prediction-dataset
- **Equal Opportunity & Equalized Odds:** Hardt, M., Price, E., & Srebro, N. (2016). *Equality of Opportunity in Supervised Learning*. NeurIPS 2016.
- **Disparate Impact (Four-Fifths Rule):** Feldman, M., Friedler, S. A., Moeller, J., Scheidegger, C., & Venkatasubramanian, S. (2015). *Certifying and Removing Disparate Impact*. KDD 2015 (U.S. EEOC 1978 Guidelines).
- **Fairness Mitigation Taxonomy:** Barocas, S., Hardt, M., & Narayanan, A. (2023). *Fairness and Machine Learning: Limitations and Opportunities* (MIT Press); Bellamy, R. K. E. et al. (2018), *AI Fairness 360* (IBM Research).
- **SMOTE:** Chawla, N. V., Bowyer, K. W., Hall, L. O., & Kegelmeyer, W. P. (2002). *SMOTE: Synthetic Minority Over-sampling Technique*. JAIR, 16, 321–357.
- **Linear SHAP:** Lundberg, S. M., & Lee, S.-I. (2017). *A Unified Approach to Interpreting Model Predictions*. NeurIPS 2017.
- **Age Cutoff (<65 vs. 65+):** World Health Organization (WHO) standard epidemiological threshold for older adults.
