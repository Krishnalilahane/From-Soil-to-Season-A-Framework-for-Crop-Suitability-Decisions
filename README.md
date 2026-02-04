# 🌾 From Soil to Season  
### A Data-Driven Framework for Crop Suitability Decisions

---

## Overview
Crop selection is increasingly difficult due to climate variability, declining soil quality, and inconsistent yield outcomes. Farmers often rely on historical practices or partial information, which no longer reflects present environmental conditions.

This project builds a **data-driven crop suitability framework** by integrating **soil nutrients, climate behaviour, and yield performance** into a single analytical pipeline. The objective is not just high classification accuracy, but **decision support that reflects real agricultural constraints**.

---

## Why This Project?
Most crop recommendation systems:
- Rely only on soil nutrient values
- Ignore yield performance and climate variability
- Produce recommendations without insight into *why* a crop is suggested

This project was chosen to address these limitations by:
- Combining **multiple agricultural data sources**
- Comparing models instead of assuming one is optimal
- Analysing **what actually drives crop suitability**
- Keeping the system interpretable and practical

---

## Research Questions
1. Does combining soil, climate, and yield data improve crop suitability decisions?
2. Do optimisation techniques significantly outperform standard models?
3. Which features consistently influence crop classification across crops?
4. Are misclassifications random, or agronomically meaningful?

---

## Dataset
The final modelling dataset was created by integrating:

- **ICAR Crop Recommendation Dataset**  
  (N, P, K, temperature, humidity, pH, rainfall, crop label)

- **Open-Meteo Climate Data**  
  Monthly temperature averages and variability (temperature range)

- **Eurostat Yield Statistics**  
  Normalised as a yield z-score (`yield_z`) to capture productivity trends

**Final dataset size:**  
- 1,697 samples  
- 14 input features + crop label

---

## Features Used
- Soil nutrients: `N`, `P`, `K`
- Climate indicators: `temperature`, `humidity`, `rainfall`, `temp_range`
- Soil condition: `pH`
- Productivity signal: `yield_z`

---

## Models Evaluated
- Random Forest (baseline)
- Genetic Algorithm–Optimised Random Forest (GA-RF)
- XGBoost (benchmark)

XGBoost achieved the highest raw accuracy, but **GA-RF was selected** as the primary model due to its balance of performance and interpretability.

---

## Model Performance (Test Set)

### GA-Optimised Random Forest (Selected Model)
- **Accuracy:** 99.12%
- **Macro Precision:** 99.13%
- **Macro Recall:** 99.06%
- **Macro F1-Score:** 99.09%

### XGBoost (Best Accuracy)
- **Accuracy:** 99.71%
- **Macro F1-Score:** 99.70%

---

## Key Findings
- Yield behaviour (`yield_z`) and climate variability (`temp_range`) were more influential than individual soil nutrients.
- Genetic Algorithm optimisation produced marginal gains, showing that **feature design mattered more than hyperparameter tuning**.
- Misclassifications occurred mainly between agronomically similar crops, indicating structured decision boundaries rather than random error.
- The model captures **real agricultural trade-offs**, not just statistical patterns.

---

## Tools & Libraries
- Python 3.10
- pandas, numpy
- scikit-learn
- DEAP (Genetic Algorithm)
- XGBoost
- SHAP, LIME
- Matplotlib, Seaborn

---

## Project Outputs
- Confusion matrix for crop-level error analysis
- Global feature importance analysis
- Instance-level explanation for individual recommendations
- Full academic report (PDF)
- Reproducible notebook export

---

## Future Scope
- Region-specific crop advisory systems
- Seasonal planning tools for farmers
- Integration with real-time weather APIs
- Policy-level analysis for climate-resilient agriculture

---

## Author
Krishnali Lahane  
MSc Data Analytics  
National College of Ireland
krishnalilahane2002@gmail.com
