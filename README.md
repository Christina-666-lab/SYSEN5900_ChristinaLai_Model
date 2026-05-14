# Technical Specification: Post-Pregnancy Loss Mental Health Risk Model

## 1. Overview
This module is a Gradient Boosting Machine (GBM) classifier designed to predict depression risk (PHQ-9 $\ge$ 10) following pregnancy loss. It is trained on **NHANES (2017-2018)** data to provide early clinical screening.

## 2. Delivery Package
The following serialized files (.pkl) are required for operation:
* `pregnancy_loss_risk_model.pkl`: Trained GBM Classifier.
* `pregnancy_loss_scaler.pkl`: StandardScaler for feature normalization.
* `pregnancy_loss_imputer.pkl`: SimpleImputer for handling missing values.

## 3. Input Specification
The model requires **6 features**. Survey responses must be mapped to the following numerical values before inference:

| Feature ID | Description | Data Type | Mapping / Range |
| :--- | :--- | :--- | :--- |
| `RIDAGEYR` | Patient Age | Integer | Raw value (e.g., 28) |
| `RIDRETH3` | Race/Ethnicity | Integer | 1:White, 2:Black, 3:Asian, 4:Hispanic, 6:Other |
| `DMDEDUC2` | Education | Integer | 1:<9th, 2:9-11th, 3:HS/GED, 4:Some College, 5:College+ |
| `INDFMPIR` | Income-Poverty Ratio | Float | 0.0 – 5.0 (Decimal) |
| `RHQ160` | Total Pregnancies | Integer | Total count of all pregnancies |
| `Pregnancy_Loss_Count`| Loss History | Integer | Total count of miscarriages/stillbirths |

## 4. Output Logic & Risk Categorization
The model outputs a probability score $[0.0, 1.0]$. We recommend the following clinical thresholds:

* **High Risk ($\ge$ 0.6)**: 🚩 **Red Flag**. Trigger referral alert to Nurse Coordinator and log to EHR.
* **Moderate Risk (0.3 – 0.6)**: ⚠️ **Yellow Flag**. Display mental health resources in-app.
* **Low Risk (< 0.3)**: ✅ **Green**. Proceed with standard follow-up.

## 5. Implementation Reference (Python)
```python
import joblib
import pandas as pd

class RiskModel:
    def __init__(self):
        self.model = joblib.load('pregnancy_loss_risk_model.pkl')
        self.scaler = joblib.load('pregnancy_loss_scaler.pkl')
        self.imputer = joblib.load('pregnancy_loss_imputer.pkl')

    def get_risk(self, inputs):
        # 1. Convert to DataFrame
        df = pd.DataFrame([inputs])
        
        # 2. Preprocess (Impute -> Scale)
        processed = self.scaler.transform(self.imputer.transform(df))
        
        # 3. Predict Probability
        score = self.model.predict_proba(processed)[0][1]
        
        # 4. Map Status
        status = "High" if score >= 0.6 else "Moderate" if score >= 0.3 else "Low"
        return {"risk_status": status, "probability": round(float(score), 4)}
```

## 6. Integration Workflow
1.  **Collection**: Patient completes the 6-question screening in the App.
2.  **Inference**: App backend calls the `RiskModel.predict()` function.
3.  **Action**: 
    * If **High**, system triggers the **Referral Coordination Module**.
    * All results are pushed to the **Provider Dashboard** and **EHR**.

