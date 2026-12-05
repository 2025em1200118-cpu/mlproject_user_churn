# Drift report - simulated shift

Rows analysed: **1057**  
Features in ALERT: **3**, WARN: **1**  
Prediction-score PSI: **0.1648**  
Retraining triggered: **True**

| Feature | Type | PSI | KS p-value | Missing rate | Status |
|---|---|---|---|---|---|
| PaymentMethod | categorical | 1.9183 | None | 0.0 | ALERT |
| MonthlyCharges | numeric | 1.1131 | 0.0 | 0.0 | ALERT |
| tenure | numeric | 0.3306 | 0.0 | 0.0 | ALERT |
| Contract | categorical | 0.1029 | None | 0.0 | WARN |
| TotalCharges | numeric | 0.008 | 0.85364 | 0.0019 | OK |
| MultipleLines | categorical | 0.0055 | None | 0.0 | OK |
| PhoneService | categorical | 0.0028 | None | 0.0 | OK |
| StreamingTV | categorical | 0.0028 | None | 0.0 | OK |
| OnlineBackup | categorical | 0.0022 | None | 0.0 | OK |
| TechSupport | categorical | 0.0022 | None | 0.0 | OK |
| StreamingMovies | categorical | 0.0018 | None | 0.0 | OK |
| DeviceProtection | categorical | 0.0014 | None | 0.0 | OK |
| Dependents | categorical | 0.0013 | None | 0.0 | OK |
| InternetService | categorical | 0.0013 | None | 0.0 | OK |
| OnlineSecurity | categorical | 0.0008 | None | 0.0 | OK |
| Partner | categorical | 0.0002 | None | 0.0 | OK |
| gender | categorical | 0.0001 | None | 0.0 | OK |
| PaperlessBilling | categorical | 0.0001 | None | 0.0 | OK |
| SeniorCitizen | categorical | 0.0 | None | 0.0 | OK |
