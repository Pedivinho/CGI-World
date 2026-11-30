# CGI-World

## Final Assignment Work

### Customer Churn Prediction Project

**Project**: GCI Global 2026 Customer Retention Assignment

**Objective**: Develop a churn prediction model to identify silent churners in a telecom customer base and quantify business impact.

**Key Results**:
- **Best Model**: Gradient Boosting Classifier
- **Performance**: ROC-AUC = 0.6799, Average Precision = 0.6692
- **Target Segment**: High-Value Silent Churners (2,701 customers, 63% churn rate)
- **Business Impact**: $1.6M protected revenue at 37:1 ROI

**Repository Structure**:
```
FA/
├── Final Assignment/
│   ├── Customer_Retention_Presentation_pptx (15 slides, visually polished)
│   ├── submission_package/
│   │   ├── Customer_Retention_Presentation.pptx
│   │   ├── churn_analysis_notebook.ipynb
│   │   ├── references.md
│   │   ├── telecom_churn.db
│   │   └── ml_model_artifacts.pkl
│   └── churn_analysis_notebook.ipynb (analysis and visualization)
```

**Files for Submission**:
- `FA/Final Assignment/churn_analysis_notebook.ipynb` - Analysis notebook with full EDA, model training, and results
- `FA/Final Assignment/submission_package/Customer_Retention_Presentation.pptx` - Final 15-slide professional presentation
- `FA/Final Assignment/submission_package/Customer_Churn_Prediction_Report.pdf` - Explanatory report with screenshots

**Model Comparison**:
| Model | ROC-AUC | Avg Precision |
|-------|---------|---------------|
| Gradient Boosting | 0.6799 | 0.6692 |
| XGBoost | 0.6769 | 0.6679 |
| Random Forest | 0.6636 | 0.6487 |
| Logistic Regression | 0.6000 | 0.5755 |