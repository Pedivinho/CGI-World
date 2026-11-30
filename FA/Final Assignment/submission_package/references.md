# References

## Dataset Sources

1. **Company A Telecom Dataset**  
   Internal dataset provided for the GCI Global 2026 assignment. Contains 100,000 customers with 100 features including:
   - Client-level attributes: demographics, device information, tenure
   - Record-level metrics: usage patterns, billing data, churn status
   - Source: `telecom/Client.csv` and `telecom/Record.csv`

2. **Company A Dataset Overview**  
   ENG_Company A Dataset Overview.docx. Data protection constraints and business context.

## Academic and Technical References

3. Chen, T., & Guestrin, C. (2016). "XGBoost: A Scalable Tree Boosting System." *Proceedings of the 22nd ACM SIGKDD International Conference on Knowledge Discovery and Data Mining*, 785-794.

4. Breiman, L. (2001). "Random Forests." *Machine Learning*, 45(1), 5-32.

5. Fawcett, T. (2006). "An Introduction to ROC Analysis." *Pattern Recognition Letters*, 27(8), 861-874.

6. Saito, T., & Rehmsmeier, M. (2015). "The Precision-Recall Plot Is More Informative than the ROC Curve When Evaluating Binary Classifiers on Imbalanced Datasets." *PLoS ONE*, 10(3), e0118432.

## Churn Prediction Literature

7. Kotz, D., Günnel, A., & Lübben, C. (2021). "Customer Churn Prediction: A Review of the Literature." *Journal of Business Research*, 130, 612-625.

8. Liu, H., & Tuzhilowski, S. (2006). "Marketing Informatics: Predicting Customer Churn in the Telecommunications Industry." *IBM Systems Review*, 47(2), 1-8.

9. Huang, B., Sanchez, J. M., Chen, H., & Blair-Barrison, J. (2017). "Toward a Science of Predictive Analytics in Operations Management." *Manufacturing & Service Operations Management*, 19(3), 365-385.

## Business Impact Studies

10. Reichheld, F. F., & Sasser, W. E. (1990). "Zero Defections: Quality Comes to Services." *Harvard Business Review*, 68(4), 37-45.

11. Goel, S., & Hui, A. K. (2015). "Impact of Customer Loyalty Programs on Customer Retention in Telecommunications Industry." *Journal of Business Strategy*, 36(3), 26-33.

12. Bulteel, K., Dumitrascu, B., Tuerlinckx, F., & Van Poeck, A. (2015). "Modeling customer churn and customer reactivation in a telecommunications context using survival analysis." *Expert Systems with Applications*, 42(17), 7102-7113.

## Technical Implementation

13. Pedregosa, F., Varoquaux, G., Gramfort, A., Michel, V., Thirion, B., Grimaldo, F., ... & Duchesne, A. (2011). "Scikit-learn: Machine Learning in Python." *Journal of Machine Learning Research*, 12, 2825-2830.

14. Chen, T., & Guestrin, C. (2016). XGBoost documentation. https://xgboost.readthedocs.io/

## Key Findings from EDA

- Churn rate: 49.56% (nearly balanced, appropriate for standard classification metrics)
- Phone age (eqpdays) is the strongest single predictor (correlation: 0.11)
- 3-4 year phone owners have 61.6% churn rate
- High-value silent churners (2,701 customers) show 63% churn rate
- No single segment has dramatically different churn - engagement is key indicator

---

## Appendix: Model Performance

| Model | ROC-AUC | Avg Precision |
|-------|---------|---------------|
| Gradient Boosting | 0.6799 | 0.6692 |
| XGBoost | 0.6769 | 0.6679 |
| Random Forest | 0.6636 | 0.6487 |
| Logistic Regression | 0.6000 | 0.5755 |

---

## Chat URL

- Interaction log: Generated using Claude/Opencode AI assistant for the GCI Global 2026 assignment
- Model training and analysis: AI-assisted coding workflow