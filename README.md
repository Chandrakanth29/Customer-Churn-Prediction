# 📉 Customer Churn Prediction

A customer churn classification project using the IBM Telco Customer Churn dataset. The notebook compares Logistic Regression and Random Forest using a leakage-safe preprocessing workflow.

## Technologies
- Python, Pandas
- Matplotlib, Seaborn
- Scikit-learn (Pipelines, ColumnTransformer, imputation, scaling, one-hot encoding, classification)

## Workflow
1. Load the IBM Telco Customer Churn dataset.
2. Remove the customer identifier and convert the target to binary values.
3. Split raw features into training and test sets before fitting preprocessing.
4. Fit numeric imputation/scaling and categorical imputation/one-hot encoding inside each model pipeline.
5. Train Logistic Regression and Random Forest.
6. Evaluate on the held-out test set using accuracy, classification reports, and a confusion matrix.
7. Export held-out test predictions to `churn_predictions.csv`.

## Leakage prevention
All learned preprocessing is inside each Scikit-learn Pipeline. The imputers, scaler, and encoder are fitted only on the training partition when `fit` is called. The test partition is transformed using those fitted training-only objects. Unknown categories are handled with `OneHotEncoder(handle_unknown="ignore")`.

## Dataset
Download the IBM Telco Customer Churn dataset from [Kaggle](https://www.kaggle.com/datasets/blastchar/telco-customer-churn), save it as `churn_data.csv`, and place it beside the notebook. The dataset is not included in this repository.

## Run
```bash
pip install -r requirements.txt
jupyter notebook Customer_Churn_Prediction.ipynb
```

Run all cells from top to bottom. The notebook creates the `images/` directory and saves the churn distribution, confusion matrix, and held-out predictions.

## Important
The previous preprocessing sequence fitted transformations before the train/test split. This has been corrected. Previous performance figures should not be treated as validated results; rerun the notebook with the dataset to obtain fresh leakage-safe metrics.

## License
MIT License.

## Author
Chandrakanth Dahima
