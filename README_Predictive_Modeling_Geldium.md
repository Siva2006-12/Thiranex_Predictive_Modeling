# Credit Delinquency Prediction Using Machine Learning

## 1. Project Overview

This project develops and evaluates a supervised machine learning model to predict whether a customer has a delinquent account, using financial attributes, credit behaviour, employment information, and recent payment history.

The selected algorithm is **Logistic Regression**, a binary classification model that produces probability estimates for the delinquent class.

This project was completed as part of a Data Science internship task at **Thiranex EduTech LLP**.

> **Important result:** The current model achieved a test ROC-AUC of **0.4479**, which is below the 0.50 random-ranking baseline. The project therefore documents a working modelling and evaluation pipeline, but the current model is **not suitable for real credit or collections decisions** without further investigation and improvement.

## 2. Problem Statement

Financial institutions need to identify customers who may be at risk of delinquency. This project uses historical customer information to estimate the likelihood of a delinquent account.

The target column is `Delinquent_Account`:

- `0` — Non-delinquent
- `1` — Delinquent

The model is intended for analytical exploration and learning. It should not be used to make or automate real lending, collections, or customer-treatment decisions.

## 3. Dataset Description

The project uses a public copy of a customer delinquency dataset:

**Dataset source:** [Taranjeet022 / Delinquency-Prediction](https://github.com/Taranjeet022/Delinquency-Prediction)  
**Original filename at the public source:** `Delinquency_prediction_dataset_1.csv`  
**Filename used in this project:** `Geldium_Delinquency_Dataset.csv`  
**Dataset dimensions:** 500 rows × 19 columns.

The dataset contains customer financial and behavioural attributes, including:

| Feature | Description |
|---|---|
| `Customer_ID` | Customer identifier |
| `Age` | Customer age |
| `Income` | Annual income |
| `Credit_Score` | Credit score |
| `Credit_Utilization` | Credit utilization |
| `Missed_Payments` | Missed payments in the previous 12 months |
| `Delinquent_Account` | Binary target variable |
| `Loan_Balance` | Outstanding loan balance |
| `Debt_to_Income_Ratio` | Debt-to-income ratio |
| `Employment_Status` | Employment category |
| `Account_Tenure` | Length of the active account |
| `Credit_Card_Type` | Credit card category |
| `Location` | Customer location |
| `Month_1` to `Month_6` | Monthly payment status |

The target distribution is imbalanced:

| Class | Meaning | Records | Share |
|---|---|---:|---:|
| 0 | Non-delinquent | 420 | 84% |
| 1 | Delinquent | 80 | 16% |
| **Total** | | **500** | **100%** |

The dataset contains missing values in `Income` (39), `Credit_Score` (2), and `Loan_Balance` (29). No exact duplicate rows or duplicate customer IDs were found.

The CSV is a third-party public copy matching the supplied dataset schema. It is not represented as a direct download from Thiranex.

## 4. Tools and Libraries

- Python
- Jupyter Notebook
- Pandas
- NumPy
- Matplotlib
- Seaborn
- Scikit-learn

## 5. Data Cleaning and Preprocessing

The preprocessing workflow was implemented using Scikit-learn pipelines so that imputation, scaling, and encoding are fitted on training data rather than on the full dataset.

1. **Exploration:** Inspected the shape, column data types, summary statistics, missing values, duplicate records, categorical values, payment-history categories, and target distribution.
2. **Working copy:** Created `data_model` from the original DataFrame so the raw data remained unchanged.
3. **Text standardization:** Trimmed surrounding whitespace and converted categorical text values to lowercase.
4. **Employment labels:** Standardized `EMP` to `employed`, combining it with the existing `Employed` and `employed` entries.
5. **Duplicate checks:** Checked exact duplicate rows and duplicate customer IDs. Neither was present.
6. **Feature selection:** Excluded `Customer_ID`, `Age`, and `Location` from the model inputs. `Location` was retained separately for a group-level review of predictions. `Delinquent_Account` was used as the target.
7. **Numerical preprocessing:** Missing numerical feature values were imputed using the median and the values were standardized using `StandardScaler`.
8. **Categorical preprocessing:** Missing categorical feature values were imputed using the most frequent category. Categorical features, including the six monthly payment-status columns, were encoded using `OneHotEncoder`.
9. **Class imbalance:** Used `class_weight='balanced'` in Logistic Regression to give additional weight to the minority class during training.
10. **Train-test split:** Used a stratified 80:20 split with `random_state=42`, resulting in 400 training records and 100 test records.

The model uses 15 input columns before one-hot encoding: seven numerical features and eight categorical features (employment status, credit card type, and six monthly payment-history fields).

## 6. Model Development

### Logistic Regression

Logistic Regression was selected because the target is binary and the model provides probability estimates that can be inspected and interpreted.

The model was implemented as a Scikit-learn `Pipeline` combining:

- A `ColumnTransformer` for numerical and categorical preprocessing.
- `LogisticRegression(class_weight='balanced', max_iter=2000, random_state=42)` as the classifier.

The model was fitted on the training data. `predict_proba()` was used to obtain the probability of class `1` (delinquent).

### Decision Threshold

The initial decision threshold was `0.5`:

- Probability greater than or equal to `0.5` → predicted class `1`.
- Probability below `0.5` → predicted class `0`.

## 7. Model Evaluation

The model was evaluated on the held-out test set using accuracy, precision, recall, F1-score, specificity, confusion matrices, and ROC-AUC.

### 7.1 Default Threshold — 0.5

Confusion matrix (rows are actual classes; columns are predicted classes, ordered `0`, `1`):

```text
[[41, 43],
 [ 9,  7]]
```

- True negatives: 41
- False positives: 43
- False negatives: 9
- True positives: 7

### 7.2 Optimal Threshold

A separate validation split was created from the training data: 300 records for model fitting and 100 records for threshold selection.

The threshold was selected by maximizing Youden's J statistic:

`Youden's J = True Positive Rate - False Positive Rate`

The selected validation threshold was **0.3367**.

Confusion matrix on the held-out test set:

```text
[[21, 63],
 [ 6, 10]]
```

- True negatives: 21
- False positives: 63
- False negatives: 6
- True positives: 10

### 7.3 Performance Comparison

| Metric | Default threshold (0.5) | Optimal threshold (0.3367) |
|---|---:|---:|
| Accuracy | 0.4800 | 0.3100 |
| Precision | 0.1400 | 0.1370 |
| Recall | 0.4375 | 0.6250 |
| F1-score | 0.2121 | 0.2247 |
| Specificity | 0.4881 | 0.2500 |
| ROC-AUC | 0.4479 | 0.4479 |

**Interpretation:**

- The selected threshold increased recall from 0.4375 to 0.6250. It identified 10 of the 16 delinquent customers in the test set, compared with 7 at the default threshold.
- This increase came with more false positives: 63 non-delinquent customers were classified as delinquent at the selected threshold, compared with 43 at the default threshold.
- Accuracy and specificity decreased at the selected threshold.
- ROC-AUC remained 0.4479 because ROC-AUC evaluates the ranking of the continuous probability scores and does not change when only the classification threshold is changed.

### 7.4 ROC-AUC Finding

The test ROC-AUC was **0.4479**. This is below 0.50, the random-ranking reference level. It indicates that the current model does not distinguish the two classes reliably on the held-out test set.

The result should not be described as good, acceptable, or production-ready. Further investigation is needed before any practical use.

## 8. Feature Coefficient Analysis

The notebook extracted Logistic Regression coefficients and ranked features by absolute coefficient magnitude.

Some of the largest absolute coefficients in the fitted model were:

| Encoded feature | Coefficient |
|---|---:|
| `Credit_Card_Type_standard` | -0.6081 |
| `Month_1_late` | -0.4254 |
| `Month_4_on-time` | -0.4117 |
| `Month_4_late` | 0.3833 |
| `Month_1_on-time` | 0.2733 |

The numerical variables were standardized, and categorical variables were one-hot encoded. Coefficients describe associations on these transformed features relative to the encoder's reference categories; they do not establish causation. Given the weak test ROC-AUC, these coefficients should be treated as exploratory rather than reliable business explanations.

## 9. Fairness Review by Location

`Location` was not used as a model input. It was retained separately to compare actual and predicted delinquency rates across locations at the selected threshold.

| Location | Test customers | Actual delinquency rate | Predicted delinquency rate |
|---|---:|---:|---:|
| Chicago | 20 | 0.100 | 0.600 |
| Houston | 14 | 0.143 | 0.857 |
| Los Angeles | 26 | 0.231 | 0.808 |
| New York | 17 | 0.118 | 0.765 |
| Phoenix | 23 | 0.174 | 0.652 |

These differences warrant further investigation. The group sizes are small, and this table alone cannot establish whether the model is fair or unfair. More representative data and additional fairness metrics would be required before drawing conclusions.

## 10. Visualizations

The notebook creates and saves the following chart files in the repository root:

### ROC Curve

![ROC Curve](roc_curve.png)

### Confusion Matrix Comparison

![Confusion Matrix Comparison](confusion_matrix_comparison.png)

### Logistic Regression Feature Coefficients

![Feature Coefficients](feature_coefficients.png)

## 11. Limitations and Ethical Considerations

- The dataset contains 500 records, so estimates may be unstable and may not generalize to a larger customer population.
- The target is imbalanced: only 16% of records are delinquent.
- The test ROC-AUC of 0.4479 indicates weak discrimination; the current model should not be used for real decisions.
- The threshold chosen using Youden's J is a statistical selection, not a business-approved threshold. A real application would need explicit costs for false negatives and false positives.
- Location-level rates are based on small test groups and should be interpreted cautiously.
- Historical customer data may contain selection bias or proxy bias.
- Model predictions should support human review, not independently determine lending, collections, or customer treatment.
- Further validation, fairness testing, model diagnostics, and possible alternative models are needed.

## 12. Project Structure

```text
Thiranex_Predictive_Modeling/
├── README.md
├── Geldium_Delinquency_Dataset.csv
├── Predictive_Modeling_Geldium.ipynb
├── roc_curve.png
├── confusion_matrix_comparison.png
└── feature_coefficients.png
```

## 13. How to Run the Project

Install the required libraries:

```bash
pip install pandas numpy matplotlib seaborn scikit-learn jupyter
```

Open the project folder in Jupyter Notebook, open `Predictive_Modeling_Geldium.ipynb`, and run the cells in order.

The files are kept in the repository root. The notebook should load the dataset using `pd.read_csv("Geldium_Delinquency_Dataset.csv")` and save the charts in the same folder using these filenames: `roc_curve.png`, `confusion_matrix_comparison.png`, and `feature_coefficients.png`.

## 14. Conclusion

This project implements a complete introductory binary-classification workflow using Logistic Regression, including data exploration, preprocessing, probability prediction, confusion matrix analysis, ROC-AUC evaluation, threshold selection, coefficient inspection, and a location-based review of predictions.

The current model's test ROC-AUC of 0.4479 shows that its predictive performance is inadequate. The most important outcome of this project is therefore not a claim of successful delinquency prediction, but the demonstration of an end-to-end modelling and evaluation process and the identification of issues that must be addressed before the model could be considered for practical use.
