# Titanic Survival Prediction 

![Titanic](https://img.shields.io/badge/Titanic%20Survival%20Prediction-1E90FF?style=for-the-badge&logo=databricks&logoColor=white)
![Python](https://img.shields.io/badge/Python-3.8+-blue?style=for-the-badge&logo=python)
![Kaggle](https://img.shields.io/badge/Kaggle-Competition-20BEFF?style=for-the-badge&logo=kaggle&logoColor=white)
![Machine Learning](https://img.shields.io/badge/Machine%20Learning-FF6B6B?style=for-the-badge&logo=ai&logoColor=white)
![Scikit-learn](https://img.shields.io/badge/ML-Scikit--learn-orange?style=for-the-badge&logo=scikit-learn)
![EDA](https://img.shields.io/badge/EDA-Exploratory%20Data%20Analysis-8E44AD?style=for-the-badge)
![Cross Validation](https://img.shields.io/badge/Cross%20Validation-5--Fold-2ECC71?style=for-the-badge)
![ROC AUC](https://img.shields.io/badge/ROC--AUC-Evaluation-F39C12?style=for-the-badge)
![Kaggle Score](https://img.shields.io/badge/Kaggle%20Accuracy-79.45%25-success?style=for-the-badge)


**Titanic Survival Prediction** is a Kaggle machine learning project that predicts which passengers survived the Titanic disaster using structured data and a robust ML pipeline. The model achieved a **79.45% accuracy on the official Kaggle leaderboard submission**.

---

## 📌 Repository Description

A machine learning classification project using feature engineering, preprocessing pipelines, stratified cross-validation, threshold tuning, and rigorous evaluation on the Kaggle Titanic dataset.

---

## 🧠 Project Overview

The goal of this project is to build a model that accurately predicts **passenger survival** from the Titanic dataset. It demonstrates:

✔ Feature engineering  
✔ Leakage-safe preprocessing pipelines  
✔ Stratified cross-validation  
✔ ROC curve and AUC evaluation  
✔ Confusion matrix  
✔ Threshold tuning for better classification decisions  
✔ Kaggle submission and leaderboard ranking

---

## 📁 Dataset

This project uses the **Titanic dataset** from Kaggle:

| File | Description |
|------|-------------|
| `train.csv` | Training data with target labels |
| `test.csv` | Unlabeled test data for submission |
| `gender_submission.csv` | Example submission format |

---

## 🛠️ Feature Engineering

The following custom features were created:

| Feature | Description |
|---------|-------------|
| **Title** | Extracted from passenger `Name` |
| **FamilySize** | `SibSp + Parch + 1` |
| **IsAlone** | Whether the passenger was alone |
| **HasCabin** | Whether the passenger has cabin information |
| **Grouped Age Imputation** | Age imputed by median of `(Sex, Pclass)` |

---

## ⚙️ Preprocessing & Pipeline

The model uses a **single sklearn Pipeline** containing:

- Custom feature engineering
- Group-wise age imputer
- ColumnTransformer for numeric & categorical data
- Standard scaling
- OneHot encoding
- Logistic Regression classifier with `class_weight='balanced'`

This ensures the model is safe from data leakage and reproducible in cross-validation.

---

## 📊 Model Evaluation

Evaluation includes:

✔ Stratified 5-fold cross-validation  
✔ ROC curve & ROC-AUC score  
✔ Confusion matrix  
✔ Accuracy, Precision, Recall, F1-Score

The pipeline also performs **threshold tuning** instead of using a default 0.5 decision boundary.

---

## 📊 Metrics Summary (Validation + Submission)

| Metric | Result |
|--------|--------|
| ROC-AUC (CV) | ~0.86 |
| Kaggle Submission Accuracy | **79.45%** |
| Best Tuned Threshold | ~0.67* |

\* Exact threshold determined via cross-validated grid search.

---

## 🧪 Exploratory Data Analysis (EDA)

Some minimal EDA was done before modeling:

```
# Survival distribution
train_df['Survived'].value_counts(normalize=True)

# Survival by sex
train_df.groupby('Sex')['Survived'].mean()

# Survival by Pclass
train_df.groupby('Pclass')['Survived'].mean()

# Missing age vs survival
train_df['Age'].isna().groupby(train_df['Survived']).mean()
````

These help understand early survival trends and missing data behavior.

---

## 🧾 Submission (Kaggle)

Here’s how final predictions are generated and saved:

```
pipeline.fit(X, y)

test_proba = pipeline.predict_proba(X_test_final)[:,1]
test_pred = (test_proba >= best_t).astype(int)

submission = pd.DataFrame({
    "PassengerId": test_ids,
    "Survived": test_pred
})

submission.to_csv("submission.csv", index=False)
```

Upload **submission.csv** to Kaggle to get the accuracy score.


---

## 📦 Requirements


Typical dependencies:

```
pandas
numpy
scikit-learn
matplotlib
seaborn
```

---

## 🚀 How to Run

Clone the repository:

```
git clone https://github.com/MuhammadUsman-Khan/Titanic-Survival-Prediction.git
cd Titanic-Survival-Prediction
```

Start the notebook:

```
jupyter notebook
```


## 💡 Future Improvements

Here are some suggestions to strengthen the model:

* Try tree-based models (Random Forest, Gradient Boosting, XGBoost)
* Perform hyperparameter tuning (GridSearchCV / RandomizedSearchCV)
* Analyze feature importance
* Calibrate predicted probabilities
* Deploy a simple web interface for live prediction

---

## 🧑‍💻 Author

**Muhammad Usman Khan**

Data Scientist & BS Artificial Intelligence Student

🔗 GitHub: [https://github.com/MuhammadUsman-Khan](https://github.com/MuhammadUsman-Khan)
