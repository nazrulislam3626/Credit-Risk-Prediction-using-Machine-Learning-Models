<img width="4150" height="2400" alt="6c82721d-2c0a-4129-a056-4496f95f7ca3-0002" src="https://github.com/user-attachments/assets/947050b4-18ea-428e-b160-4eff9b428443" />
<img width="4150" height="2400" alt="6c82721d-2c0a-4129-a056-4496f95f7ca3-0001" src="https://github.com/user-attachments/assets/cdbf7d3c-fa17-49e1-a718-b0c4cdc69340" />
<img width="4150" height="2400" alt="6c82721d-2c0a-4129-a056-4496f95f7ca3-0000" src="https://github.com/user-attachments/assets/977d14a2-939b-4d3a-9187-efd8c7b814e4" />
<img width="4150" height="2400" alt="6c82721d-2c0a-4129-a056-4496f95f7ca3-0006" src="https://github.com/user-attachments/assets/768b6f6b-15b7-4d3d-8dfb-107c3f2e1a67" />
<img width="4150" height="2400" alt="6c82721d-2c0a-4129-a056-4496f95f7ca3-0005" src="https://github.com/user-attachments/assets/3d89aa8a-00f7-4368-b38f-fadc027303ed" />
<img width="4150" height="2400" alt="6c82721d-2c0a-4129-a056-4496f95f7ca3-0004" src="https://github.com/user-attachments/assets/4113deef-b593-403c-b3a8-27d20bfc8f5b" />
<img width="4150" height="2400" alt="6c82721d-2c0a-4129-a056-4496f95f7ca3-0003" src="https://github.com/user-attachments/assets/b482bd46-18b1-4794-95de-515c77d8870a" />
# Credit-Risk-Prediction-using-Machine-Learning-Models
# Credit Risk Prediction using Machine Learning Models

## Project Overview
This project focuses on predicting **credit risk (Good vs Bad borrowers)** using structured financial and demographic data. The objective is to evaluate and compare multiple **machine learning classification models** to identify the most reliable and stable model for credit risk assessment, on the basis of the dataset(https://raw.githubusercontent.com/alicenkbaytop/German-Credit-Risk-Classification/refs/heads/master/german_credit_risk.csv) 

The project follows an **end-to-end applied machine learning workflow**, covering data preprocessing, exploratory data analysis, feature selection, model training, evaluation, and comparison.

---

## Business Context
Credit risk assessment is a critical function in banking and financial institutions. Incorrect classification can lead to:
- Financial losses due to loan defaults
- Reputational and regulatory risks
- Inefficient capital allocation

This project demonstrates how machine learning can support **data-driven credit decision-making**.

---

## Dataset
- **Source:** German Credit Risk Dataset  
- **Observations:** 1,000  
- **Features:** Demographic, financial, and behavioral variables  
- **Target Variable:** `Risk` (Good / Bad credit)

---

## Project Workflow

### 1. Data Loading & Preprocessing
- Loaded data from CSV format
- Removed irrelevant columns
- Handled missing values using **mode imputation**
- Checked and removed duplicate records
- Encoded categorical variables using Label Encoding
- Prepared clean dataset for modeling

---

### 2. Exploratory Data Analysis (EDA)
- Univariate, bivariate, and multivariate analysis
- Visualizations used:
  - Bar charts & pie charts
  - Scatter plots & violin plots
  - Correlation heatmaps
- Identified relationships between borrower attributes and credit risk

---

### 3. Feature Engineering & Selection
- Correlation-based feature importance analysis
- Heatmap visualization of feature relationships
- Attempted Recursive Feature Elimination (RFE) for dimensionality reduction
- Identified key predictors influencing credit risk

---

### 4. Machine Learning Models Implemented
The following models were trained and evaluated:

- Logistic Regression  
- Support Vector Machines (SVC, Linear SVC)  
- k-Nearest Neighbors (KNN)  
- Naive Bayes  
- Perceptron  
- Stochastic Gradient Descent (SGD)  
- Decision Tree Classifier  
- Random Forest  
- Gradient Boosting  
- AdaBoost  
- XGBoost  

---

### 5. Model Evaluation
Models were evaluated using:
- Accuracy
- Precision
- Recall
- F1-Score
- Confusion Matrix
- Mean Squared Error (MSE)
- Training, Testing, and Validation accuracy
- Computational time comparison

---

## Results Summary
- Ensemble models (Random Forest, Gradient Boosting, XGBoost) showed strong performance
- Decision Tree models exhibited overfitting
- Logistic Regression and SVM provided a stable baseline performance
- Best validation accuracy achieved: **~74%**

---

## Key Learnings
- Ensemble methods outperform single classifiers on structured tabular data
- Model interpretability and stability are crucial in financial risk applications
- Accuracy alone is insufficient; precision and recall are essential for credit risk decisions

---

## Tools & Technologies
- Python
- Pandas, NumPy
- Matplotlib, Seaborn
- Scikit-learn
- XGBoost
- Google Colab

- 
## Disclaimer and acknowledgement:
- This project is an applied learning exercise using publicly available datasets(German Credit Risk Dataset)  and is an adaptation of standard methods  as inspired by the mentor, Eng. Golam Rabbany M.Eng in ICT at BUET, WINGS - Institute of Research, Innovation, Incubation( https://wingsiriic.com.bd/).


