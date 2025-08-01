# Autism Prediction using Machine Learning

## Project Overview

This project aims to predict Autism Spectrum Disorder (ASD) in individuals using a machine learning approach. The primary goal is to develop a classification model that can accurately predict whether an individual has ASD based on a set of features.

## Repository Contents

* `Autism Prediction using Machine Learning.ipynb`: The main Jupyter Notebook containing all the code for this project. It includes data loading, exploratory data analysis (EDA), data preprocessing, model training, hyperparameter tuning, and final evaluation.
* `train.csv`: The dataset used to train and test the machine learning models.
* `encoder.pkl`: A serialized file containing the `LabelEncoder` object. This encoder was used to transform categorical features into numerical format during data preprocessing. It is essential for making predictions on new, unseen data using the trained model.
* `best_model.pkl`: The final, optimized machine learning model saved as a pickle file. This model was selected after a rigorous process of cross-validation and hyperparameter tuning, demonstrating the best performance on the training data.

## Key Insights from the Notebook

The following are the key steps and findings from the analysis:

* **Data Preparation**: The initial dataset was loaded and inspected for missing values and data types.
* **Data Cleaning**: Missing values in the `ethnicity` and `relation` columns were handled by replacing them with a custom category, such as "Others".
* **Exploratory Data Analysis (EDA)**:
    * Univariate analysis revealed the distribution of numerical and categorical features.
    * It was identified that the target variable (`Class/ASD`) has a significant class imbalance, with more instances of `0` (non-ASD) than `1` (ASD).
    * Few outliers were detected in the `age` and `result` columns. These outliers were handled by replacing them with the median values of their respective columns to prevent them from negatively impacting model performance.
* **Data Preprocessing**:
    * Categorical features were converted to numerical representations using `LabelEncoder`. The encoder object has been saved to `encoder.pkl` for future use.
    * The class imbalance in the target variable was addressed using the **SMOTE (Synthetic Minority Oversampling Technique)** algorithm on the training data.
* **Model Training & Evaluation**:
    * Three tree-based machine learning models were trained: **Decision Tree**, **Random Forest**, and **XGBoost**.
    * A 5-fold cross-validation was performed to evaluate the baseline performance of each model.
    * **RandomizedSearchCV** was used to tune the hyperparameters of each model.
    * The **Random Forest** model with optimized hyperparameters achieved the highest cross-validation accuracy and was selected as the final model. It is saved as `best_model.pkl`.
    * The final model was evaluated on the unseen test set, achieving an accuracy of **82.5%**.


## Dependencies

The following Python libraries are required to run the notebook:
* `pandas`
* `numpy`
* `matplotlib`
* `seaborn`
* `scikit-learn`
* `imblearn`
* `xgboost`
