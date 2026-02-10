Project Title: Credit Card Fraud Detection using Logistic Regression.
Dataset: mlg-ulb/creditcardfraud from Kaggle.
This project implements a machine learning model to detect fraudulent credit card transactions using the mlg-ulb/creditcardfraud dataset from Kaggle.

Key Features:
Data Scaling: Used RobustScaler to handle outliers in transaction amounts.

Imbalance Handling: Utilized class_weight='balanced' in Logistic Regression to account for the rare occurrence of fraud (0.17% of data).

Performance: Focused on Recall to ensure maximum detection of fraudulent activities.

How to Run:
Install dependencies: pip install -r requirements.txt

Run the script: python3 main.py
## Model Performance
![Confusion Matrix](confusion_matrix.png)

As shown in the matrix, the model successfully identified 90 out of 98 fraudulent transactions (92% recall), which is critical for minimizing financial loss.

Results: Mention that your model achieved high recall (catching 90 out of 98 fraud cases in the test set).

