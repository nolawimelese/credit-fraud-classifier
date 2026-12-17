from pathlib import Path

import numpy as np
import pandas as pd

from sklearn.model_selection import train_test_split, StratifiedKFold, RepeatedStratifiedKFold
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix
from sklearn.pipeline import make_pipeline

from matplotlib import pyplot as plt
import seaborn as sns

# reading data
data = pd.read_csv('creditcard.csv')
random_state = 42

# splitting features & labels
y = data['Class']
X = data.drop(columns = 'Class')

# splitting train test splits
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size = 0.2, stratify = y, random_state=random_state)


def plot_model(matrix):
    plt.figure(figsize=(10,7))
    sns.heatmap(matrix, annot=True, fmt='d', xticklabels=['Not Fraud', 'Fraud'], 
                yticklabels=['Not Fraud', 'Fraud'])
    plt.title('Confusion Matrix')
    plt.xlabel('Predicted Value')
    plt.ylabel('True Values')
    plt.show()


# dedicated pipeline
scaler_pipeline = StandardScaler()
model_pipeline = LogisticRegression()

pipeline = make_pipeline(scaler_pipeline, model_pipeline)

# Example using Repeated Stratified K-Fold, n=5 

cv = RepeatedStratifiedKFold(n_splits=5, n_repeats=3, random_state=random_state)
cv.split(X_train, y_train)

precision_list = []
recall_list = []
i = 1

for train_idx, valid_idx in cv.split(X_train, y_train):

    X_fold_train = X_train.iloc[train_idx]
    y_fold_train = y_train.iloc[train_idx]

    X_fold_valid = X_train.iloc[valid_idx]
    y_fold_valid = y_train.iloc[valid_idx]

    pipeline.fit(X_fold_train, y_fold_train)

    fold_probs = pipeline.predict_proba(X_fold_valid)
    fold_fraud_probs = fold_probs[:,1]

    fold_pred = (fold_fraud_probs >= 0.5).astype(int)

    fold_conf_matrix = confusion_matrix(y_fold_valid, fold_pred)

    precision = fold_conf_matrix[1][1]/(fold_conf_matrix[1][1] + fold_conf_matrix[0][1]) 
    recall = fold_conf_matrix[1][1]/(fold_conf_matrix[1][1] + fold_conf_matrix[1][0]) 

    precision_list.append(precision)
    recall_list.append(recall)

print(f"Precision Average: {sum(precision_list)/len(precision_list):.2f}")
print(f"Precision Standard Deviation: {np.std(precision_list):.2f}")

print(f"Recall Average: {sum(recall_list)/len(recall_list):.2f}")
print(f"Recall Standard Deviation: {np.std(recall_list):.2f}")
