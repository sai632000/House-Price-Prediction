# -*- coding: utf-8 -*-
"""
Created on Sat Oct  3 11:13:50 2026

@author: Sai Kumar
"""
# import required libraries
import argparse
import os
from datetime import datetime
from pathlib import Path
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.datasets import fetch_california_housing
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.svm import SVR
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error
import mlflow

BASE_DIR = Path(__file__).resolve().parent
img_dir = BASE_DIR / "images"
def run_id():
    return f"run-{datetime.now().strftime('%Y%m%d%H%M%S')}"


def parse_args():
    p = argparse.ArgumentParser("House Prediction Model")
    p.add_argument("--dataset_path", default="DataSets/Housing_prices.csv", help="Path to CSV (default: data/wine_sample.csv)")
    p.add_argument("--experiment", default="house-price-prediction", help="MLflow experiment name")
    p.add_argument("--run", default=run_id(), help="MLflow run name (default: run id will be generated)")
    p.add_argument("--test-size", type=float, default=0.2, help="Test split fraction (default: 0.2)")
    p.add_argument("--random-state", type=int, default=42, help="Random seed (default: 42)")
    p.add_argument("--kernel", type=str, default="rbf", help="Type of Kernel for SVR (default: rbf)")
    p.add_argument("--C", type=int, default=10, help="C value for SVR (default: 10)")
    p.add_argument("--epsilon", type=float, default=0.5, help="Epsilon param for SVR (default: 0.5)")
    p.add_argument("--gamma", type=int, default=1, help="gamma param for SVR (default: 1)")
    return p.parse_args()

def fetch_dataset(path):
    #dataset_main = fetch_california_housing(as_frame=True)
    #dataset = pd.DataFrame(dataset_main['data'])
    #dataset['MedHouseVal'] = pd.DataFrame(dataset_main['target'])
    dataset = pd.read_csv(path)
    sample_size = len(dataset)
    print(f"Size of Dataset: {sample_size}")
    mlflow.log_param("sample_size", sample_size)
    return dataset

def split_train_test(dataset, test_size, random_state):
    mlflow.log_param("test_size", test_size)
    mlflow.log_param("random_state", random_state)
    X = (dataset.drop('MedHouseVal', axis=1)).values
    y = dataset['MedHouseVal'].values
    y= y.reshape(len(y),1)
    scaler_X = StandardScaler()
    scaler_y = StandardScaler()
    X = scaler_X.fit_transform(X)
    y = scaler_y.fit_transform(y)
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=test_size, random_state=random_state)
    mlflow.log_param("train_data_size", len(X_train))
    mlflow.log_param("test_data_size", len(X_test))
    return (X_train, X_test, y_train, y_test)

def train_model(X_train, y_train, kernel, C, epsilon, gamma):
    mlflow.log_param("model_used", "Support Vector Regression")
    mlflow.log_param("kernel", kernel)
    mlflow.log_param("C", C)
    mlflow.log_param("epsilon", epsilon)
    mlflow.log_param("gamma", gamma)
    regressor = SVR(kernel = kernel, C=C, epsilon=epsilon, gamma=gamma)
# param_grid = {
#     "kernel": ["linear", "rbf"],
#     "C": [0.1, 1, 10, 100, 1000],
#     "epsilon": [0.01, 0.1, 0.2, 0.5],
#     "gamma": ["scale", "auto", 0.01, 0.1, 1]
# }
# grid_search = GridSearchCV(regressor, 
#                            param_grid,
#                            cv=5,
#                            scoring='r2',
#                            n_jobs=-1)
# grid_search.fit(X_train, y_train)
# best_accuracy = grid_search.best_score_
# best_parameters = grid_search.best_params_
# regressor = grid_search.best_estimator_
# print(f"Best Score R2: {best_accuracy} \nBest Parameters: {best_parameters} \nBest Model: {regressor}")
    regressor.fit(X_train, y_train)
    return regressor

def plot(x, y, title, xlabel, ylabel, img_path):
    plt.scatter(x, y)
    plt.title(title)
    plt.xlabel(xlabel)
    plt.ylabel(ylabel)
    #plt.show()
    plt.savefig(img_path)
    #mlflow.log_artifact(img_path)

def main():
    args = parse_args()
    tracking_uri = os.getenv("MLFLOW_TRACKING_URI", "http://localhost:7006")
    mlflow.set_tracking_uri(tracking_uri)
    mlflow.set_experiment(args.experiment)
    with mlflow.start_run(run_name=args.run) as run:
        data = fetch_dataset(args.dataset_path)
        X_train, X_test, y_train, y_test = split_train_test(dataset=data, test_size=args.test_size, random_state=args.random_state)
        regressor = train_model(X_train=X_train, y_train=y_train, kernel=args.kernel, C=args.C, epsilon=args.epsilon, gamma=args.gamma)
        y_train_preds = regressor.predict(X_train)
        y_test_preds = regressor.predict(X_test)
        print(f'Predictions on trained Data:\n {np.concatenate((y_train.reshape(len(y_train),1), y_train_preds.reshape(len(y_train_preds),1)),1)}')
        print(f'Predictions on test Data:\n {np.concatenate((y_test.reshape(len(y_test),1), y_test_preds.reshape(len(y_test_preds),1)),1)}')
        print("----------------------------------------")
        r2_score_train = r2_score(y_train, y_train_preds)
        r2_score_test = r2_score(y_test, y_test_preds)
        mlflow.log_metric("train_r2_score", r2_score_train)
        mlflow.log_metric("test_r2_score", r2_score_test)
        print(f'R2 score on trained Data: {r2_score_train:.2f}')
        print(f'R2 score on test Data: {r2_score_test:.2f}')
        print("----------------------------------------")
        mae_train = mean_absolute_error(y_train, y_train_preds)
        mae_test = mean_absolute_error(y_test, y_test_preds)
        mlflow.log_metric("train_mae_score", mae_train)
        mlflow.log_metric("test_mae_score", mae_test)
        print(f'Mean Absolute Error on trained Data: {mae_train:.2f}')
        print(f'Mean Absolute Error on test Data: {mae_test:.2f}')
        print("----------------------------------------")
        mse_train = mean_squared_error(y_train, y_train_preds)
        mse_test = mean_squared_error(y_test, y_test_preds)
        mlflow.log_metric("train_mse_score", mse_train)
        mlflow.log_metric("test_mse_score", mse_test)
        print(f'Mean Squared Error on trained Data: {mse_train:.2f}')
        print(f'Mean Squared Error on test Data: {mse_test:.2f}')
        residuals_on_train = y_train - y_train_preds.reshape(len(y_train_preds),1)
        residuals_on_test = y_test - y_test_preds.reshape(len(y_test_preds),1)
        plot(x=y_train_preds, y=residuals_on_train, title="Residual Plot b/w y_train_preds vs Residuals on trained data",
            xlabel="y_train_preds",
            ylabel="Residuals on Train data",
            img_path=f"{img_dir}/training_residual_plot.jpeg")
        plot(x=y_test_preds, y=residuals_on_test, title="Residual Plot b/w y_test_preds vs Residuals on test data",
                xlabel="y_test_preds",
                ylabel="Residuals on Test data",
                img_path=f"{img_dir}/test_residual_plot.jpeg")

if __name__ == "__main__":
    main()