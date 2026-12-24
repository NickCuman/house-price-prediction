# House Price Prediction – Machine Learning Model Comparison

Click per:
🇮🇹 [![Italiano](https://img.shields.io/badge/Italiano-README-263238?style=plastic)](README.md)

This project, initially developed and tested using Jupyter Notebook and later organized into Python modules, focuses on predicting house prices through the application of different Machine Learning algorithms.

The models considered are:

- Linear Regression
- LASSO
- RIDGE
- Neural Network
- XGBoost

The models are trained and evaluated through a structured process involving data preparation, hyperparameter tuning using K-Fold Cross-Validation, and performance evaluation on data not used during training.

The ultimate goal is to identify the model with the best predictive performance and assess its generalization capability on an independent dataset.

## 1. Project Structure

```text
house_pricing_prediction/
│
├── main.py
├── requirements.txt
├── test_experiments.ipynb
├── README.md
├── README_EN.md
├── .gitignore
│
├── dataset/
│   ├── train_set_kc_house_data.csv
│   └── test_set_kc_house_data.csv
│
└── src/
    ├── data.py
    ├── evaluation.py
    ├── models.py
    └── preprocessing.py
```

### 1.1 **main.py**
The main file containing the project's execution workflow:
1. Data loading;
2. Data preprocessing and splitting;
3. Hyperparameter tuning using K-Fold Cross-Validation;
4. Model training;
5. Model evaluation on the test set;
6. Selection of the best-performing model;
7. Final evaluation of the selected model on a second independent dataset.

## 1.2 **data.py**

Contains the `load_data()` function, which reads a CSV file and returns the data as a DataFrame.

## 1.3 **preprocessing.py**

Data preprocessing involves the following operations:

- Dataset cleaning and preparation;
- Extraction of features and the target variable;
- Splitting the data into training, validation, and test sets;
- Feature scaling for models that require it: the scaler is fitted exclusively on the training data and then applied to the validation and test sets, avoiding data leakage.

## 1.4 **models.py**

Contains the functions related to the different models used in the project. For each model, the following functions are defined:

- A function for K-Fold Cross-Validation;
- A function for creating the model using the specified parameters.

For example, the Ridge model includes `k_fold_cross_validation_RIDGE(...)` and `create_Ridge(params)`, where `params` represents the hyperparameters identified through K-Fold Cross-Validation.

## 1.5 **evaluation.py**

Several metrics are used to evaluate model performance, mainly provided by the scikit-learn (`sklearn`) library. These metrics allow prediction accuracy to be assessed from different perspectives.

The metrics considered are:

| Metric | Full name | Description |
|---|---|---|
| **R²** | R-squared | Measures the model's ability to explain the variability in the data. |
| **MAE** | Mean Absolute Error | Measures the average absolute difference between predicted and observed values. |
| **RMSE** | Root Mean Squared Error | Measures the square root of the mean squared error, penalizing larger errors more heavily. |
| **MAPE** | Mean Absolute Percentage Error | Measures the average absolute prediction error as a percentage. |
| **95th percentile of absolute error** | 95th Percentile Absolute Error | Indicates the value below which 95% of the absolute errors fall. |

MAE, RMSE, and MAPE are calculated using the `_mean_absolute_error_`, `_mean_squared_error_`, and `_mean_absolute_percentage_error_` functions available in `sklearn.metrics`.

For R², higher values indicate better performance, whereas for MAE, RMSE, MAPE, and the 95th percentile of absolute error, lower values indicate smaller prediction errors.

## 2. Original Notebook

The `test_experiments.ipynb` file contains the initial version of the project, developed entirely within a single Jupyter Notebook.

During development, the code was subsequently reorganized into several Python modules to improve the project's organization, readability, and maintainability.

The modular implementation, executed through `main.py`, represents the **final version** of the project.

## 3. **Dataset**

The project uses the King County House Sales dataset, originally available on Kaggle (https://www.kaggle.com/harlfoxem/housesalesprediction). The data, provided during a university course, contains information about property sales recorded in King County, United States, between May 2014 and May 2015.

The original dataset is distributed under the CC0 (Public Domain) license. The files used in this project were provided during the university course and retain the original source as their reference.

The main dataset (`train_set_kc_house_data`) consists of one target variable (Y) and 18 features (X), including the property's year of construction, number of floors, and other housing characteristics.

It is divided into:

- _Training + Validation_: used to train the models and select hyperparameters through K-Fold Cross-Validation.

- _Test_: kept separate during the training phase and used to compare model performance.

After selecting the best model, a second independent dataset (`test_set_kc_house_data`) is used to evaluate its performance on data not used in the previous stages.

## 4. Preprocessing

The _preprocessing_ phase focuses on preparing the data before training the models.

In particular, the following operations are performed: dataset cleaning and preparation, separation of the explanatory variables (X) from the target variable (Y), and splitting the data into the different sets required for model training and evaluation.

The main dataset is therefore organized into _training set_, _validation set_, and _test set_, keeping the latter separate during the training and hyperparameter selection stages.

## 5. **Scaling**
Feature scaling is performed using `preprocessing.StandardScaler()` for models that benefit from it, such as Linear Regression, LASSO, Ridge, and Neural Network.

To avoid data leakage, the scaler is always fitted exclusively on the data used for training. During K-Fold Cross-Validation, the scaler is fitted only on the training data of each fold and then applied to that fold's validation data. This ensures that information from the validation data is not used during the training process.

After cross-validation and hyperparameter selection, the model is retrained on the training data, and the scaler is used to transform the test data. The scaler is never fitted using the test set.

XGBoost does not require feature scaling and is therefore trained using unscaled data.

If the best model is one that requires scaling, the second independent dataset is transformed using the scaler previously fitted on the training data. The scaler is not fitted again on the second dataset.

## 6. **Execution**

To run the project, navigate to the project's root directory and execute:

```bash
python main.py
```
The main.py file contains the program's entry point:

`if __name__ == "__main__"`:
    `main()`

This statement ensures that `main()` is executed when main.py is run directly.


## 7. **Dependencies**

The main libraries used in the project are:

- numpy
- pandas
- scikit-learn
- xgboost

The dependencies can be installed using:

```bash
pip install -r requirements.txt
```
where `requirements.txt` contains the list of required libraries.

## 8. Installation and Reproducing the Project
To reproduce the project, you can download the repository directly from GitHub or clone it using Git.

**1. Download the repository**

- **Clone the repository**

Open the terminal and run:

``` bash
git clone <URL_DEL_REPOSITORY>
```

- **Download the repository**

Alternatively, you can download the repository by selecting Code → Download ZIP directly from the GitHub page.

**2. Navigate to the project directory**
``` bash
cd house-price-prediction
```

**3. Install the dependencies**

Make sure Python is installed, then install the required libraries using:
``` bash
pip install -r requirements.txt
```

**4. Run the project**

From the project's root directory, execute:
``` bash
python main.py
```

## 9. **Results**

### 9.1 Model Comparison

After training and hyperparameter optimization through K-Fold Cross-Validation, the five models are compared using the test set from the main dataset.

As described in Section 1.5, performance is evaluated using R², MAE, RMSE, MAPE, and the 95th percentile of absolute error.

The following table summarizes the results obtained:

The best model is selected based on the Test Error value, calculated as (1 - R²). A lower value indicates better predictive performance.

Based on the results, XGBoost achieves the best performance, with a Test Error of 0.124 and an R² of 0.876.

It is important to highlight that this result remains unchanged when considering the other evaluation metrics: XGBoost maintains the best performance regardless of the metric used for comparison. This confirms the consistency of the result and the model's stronger predictive ability compared with the other alternatives analyzed.

| Model | R² | MAE (€) | RMSE (€) | MAPE (%) | P95 (€) |
|---|---:|---:|---:|---:|---:|
| Linear Regression | 0.707 | 119,922.792 | 186,764.918 | 24.027 | 322,598.032 |
| LASSO | 0.713 | 117,899.360 | 184,827.069 | 23.489 | 322,136.864 |
| RIDGE | 0.710 | 118,387.445 | 185,805.239 | 23.596 | 328,962.729 |
| Neural Network | 0.802 | 98,778.191 | 153,823.719 | 19.320 | 319,946.957 |
| **XGBoost** | **0.876** | **66,081.016** | **121,696.341** | **12.142** | **231,076.447** |

**NOTE:** It is important to highlight that the result remains unchanged when considering the other evaluation metrics: XGBoost maintains the best performance regardless of the metric used for comparison. This confirms the consistency of the result and the model's stronger predictive ability compared with the other alternatives analyzed.

### 9.2 Evaluation on an Independent Dataset

After selecting XGBoost as the best-performing model, its predictive ability is evaluated on a second independent dataset (`test_set_kc_house_data`), which was not used during the previous training and model comparison stages.

The following table shows the results:

| Model | Test Error | R² | MAE (€) | RMSE (€) | MAPE (%) |
|---|---:|---:|---:|---:|---:|
| **XGBoost** | **0.126** | **0.874** | **70,161.852** | **121,236.087** | **13.496** |

The results obtained on the independent dataset are consistent with those achieved on the main test set. XGBoost maintains a high R² value and similar error metrics, indicating good generalization ability on data not previously used by the model.





















