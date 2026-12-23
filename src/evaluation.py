import numpy as np
import pandas as pd
from sklearn import preprocessing

from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    mean_absolute_percentage_error
)

def evaluate_model(model, X_train, Y_train, X_test, Y_test):
    # Training error
    train_error = 1 - model.score(X_train, Y_train)

    # Test / Generalization error
    test_error = 1 - model.score(X_test, Y_test)

    # Predizioni
    Y_pred = model.predict(X_test)

    # R²
    r2 = 1 - test_error

    # MAE
    mae = mean_absolute_error(Y_test, Y_pred)

    # RMSE
    rmse = np.sqrt(
        mean_squared_error(Y_test, Y_pred)
    )

    # MAPE
    mape = mean_absolute_percentage_error(
        Y_test,
        Y_pred
    ) * 100

    # Errore assoluto
    errors = np.abs(Y_test - Y_pred)

    # 95° percentile dell'errore assoluto
    p95 = np.percentile(errors, 95)

    return {
        "Test_error": test_error,
        "R2": r2,
        "MAE": mae,
        "RMSE": rmse,
        "MAPE": mape,
        "P95": p95
    }

def evaluate_best_model(model, model_name, X, Y):
    # XGBoost non necessita dello scaling
    if model_name != "XGB":
        X = scaler.transform(X)

    # Test / Generalization error
    test_error = 1 - model.score(X, Y)

    # Predizioni
    Y_pred = model.predict(X)

    # R²
    r2 = 1 - test_error

    # MAE
    mae = mean_absolute_error(Y, Y_pred)

    # RMSE
    rmse = np.sqrt(
        mean_squared_error(Y, Y_pred)
    )

    # MAPE
    mape = mean_absolute_percentage_error(
        Y,
        Y_pred
    ) * 100

    # Errore assoluto
    errors = np.abs(Y - Y_pred)

    # 95° percentile dell'errore assoluto
    p95 = np.percentile(errors, 95)

    print("-----------------")
    print("BEST MODEL")
    print(f"Model           : {model_name}")
    print(f"Test Error      : {test_error:.3f}")
    print(f"R²              : {r2:.3f}")
    print(f"MAE             : {mae:,.3f} €")
    print(f"RMSE            : {rmse:,.3f} €")
    print(f"MAPE            : {mape:,.3f} %")

    return {
        "Test_error": test_error,
        "R2": r2,
        "MAE": mae,
        "RMSE": rmse,
        "MAPE": mape,
        "P95": p95
    }


def create_results_table(errors_dict):
    results = pd.DataFrame.from_dict(
        errors_dict,
        orient="index"
    ).drop(columns="Model")

    results = results.rename(columns={
        "Test_error": "Test error",
        "MAE": "MAE (€)",
        "RMSE": "RMSE (€)",
        "MAPE": "MAPE (%)",
        "P95": "P95 (€)"
    })

    results.index.name = "Modello"
    results = results.reset_index()
    results = results.round(3)

    return results

def find_best_model(models):
    model_name = min(
        models,
        key=lambda model: models[model]["Test_error"]
    )
    best_model = models[model_name]["Model"]
    print("Best Model: ", model_name)
    return best_model, model_name