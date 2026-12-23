from src.data import load_data
from src.preprocessing import clean_data, prepare_features, calculate_split_sizes, split_set, scale_data
import numpy as np
import pandas as pd
from src.models import (
    create_linear_regressor,
    k_fold_cross_validation_LASSO,
    create_Lasso,
    k_fold_cross_validation_RIDGE,
    create_Ridge,
    k_fold_cross_validation_NN,
    create_NN,
    k_fold_cross_validation_XGBOOST,
    create_xgboost)
from src.evaluation import evaluate_model, create_results_table, find_best_model, evaluate_best_model


def main():
    seed = 42

    # -- carico i dati
    df = load_data("dataset/train_set_kc_house_data.csv")

    # -- pulisco i dati
    df = clean_data(df)

    # -- preparo le features
    X, Y, feature_names, m = prepare_features(df)

    # -- split dei dati
    m_train, m_val, m_test = calculate_split_sizes(m)
    X_train_and_val, X_Test, Y_train_and_val, Y_Test, X_train, X_val, Y_train, Y_val = split_set(X, Y, m, m_train, m_val, m_test)

    # -- scala dei dati
    X_train_scaled, X_val_scaled, X_Test_Scaled, X_train_and_val_scaled = scale_data(X_train, X_val, X_Test, X_train_and_val)

    # -- controllo che i campioni di train, validation e train+validation siano della dimensione corretta
    #print(f'X_train size: {X_train.shape}, Y_train size: {Y_train.shape}')
    #print(f'X_test size: {X_Test.shape}, Y_test size: {Y_Test.shape}')
    #print(f'X_val size: {X_val.shape}, Y_val size: {Y_val.shape}')
    #print(f'X_train_and_val size: {X_train_and_val.shape}, Y_train_and_val size: {Y_train_and_val.shape}')

    # -- controlliamo il lavoro fatto dallo scaler
    #print(f'X_train mean: {np.mean(X_train_scaled)}, X_train std: {np.std(X_train_scaled)}')
    #print(f'X_test mean: {np.mean(X_Test_Scaled)}, X_test std: {np.std(X_Test_Scaled)}')
    #print(f'X_train_and_val mean: {np.mean(X_train_and_val_scaled)}, X_train_and_val std: {np.std(X_train_and_val_scaled)}')

    # creo dizionario per salvare gli errori
    models_and_test_errors = {}

    # -- Linear regression
    LR = create_linear_regressor()

    LR.fit(
        X_train_and_val_scaled,
        Y_train_and_val
    )

    LR_result = evaluate_model(
        LR,
        X_train_and_val_scaled,
        Y_train_and_val,
        X_Test_Scaled,
        Y_Test
    )

    models_and_test_errors["Linear Model"] = {
        "Model": LR,
        **LR_result
    }

    # -- LASSO
    best_Lasso_param = k_fold_cross_validation_LASSO(X_train_and_val, Y_train_and_val, seed)
    final_Lasso_model = create_Lasso(best_Lasso_param)
    final_Lasso_model.fit(X_train_and_val_scaled, Y_train_and_val)
    Lasso_results = evaluate_model(
        final_Lasso_model,
        X_train_and_val_scaled,
        Y_train_and_val,
        X_Test_Scaled,
        Y_Test
    )

    models_and_test_errors["LASSO"] = {
        "Model": final_Lasso_model,
        **Lasso_results
    }

    # -- RIDGE
    best_ridge_param = k_fold_cross_validation_RIDGE(X_train_and_val, Y_train_and_val, seed)
    final_ridge_model = create_Ridge(best_ridge_param)
    final_ridge_model.fit(X_train_and_val_scaled, Y_train_and_val)
    ridge_results = evaluate_model(
        final_ridge_model,
        X_train_and_val_scaled,
        Y_train_and_val,
        X_Test_Scaled,
        Y_Test
    )

    models_and_test_errors["RIDGE"] = {
        "Model": final_ridge_model,
        **ridge_results
    }

    # -- Neural Network
    best_nn_param = k_fold_cross_validation_NN(X_train_and_val, Y_train_and_val, seed)
    final_nn_model = create_NN(best_nn_param)
    final_nn_model.fit(X_train_and_val_scaled, Y_train_and_val)
    nn_results = evaluate_model(
        final_nn_model,
        X_train_and_val_scaled,
        Y_train_and_val,
        X_Test_Scaled,
        Y_Test
    )

    models_and_test_errors["NN"] = {
        "Model": final_nn_model,
        **nn_results
    }

    # -- XGBOOST
    best_xgb_param = k_fold_cross_validation_XGBOOST(X_train_and_val, Y_train_and_val, seed)
    final_xgb_model = create_xgboost(best_xgb_param)
    final_xgb_model.fit(X_train_and_val, Y_train_and_val)
    xgb_results = evaluate_model(
        final_xgb_model,
        X_train_and_val,
        Y_train_and_val,
        X_Test,
        Y_Test
    )

    models_and_test_errors["XGB"] = {
        "Model": final_xgb_model,
        **xgb_results
    }

    results = create_results_table(models_and_test_errors)
    print(results)

    best_model, best_model_name = find_best_model(models_and_test_errors)

    print("-----------------------------")
    print("TEST MIGLIOR MODELLO SU DATI NUOVI")

    # -- carico i dati
    test_data = load_data("dataset/test_set_kc_house_data.csv")

    # -- pulisco i dati
    test_data = clean_data(test_data)

    # -- preparo le features
    X_data_test, Y_data_test, feature, samples = prepare_features(test_data)

    # -- test del miglior modello
    best_model_results = evaluate_best_model(
        best_model,
        best_model_name,
        X_data_test,
        Y_data_test
    )
    #print(best_model_results)



if __name__ == "__main__":
    main()