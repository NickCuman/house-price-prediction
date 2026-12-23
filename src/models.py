from sklearn import linear_model
from sklearn.neural_network import MLPRegressor
from xgboost import XGBRegressor
from itertools import product
from sklearn.model_selection import KFold
from sklearn.preprocessing import StandardScaler
import numpy as np
from sklearn import preprocessing


# -- Linear Regression
def create_linear_regressor():
    return linear_model.LinearRegression()

# -- LASSO
def k_fold_cross_validation_LASSO(X_train_and_val, Y_train_and_val, random_state, num_folds = 5):

    alpha_values = np.logspace(0, 6, num = 100)
    param_list = []

    for alpha in alpha_values:
        param_list.append({
            'alpha': alpha,
            'max_iter': 50000,
            'tol': 0.01
    })

    err_train_kfold = np.zeros(len(alpha_values),)
    err_val_kfold = np.zeros(len(alpha_values),)

    kf = KFold(n_splits = num_folds, shuffle=True, random_state=random_state)

     # kfold validation for model selection (k = 5)
    for i, params in enumerate(param_list):

        print(f'#{i+1} Performing k-fold for params = {params}...')

        lasso = linear_model.Lasso(**params)

        for train_index, validation_index in kf.split(X_train_and_val):

            X_train_kfold, X_val_kfold = X_train_and_val[train_index], X_train_and_val[validation_index]
            Y_train_kfold, Y_val_kfold = Y_train_and_val[train_index], Y_train_and_val[validation_index]

            # data scaling: standardize features
            scaler_kfold = preprocessing.StandardScaler().fit(X_train_kfold)
            X_train_kfold_scaled = scaler_kfold.transform(X_train_kfold)
            X_val_kfold_scaled = scaler_kfold.transform(X_val_kfold)

            # learn the model using the training data from the k-fold
            lasso.fit(X_train_kfold_scaled, Y_train_kfold)

            # incremental
            err_train_kfold[i] += (1 - lasso.score(X_train_kfold_scaled, Y_train_kfold))
            err_val_kfold[i] += (1 - lasso.score(X_val_kfold_scaled, Y_val_kfold))

    # compute the mean: estimate of validation losses and errors
    err_train_kfold /= num_folds
    err_val_kfold /= num_folds

    # parameters that minimize the loss
    best_param = param_list[np.argmin(err_val_kfold)]
    print('Best value of the parameters:', best_param)
    print('Min validation error:', np.min(err_val_kfold))

    return best_param

# -- creazione LASSO
def create_Lasso(params):
    return linear_model.Lasso(**params)

# -- RIDGE
def k_fold_cross_validation_RIDGE(X_train_and_val, Y_train_and_val, random_state, num_folds = 5):

    alpha_values = np.logspace(0, 4, num = 100)
    param_list = []

    for alpha in alpha_values:
        param_list.append({
            'alpha': alpha,
            'max_iter': 50000,
            'tol': 0.001
    })

    err_train_kfold = np.zeros(len(alpha_values),)
    err_val_kfold = np.zeros(len(alpha_values),)

    kf = KFold(n_splits = num_folds, shuffle=True, random_state=random_state)

     # kfold validation for model selection (k = 5)
    for i, params in enumerate(param_list):

        print(f'#{i+1} Performing k-fold for params = {params}...')

        ridge = linear_model.Ridge(**params)

        for train_index, validation_index in kf.split(X_train_and_val):

            X_train_kfold, X_val_kfold = X_train_and_val[train_index], X_train_and_val[validation_index]
            Y_train_kfold, Y_val_kfold = Y_train_and_val[train_index], Y_train_and_val[validation_index]

            # data scaling: standardize features
            scaler_kfold = preprocessing.StandardScaler().fit(X_train_kfold)
            X_train_kfold_scaled = scaler_kfold.transform(X_train_kfold)
            X_val_kfold_scaled = scaler_kfold.transform(X_val_kfold)

            # learn the model using the training data from the k-fold
            ridge.fit(X_train_kfold_scaled, Y_train_kfold)

            # incremental
            err_train_kfold[i] += (1 - ridge.score(X_train_kfold_scaled, Y_train_kfold))
            err_val_kfold[i] += (1 - ridge.score(X_val_kfold_scaled, Y_val_kfold))

    # compute the mean: estimate of validation losses and errors
    err_train_kfold /= num_folds
    err_val_kfold /= num_folds

    # parameters that minimize the loss
    best_param = param_list[np.argmin(err_val_kfold)]
    print('Best value of the parameters:', best_param)
    print('Min validation error:', np.min(err_val_kfold))

    return best_param

# -- creazione RIDGE
def create_Ridge(params):
    return linear_model.Ridge(**params)

# -- NEURAL NETWORK
def k_fold_cross_validation_NN(X_train_and_val, Y_train_and_val, random_state, num_folds = 5):

    hidden_layers = [(i,) for i in range(1, 6)]
    # grid of hyperparams
    param_grid = {'hidden_layer_sizes': hidden_layers,
                  'activation': ['identity', 'logistic', 'tanh', 'relu'],
                  'solver': ['lbfgs'],
                  'random_state': [random_state],
                  'max_iter': [1000, 1500, 2000]
                 }

    param_list = [
    {'hidden_layer_sizes': hls, 'activation': act, 'solver': solv, 'random_state': rs, 'max_iter': mit}
    for hls, act, solv, rs, mit in product(
        param_grid['hidden_layer_sizes'],
        param_grid['activation'],
        param_grid['solver'],
        param_grid['random_state'],
        param_grid['max_iter']
    )
    ]

    err_train_kfold = np.zeros(len(param_list),)
    err_val_kfold = np.zeros(len(param_list),)


    kf = KFold(n_splits = num_folds, shuffle=True, random_state=random_state)


    # perform kfold validation for model selection (k = 5)
    for i, params in enumerate(param_list):

        print(f'#{i+1} Performing k-fold for params = {params}...')

        NN_model = MLPRegressor(**params)

        for train_index, validation_index in kf.split(X_train_and_val):

            X_train_kfold, X_val_kfold = X_train_and_val[train_index], X_train_and_val[validation_index]
            Y_train_kfold, Y_val_kfold = Y_train_and_val[train_index], Y_train_and_val[validation_index]

            # data scaling: standardize features
            scaler_kfold = preprocessing.StandardScaler().fit(X_train_kfold)
            X_train_kfold_scaled = scaler_kfold.transform(X_train_kfold)
            X_val_kfold_scaled = scaler_kfold.transform(X_val_kfold)

            # learn the model using the training data from the k-fold
            NN_model.fit(X_train_kfold_scaled, Y_train_kfold)

            # incremental
            err_train_kfold[i] += (1 - NN_model.score(X_train_kfold_scaled, Y_train_kfold))
            err_val_kfold[i] += (1 - NN_model.score(X_val_kfold_scaled, Y_val_kfold))


    # compute the mean: estimate of validation losses and errors for each lam
    err_train_kfold /= num_folds
    err_val_kfold /= num_folds

    # regularization parameters that minimize the loss
    best_param = param_list[np.argmin(err_val_kfold)]
    print('Best value of the parameters:', best_param)
    print('Min validation error:', np.min(err_val_kfold))

    return best_param

# -- creazione Neural Network
def create_NN(params):
    return MLPRegressor(**params)

# -- XGBOOST
def k_fold_cross_validation_XGBOOST(X_train_and_val, Y_train_and_val, random_state, num_folds = 5):

    # grid of hyperparams
    param_grid = {
        'n_estimators': [750, 1000],
        'max_depth': [4, 5, 6],
        'grow_policy': ['depthwise'],
        'random_state': [random_state],
        'learning_rate': [0.03, 0.05, 0.1],
        'subsample': [0.85, 1.0],
        "reg_alpha": [0, 0.1, 1]
}

    param_list = [
    {'n_estimators': estm, 'max_depth': dpt,  'grow_policy': plcy, 'random_state': rs, 'learning_rate': lrn, 'subsample': sub, "reg_alpha": alpha}
    for estm, dpt, plcy, rs, lrn, sub, alpha in product(
        param_grid['n_estimators'],
        param_grid['max_depth'],
        param_grid['grow_policy'],
        param_grid['random_state'],
        param_grid['learning_rate'],
        param_grid['subsample'],
        param_grid['reg_alpha']
    )
    ]

    err_train_kfold = np.zeros(len(param_list),)
    err_val_kfold = np.zeros(len(param_list),)


    kf = KFold(n_splits = num_folds, shuffle=True, random_state=random_state)


    # perform kfold validation for model selection (k = 5)
    for i, params in enumerate(param_list):

        print(f'#{i+1} Performing k-fold for params = {params}...')

        xgboost = XGBRegressor(**params)

        for train_index, validation_index in kf.split(X_train_and_val):

            X_train_kfold, X_val_kfold = X_train_and_val[train_index], X_train_and_val[validation_index]
            Y_train_kfold, Y_val_kfold = Y_train_and_val[train_index], Y_train_and_val[validation_index]


            # learn the model using the training data from the k-fold
            xgboost.fit(X_train_kfold, Y_train_kfold)

            # incremental
            err_train_kfold[i] += (1 - xgboost.score(X_train_kfold, Y_train_kfold))
            err_val_kfold[i] += (1 - xgboost.score(X_val_kfold, Y_val_kfold))


    # compute the mean: estimate of validation losses and errors for each lam
    err_train_kfold /= num_folds
    err_val_kfold /= num_folds

    # regularization parameters that minimize the loss
    best_param = param_list[np.argmin(err_val_kfold)]
    print('Best value of the parameters:', best_param)
    print('Min validation error:', np.min(err_val_kfold))

    return best_param

# -- creazione XGBOOST
def create_xgboost(params):
    return XGBRegressor(**params)