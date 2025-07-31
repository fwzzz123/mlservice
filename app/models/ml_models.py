from sklearn.linear_model import LinearRegression, Ridge, Lasso, SGDRegressor
from xgboost import XGBRegressor
from sklearn.model_selection import GridSearchCV, train_test_split
from sklearn.metrics import mean_squared_error
from sklearn.ensemble import RandomForestRegressor
import numpy as np


class Trainner:
    def __init__(self, feature, label, model_name=None, params=None, is_use_grid=1):
        self.X = feature
        self.y = label
        self.model_name = model_name
        self.params = params
        self.is_use_grid = is_use_grid

    def train_with_user_params(self):
        """使用用户提供的参数训练模型"""

        # 划分测试集 和 训练集
        X_train, X_test, y_train, y_test = train_test_split(self.X, self.y, test_size=0.2, random_state=42)
        X = X_train
        y = y_train

        model_name = self.model_name
        model_params = self.params

        models_to_train = []
        models_to_save = {}
        evaluation_results = {}

        # 检查并准备线性模型
        if 'Linear' in model_params:
            linear_model = SGDRegressor(
                learning_rate=model_params['Linear']['learning_rate'],
                eta0=model_params['Linear']['eta0'],
                max_iter=model_params['Linear']['max_iter'],
                tol=model_params['Linear']['tol']
            )
            models_to_train.append(('Linear', linear_model))

        # 检查并准备岭回归模型
        if 'Ridge' in model_params:
            ridge_model = Ridge(
                alpha=model_params['Ridge']['alpha'],
                max_iter=model_params['Ridge']['max_iter'],
                tol=model_params['Ridge']['tol']
            )
            models_to_train.append(('Ridge', ridge_model))

        # 检查并准备随机森林模型
        if 'RandomForest' in model_params:
            rf_model = RandomForestRegressor(
                n_estimators=model_params['RandomForest']['n_estimators'],
                max_depth=model_params['RandomForest']['max_depth'],
                min_samples_split=model_params['RandomForest']['min_samples_split'],
                min_samples_leaf=model_params['RandomForest']['min_samples_leaf'],
                max_features=model_params['RandomForest']['max_features'],
                random_state=42
            )
            models_to_train.append(('RandomForest', rf_model))

        # 检查并准备XGBoost模型
        if 'XGBoost' in model_params:
            xgb_model = XGBRegressor(
                n_estimators=model_params['XGBoost']['n_estimators'],
                learning_rate=model_params['XGBoost']['learning_rate'],
                max_depth=model_params['XGBoost']['max_depth'],
                min_child_weight=model_params['XGBoost']['min_child_weight'],
                gamma=model_params['XGBoost']['gamma'],
                subsample=model_params['XGBoost']['subsample'],
                colsample_bytree=model_params['XGBoost']['colsample_bytree'],
                random_state=42
            )
            models_to_train.append(('XGBoost', xgb_model))

        # 训练所有模型并评估
        best_model = None
        best_score = float('-inf')
        best_model_name = ''

        for name, model in models_to_train:
            model.fit(X, y)
            score = model.score(X, y)  # R2 score
            mse = mean_squared_error(y, model.predict(X))
            # 测试集评分
            score_test = model.score(X_test, y_test)
            mse_test = mean_squared_error(y_test, model.predict(X_test))

            # 获取模型对应的参数设置
            params_list = list(self.get_default_params(name).keys())
            params_of_model = model.get_params()
            result_params = {key: params_of_model.get(key) for key in params_list}

            evaluation_results[name] = {
                'model_name': name,
                'r2_score': score,
                'mse': mse,
                'mse_test': mse_test,
                'r2_score_test': score_test,
                'params': result_params,
                'pre_data': model.predict(X_test).tolist(),
                'true_data': y_test.tolist()
            }

            models_to_save[name] = {
                'model': model,
                'metrics': {
                    'r2_score': score,
                    'test_r2': score_test,
                    'mse': mse,
                    'test_mse': mse_test
                }
            }

            if score > best_score:
                best_score = score
                best_model_name = name

        return {
            'best_model_name': best_model_name,
            'model_name': model_name,
            'evaluation_results': evaluation_results,
            'models_to_save': models_to_save
        }

    def train_with_default_params(self):
        """使用系统默认参数训练模型"""
        X_train, X_test, y_train, y_test = train_test_split(self.X, self.y, test_size=0.2, random_state=42)
        X = X_train
        y = y_train
        model_name = self.model_name

        if self.is_use_grid == 1:
            models_to_train = [
                ('Linear', SGDRegressor()),
                ('Ridge', Ridge()),
                ('RandomForest', RandomForestRegressor()),
                ('XGBoost', XGBRegressor())
            ]

            evaluation_results = {}
            models_to_save = {}
            best_score = float('-inf')
            best_model_name = ''

            # 循环遍历模型，进行训练
            for name, model in models_to_train:
                print(f"Training {name} model...")

                # 使用GridSearchCV进行参数调优
                param_grid = self.get_default_param_grid(name)
                gs = GridSearchCV(
                    model,
                    param_grid,
                    cv=5,
                    scoring='neg_mean_squared_error'
                )
                gs.fit(X, y)
                model = gs.best_estimator_

                score = model.score(X, y)  # R2 score
                mse = mean_squared_error(y, model.predict(X))
                score_test = model.score(X_test, y_test)
                mse_test = mean_squared_error(y_test, model.predict(X_test))

                # 获取模型对应的参数设置
                params_list = list(self.get_default_params(name).keys())
                params_of_model = model.get_params()
                result_params = {key: params_of_model.get(key) for key in params_list}

                evaluation_results[name] = {
                    'model_name': name,
                    'r2_score': score,
                    'mse': mse,
                    'mse_test': mse_test,
                    'r2_score_test': score_test,
                    'params': result_params,
                    'pre_data': model.predict(X_test).tolist(),
                    'true_data': y_test.tolist()
                }

                models_to_save[name] = {
                    'model': model,
                    'metrics': {
                        'r2_score': score,
                        'test_r2': score_test,
                        'mse': mse,
                        'test_mse': mse_test
                    }
                }

                if score > best_score:
                    best_score = score
                    best_model_name = name

            return {
                'best_model_name': best_model_name,
                'model_name': model_name,
                'evaluation_results': evaluation_results,
                'models_to_save': models_to_save
            }
        else:
            models_to_train = []
            evaluation_results = {}
            models_to_save = {}

            # 检查并准备线性模型
            model_params = self.get_default_params('Linear')
            linear_model = SGDRegressor(
                learning_rate=model_params['learning_rate'],
                eta0=model_params['eta0'],
                max_iter=model_params['max_iter'],
                tol=model_params['tol']
            )
            models_to_train.append(('Linear', linear_model))

            # 检查并准备岭回归模型
            model_params = self.get_default_params('Ridge')
            ridge_model = Ridge(
                alpha=model_params['alpha'],
                max_iter=model_params['max_iter'],
                tol=model_params['tol']
            )
            models_to_train.append(('Ridge', ridge_model))

            # 检查并准备随机森林模型
            model_params = self.get_default_params('RandomForest')

            rf_model = RandomForestRegressor(
                n_estimators=model_params['n_estimators'],
                max_depth=model_params['max_depth'],
                min_samples_split=model_params['min_samples_split'],
                min_samples_leaf=model_params['min_samples_leaf'],
                max_features=model_params['max_features'],
                random_state=42
            )
            models_to_train.append(('RandomForest', rf_model))

            # 检查并准备XGBoost模型
            model_params = self.get_default_params('XGBoost')

            xgb_model = XGBRegressor(
                n_estimators=model_params['n_estimators'],
                learning_rate=model_params['learning_rate'],
                max_depth=model_params['max_depth'],
                min_child_weight=model_params['min_child_weight'],
                gamma=model_params['gamma'],
                subsample=model_params['subsample'],
                colsample_bytree=model_params['colsample_bytree'],
                random_state=42
            )
            models_to_train.append(('XGBoost', xgb_model))

            # 训练所有模型并评估
            best_score = float('-inf')
            best_model_name = ''

            for name, model in models_to_train:
                # 训练最终模型以计算MSE
                model.fit(X, y)
                score = model.score(X, y)
                mse = mean_squared_error(y, model.predict(X))
                score_test = model.score(X_test, y_test)
                mse_test = mean_squared_error(y_test, model.predict(X_test))
                # 获取模型对应的参数设置
                params_list = list(self.get_default_params(name).keys())
                params_of_model = model.get_params()
                result_params = {key: params_of_model.get(key) for key in params_list}

                evaluation_results[name] = {
                    'model_name': name,
                    'r2_score': score,
                    'mse': mse,
                    'mse_test': mse_test,
                    'r2_score_test': score_test,
                    'params': result_params,
                    'pre_data': model.predict(X_test).tolist(),
                    'true_data': y_test.tolist()
                }

                models_to_save[name] = {
                    'model': model,
                    'metrics': {
                        'r2_score': score,
                        'test_r2': score_test,
                        'mse': mse,
                        'test_mse': mse_test
                    }
                }

                if score > best_score:
                    best_score = score
                    best_model_name = name

            return {
                'best_model_name': best_model_name,
                'model_name': model_name,
                'evaluation_results': evaluation_results,
                'models_to_save': models_to_save
            }
    @staticmethod
    def get_default_param_grid(model_name):
        """获取默认参数网格"""
        if model_name == 'Ridge':
            return {
                'alpha': [0.01, 0.1, 1.0, 10.0],
                'solver': ['auto'],
                'max_iter': [1000, 2000, 5000],
            }
        elif model_name == 'RandomForest':
            return {
                'n_estimators': [50, 100, 150],
                'max_depth': [5, 10, 30],
                'min_samples_split': [2, 5],
                'min_samples_leaf': [1, 2]
            }
        elif model_name == 'XGBoost':
            return {
                'n_estimators': [200],
                'learning_rate': [0.01, 0.1, 0.2],
                'max_depth': [3, 5, 7],
                'gamma': [0.1, 0.2],
                'subsample': [0.6, 0.8, 1.0]
                # 'colsample_bytree': [0.8, 0.9, 1.0]
            }
        elif model_name == 'Linear':
            return {
                # 定义SGDRegressor的参数网格
                'max_iter': [1000, 1500, 2000],
                'eta0': [0.01, 0.1, 0.2],
                'learning_rate': ['constant']
            }
        return {}
    @staticmethod
    def get_default_params(model_name):
        """获取默认参数"""
        if model_name == 'Ridge':
            return {
                'alpha': 0.01,
                'solver': 'auto',
                'max_iter': 2000,
                'tol': 1e-4
            }
        elif model_name == 'RandomForest':
            return {
                'n_estimators': 100,
                'max_depth': 10,
                'min_samples_split': 2,
                'min_samples_leaf': 1,
                'max_features': 'log2'
            }
        elif model_name == 'XGBoost':
            return {
                'n_estimators': 100,
                'learning_rate': 0.1,
                'max_depth': 3,
                'min_child_weight': 1,
                'gamma': 0,
                'subsample': 0.8,
                'colsample_bytree': 0.8
            }
        elif model_name == 'Linear':
            return {
                'max_iter': 1000,
                'tol': 1e-4,
                'eta0': 0.01,
                'learning_rate': 'constant'
            }



