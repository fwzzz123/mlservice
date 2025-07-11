from sklearn.linear_model import LinearRegression, Ridge, Lasso, SGDRegressor
from xgboost import XGBRegressor
from sklearn.model_selection import GridSearchCV
from sklearn.metrics import mean_squared_error
from sklearn.ensemble import RandomForestRegressor


class Trainner:
    def __init__(self, feature, label, model_name=None, params=None):
        self.X = feature
        self.y = label
        self.model_name = model_name
        self.params = params

    def train_with_user_params(self):
        """使用用户提供的参数训练模型"""

        X = self.X
        y = self.y
        model_name = self.model_name
        model_params = self.params

        models_to_train = []
        evaluation_results = []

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

            evaluation_results.append({
                'model_name': name,
                'r2_score': score,
                'mse': mse,
                'params': model.get_params()
            })

            if score > best_score:
                best_score = score
                best_model = model
                best_model_name = name

        metrics = {
            'r2_score': best_score,
            'mse': mean_squared_error(y, best_model.predict(X))
        }

        return {
            'best_model_name': best_model_name,
            'best_model': best_model,
            'model_name': model_name,
            'metrics': metrics,
            'evaluation_results': evaluation_results

        }

    def train_with_default_params(self):
        """使用系统默认参数训练模型"""
        X = self.X
        y = self.y
        model_name = self.model_name

        models_to_train = [
            ('Linear', SGDRegressor()),
            ('Ridge', Ridge()),
            ('RandomForest', RandomForestRegressor()),
            ('XGBoost', XGBRegressor())
        ]

        evaluation_results = []
        best_model = None
        best_score = float('-inf')
        best_model_name = ''

        # 循环遍历模型，进行训练
        for name, model in models_to_train:
            if name == 'Linear':
                model.fit(X, y)
            else:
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

            evaluation_results.append({
                'model_name': name,
                'r2_score': score,
                'mse': mse,
                'params': model.get_params()
            })

            if score > best_score:
                best_score = score
                best_model = model
                best_model_name = name


        metrics = {
            'r2_score': best_score,
            'mse': mean_squared_error(y, best_model.predict(X))
        }

        return {
            'best_model_name': best_model_name,
            'best_model': best_model,
            'model_name': model_name,
            'metrics': metrics,
            'evaluation_results': evaluation_results
        }

    def get_default_param_grid(self, model_name):
        """获取默认参数网格"""
        if model_name == 'Ridge':
            return {
                'alpha': [0.1, 1.0, 10.0],
                'solver': ['auto', 'svd', 'cholesky', 'lsqr', 'sparse_cg', 'sag', 'saga']
            }
        elif model_name == 'RandomForest':
            return {
                'n_estimators': [100, 200, 300],
                'max_depth': [10, 20, 30],
                'min_samples_split': [2, 5, 10],
                'min_samples_leaf': [1, 2, 4]
            }
        elif model_name == 'XGBoost':
            return {
                'n_estimators': [50, 100, 150],
                'learning_rate': [0.01, 0.1, 0.2],
                'max_depth': [3, 5, 7],
                'min_child_weight': [1, 3, 5]
            }
        return {}



