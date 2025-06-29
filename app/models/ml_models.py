from daal4py.sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import Ridge, Lasso
from sklearn.model_selection import GridSearchCV
from sklearn.svm import SVR


class Trainner:
    def __init__(self, feature, label, model=None):
        self.X = feature
        self.y = label
        if model is None:
            self.model = RandomForestRegressor()
        else:
            self.model = model
        self.model = model


    def train(self):
        if isinstance(self.model, RandomForestRegressor):
            param_grid = {
                'n_estimators': [100, 150, 200],
                'max_depth': [10, 15, 20],
                'min_samples_split': [2, 4, 6],
                'min_samples_leaf': [1, 2, 4],
                'random_state': [42]
            }

            model = GridSearchCV(
                RandomForestRegressor(),
                param_grid,
                cv=5,
                scoring='neg_mean_squared_error'
            )

            model.fit(self.X, self.y)

            return model
        else:
            # 根据不同模型类型配置对应的训练逻辑
            if hasattr(self.model, 'get_params'):  # 检查是否为sklearn模型
                if isinstance(self.model, LinearRegression):
                    # 线性回归直接训练
                    self.model.fit(self.X, self.y)
                    
                elif isinstance(self.model, Ridge):
                    # 岭回归训练
                    param_grid = {
                        'alpha': [0.1, 1.0, 10.0],
                        'solver': ['auto', 'ridgecv']
                    }
                    model = GridSearchCV(self.model, param_grid, cv=5, scoring='neg_mean_squared_error')
                    model.fit(self.X, self.y)
                    return model
                    
                elif isinstance(self.model, Lasso):
                    # Lasso回归训练
                    param_grid = {
                        'alpha': [0.01, 0.1, 1.0],
                        'max_iter': [1000, 5000]
                    }
                    model = GridSearchCV(self.model, param_grid, cv=5, scoring='neg_mean_squared_error')
                    model.fit(self.X, self.y)
                    return model
                    
                elif isinstance(self.model, SVR):
                    # 支持向量回归训练
                    param_grid = {
                        'C': [0.1, 1, 10],
                        'epsilon': [0.1, 0.2, 0.5],
                        'kernel': ['linear', 'rbf']
                    }
                    model = GridSearchCV(self.model, param_grid, cv=5, scoring='neg_mean_squared_error')
                    model.fit(self.X, self.y)
                    return model
                   
            # 默认训练方法
            self.model.fit(self.X, self.y)
            return self.model
