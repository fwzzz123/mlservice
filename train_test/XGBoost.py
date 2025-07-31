import numpy as np
import pandas as pd
# import matplotlib.pyplot as plt
import xgboost as xgb
from sklearn.ensemble import RandomForestRegressor
from sklearn.feature_selection import SelectFromModel
from sklearn.model_selection import train_test_split, GridSearchCV, KFold
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.impute import KNNImputer

# # 设置中文显示
# plt.rcParams["font.family"] = ["SimHei", "WenQuanYi Micro Hei", "Heiti TC"]
# plt.rcParams["axes.unicode_minus"] = False  # 解决负号显示问题


# 1. 读取数据
data = pd.read_excel("./data04.xlsx")
print("原始数据预览：")
print(data.head())

# 2. 数据预处理
# 分离特征和目标变量
X = data.drop(columns=['absolute_open_flow_init'])
y = data['absolute_open_flow_init']

# 处理缺失值 - 使用KNN填充
numeric_features = X.select_dtypes(include=['number']).columns.tolist()
imputer = KNNImputer(n_neighbors=5)
X_imputed = pd.DataFrame(
    imputer.fit_transform(X[numeric_features]),
    columns=numeric_features,
    index=X.index
)

# 处理重复值
duplicate_mask = data.duplicated()
if duplicate_mask.sum() > 0:
    print(f"删除了 {duplicate_mask.sum()} 条重复数据")
    X_imputed = X_imputed[~duplicate_mask]
    y = y[~duplicate_mask]

# 3. 特征工程
def feature_selection(X, y, n_features=None):
    """特征选择"""
    if n_features is None:
        n_features = min(5, X.shape[1])  # 默认选择10个特征或全部特征

    # 使用随机森林的特征重要性进行选择
    selector = SelectFromModel(
        RandomForestRegressor(n_estimators=100, random_state=42),
        max_features=n_features
    )
    selector.fit(X, y)

    # 获取所选特征
    selected_features = X.columns[selector.get_support()]
    print("选择的特征:")
    for feature in selected_features:
        print(f"- {feature}")

    # 应用特征选择
    X_selected = selector.transform(X)
    X_selected_df = pd.DataFrame(X_selected, columns=selected_features)

    return X_selected_df





def feature_engineering(X):
    """特征工程"""
    # 保存原始特征名
    feature_names = X.columns.tolist()
    X_transformed = X.copy()

    # 1. 对数变换 (适用于偏斜分布)
    for col in X.columns:
        # 确保数据为正
        if X[col].min() > 0:
            X_transformed[f'log_{col}'] = np.log(X[col])

    # 2. 特征平方和立方（捕捉非线性关系）
    for col in feature_names:
        X_transformed[f'{col}^2'] = X[col] ** 2

    # 3. 特征比率（如有物理意义）
    for i, col1 in enumerate(feature_names):
        for col2 in feature_names[i + 1:]:
            if col1 in X.columns and col2 in X.columns:
                # 添加比率特征，防止除以零时用一个小的epsilon
                X_transformed[f'{col1}/{col2}'] = X[col1] / (X[col2] + 1e-10)

    # 4. 交互项（特征组合）
    for i, col1 in enumerate(feature_names):
        for col2 in feature_names[i + 1:]:
            X_transformed[f'{col1}*{col2}'] = X[col1] * X[col2]

    print(f"特征工程后的特征数: {X_transformed.shape[1]}")
    return X_transformed
# 3.1 基于相关性筛选特征
X_imputed = feature_engineering(X_imputed)
X_selected = feature_selection(X_imputed, y)

def remove_outliers(df, y, threshold=1.5):
    """使用IQR方法移除目标变量的异常值"""
    q1 = y.quantile(0.25)
    q3 = y.quantile(0.75)
    iqr = q3 - q1
    lower_bound = q1 - threshold * iqr
    upper_bound = q3 + threshold * iqr

    mask = (y >= lower_bound) & (y <= upper_bound)
    print(f"删除目标变量异常值：{len(y) - sum(mask)}个")
    return df[mask], y[mask]

# X_selected, y = remove_outliers(X_selected, y)

# 4. 划分训练集和测试集
scaler = StandardScaler()
X_train, X_test, y_train, y_test = train_test_split(
    X_selected, y, test_size=0.2, random_state=42
)

X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

# 5. 初始化XGBoost回归模型（使用明确的参数避免版本问题）
xgb_model = xgb.XGBRegressor(
    objective='reg:squarederror',
    random_state=42,
    n_jobs=-1
)

# 6. 网格搜索调优超参数（使用明确的KFold对象避免版本兼容问题）
param_grid = {
    'n_estimators': [100],
    'max_depth': [3],
    'learning_rate': [0.1],
    'subsample': [0.6, 0.8, 1.0],
    'reg_alpha': [0.1],
    'reg_lambda': [0.1]
}

# 使用明确的交叉验证策略
cv = KFold(n_splits=5, shuffle=True, random_state=42)

grid_search = GridSearchCV(
    estimator=xgb_model,
    param_grid=param_grid,
    cv=cv,
    scoring='r2',
    n_jobs=-1,
    verbose=1
)

grid_search.fit(X_train, y_train)
print(f"\n最佳参数: {grid_search.best_params_}")
print(f"最佳交叉验证分数: {grid_search.best_score_:.4f}")

# 7. 使用最佳模型进行预测
best_model = grid_search.best_estimator_
y_train_pred = best_model.predict(X_train)
y_test_pred = best_model.predict(X_test)

# 8. 模型评估
train_r2 = r2_score(y_train, y_train_pred)
test_r2 = r2_score(y_test, y_test_pred)
train_mse = mean_squared_error(y_train, y_train_pred)
test_mse = mean_squared_error(y_test, y_test_pred)

print(f"测试集真实与预测的相差占比:\n{abs(y_test-y_test_pred)/y_test}")
print(f"测试集真实值与训练值的平均相差占比:\n{(sum(abs(y_test-y_test_pred)/y_test)/len(y_test))}")
# for i in range(len(y_test)):
#     print(f"第{i+1}个数据: 真实值: {y_test[i]}, 预测值: {y_test_pred[i]}")
res_compare = [(y_t, y_p) for y_t, y_p in zip(y_test, y_test_pred)]
print(f"真实值与预测值的对比: {res_compare}")

print(f"\n训练集R²分数: {train_r2:.4f}")
print(f"测试集R²分数: {test_r2:.4f}")
print(f"训练集MSE: {train_mse:.4f}")
print(f"测试集MSE: {test_mse:.4f}")

