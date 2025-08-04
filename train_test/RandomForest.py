import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.feature_selection import SelectFromModel
from sklearn.model_selection import train_test_split, GridSearchCV, KFold
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.impute import KNNImputer
from sklearn.preprocessing import StandardScaler

from util import select_features_by_correlation

# 1. 读取数据
data = pd.read_excel("./data04.xlsx")
print("原始数据预览：")
print(data.head())

# 2. 数据预处理
# 分离特征和目标变量
X = data.drop(columns=['absolute_open_flow_init'])
y = data['absolute_open_flow_init']



# 3. 特征选择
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

    # 创建一个列表来存储所有新特征
    new_features_list = []

    # 1. 对数变换 (适用于偏斜分布)
    log_features = {}
    for col in X.columns:
        # 确保数据为正
        if X[col].min() > 0:
            log_features[f'log_{col}'] = np.log(X[col])

    if log_features:
        new_features_list.append(pd.DataFrame(log_features, index=X.index))

    # 2. 特征平方和立方（捕捉非线性关系）
    power_features = {}
    for col in feature_names:
        power_features[f'{col}^2'] = X[col] ** 2
    new_features_list.append(pd.DataFrame(power_features, index=X.index))

    # 3. 特征比率（如有物理意义）
    ratio_features = {}
    for i, col1 in enumerate(feature_names):
        for col2 in feature_names[i + 1:]:
            if col1 in X.columns and col2 in X.columns:
                # 添加比率特征，防止除以零时用一个小的epsilon
                ratio_features[f'{col1}/{col2}'] = X[col1] / (X[col2] + 1e-10)
    if ratio_features:
        new_features_list.append(pd.DataFrame(ratio_features, index=X.index))

    # 4. 交互项（特征组合）
    interaction_features = {}
    for i, col1 in enumerate(feature_names):
        for col2 in feature_names[i + 1:]:
            interaction_features[f'{col1}*{col2}'] = X[col1] * X[col2]
    new_features_list.append(pd.DataFrame(interaction_features, index=X.index))

    # 一次性连接所有新特征
    if new_features_list:
        X_transformed = pd.concat([X_transformed] + new_features_list, axis=1)

    print(f"特征工程后的特征数: {X_transformed.shape[1]}")
    return X_transformed

from util import select_features_by_CrossValidation

X_imputed = feature_engineering(X)
# X_selected = X_imputed
# X_selected = select_features_by_CrossValidation(pd.concat((X_imputed,  y), axis=1))
X_selected = select_features_by_correlation(pd.concat((X_imputed,  y), axis=1))

# 基于相关性筛选特征
# correlations = X_imputed.corrwith(y).abs().sort_values(ascending=False)
# print("\n特征与目标变量的相关性：")
# print(correlations)

# # 保留相关性较高的特征
# high_corr_features = correlations[correlations > 0.2].index.tolist()
# print(f"\n保留的高相关性特征：{high_corr_features}")
#
# # 确保有足够的特征
# if len(high_corr_features) <= 3:
#     high_corr_features = correlations[:5].index.tolist()
#     print(f"调整后保留的特征：{high_corr_features}")

# X_selected = X_imputed[high_corr_features].copy()


# 4. 异常值处理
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



# 归一化
scaler = StandardScaler()
X_train, X_test, y_train, y_test = train_test_split(
    X_selected, y, test_size=0.2, random_state=42
)
# X_train, y_train = remove_outliers(X_train, y_train)
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)
# 仅对训练集移除异常值
# ?????????????????????????????????????????????是否需要呢
# X_train_clean, y_train_clean = remove_outliers(X_train, y_train)
# X_test, y_test = remove_outliers(X_test, y_test)
X_train_clean, y_train_clean = X_train, y_train

# 对测试集也进行异常值处理
# X_test_clean, y_test_clean = remove_outliers(X_test, y_test)


# 6. 初始化随机森林回归模型
rf_model = RandomForestRegressor(
    random_state=42,
    n_jobs=-1  # 使用所有可用CPU
)

# 7. 随机森林参数网格（重点控制过拟合）
param_grid = {
    'n_estimators': [100],
    'max_depth': [5],
}

# 8. 网格搜索
cv = KFold(n_splits=6, shuffle=True, random_state=42)
grid_search = GridSearchCV(
    estimator=rf_model,
    param_grid=param_grid,
    cv=cv,
    scoring='r2',
    n_jobs=-1,
    verbose=1
)

grid_search.fit(X_train_clean, y_train_clean)
print(f"\n最佳参数: {grid_search.best_params_}")
print(f"最佳交叉验证分数: {grid_search.best_score_:.4f}")

# 9. 使用最佳模型进行预测
best_model = grid_search.best_estimator_
y_train_pred = best_model.predict(X_train_clean)
y_test_pred = best_model.predict(X_test)



# 10. 模型评估
train_r2 = r2_score(y_train_clean, y_train_pred)
test_r2 = r2_score(y_test, y_test_pred)
train_mse = mean_squared_error(y_train_clean, y_train_pred)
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

