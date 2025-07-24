import numpy as np
import pandas as pd
# import matplotlib.pyplot as plt
import xgboost as xgb
from sklearn.model_selection import train_test_split, GridSearchCV, KFold
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.impute import KNNImputer

# # 设置中文显示
# plt.rcParams["font.family"] = ["SimHei", "WenQuanYi Micro Hei", "Heiti TC"]
# plt.rcParams["axes.unicode_minus"] = False  # 解决负号显示问题

# 1. 读取数据
data = pd.read_excel("./data_0001.xlsx")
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
# 3.1 基于相关性筛选特征
correlations = X_imputed.corrwith(y).abs().sort_values(ascending=False)
print("\n特征与目标变量的相关性：")
print(correlations)

# 保留相关性较高的特征
high_corr_features = correlations[correlations > 0.1].index.tolist()
X_selected = X_imputed #[high_corr_features].copy()
print(f"\n保留的高相关性特征：{high_corr_features}")

# 3.2 特征增强
features_to_enhance = ['permeability_log', 'pressure_boundary',
                       'c1_content', 'effective_horizontal_length', 'c2_content']
features_to_enhance = [f for f in features_to_enhance if f in X_selected.columns]

# 创建衍生特征
for feature in features_to_enhance:
    if (X_selected[feature] > 0).all():
        X_selected[f'{feature}_log'] = np.log(X_selected[feature])
    X_selected[f'{feature}_square'] = X_selected[feature] **2
    X_selected[f'{feature}_sqrt'] = np.sqrt(X_selected[feature].abs())

# 添加特征交互项
if len(features_to_enhance) >= 2:
    for i in range(len(features_to_enhance)):
        for j in range(i+1, len(features_to_enhance)):
            f1 = features_to_enhance[i]
            f2 = features_to_enhance[j]
            X_selected[f'{f1}_x_{f2}'] = X_selected[f1] * X_selected[f2]

# 4. 划分训练集和测试集
X_train, X_test, y_train, y_test = train_test_split(
    X_selected, y, test_size=0.2, random_state=42
)

# 5. 初始化XGBoost回归模型（使用明确的参数避免版本问题）
xgb_model = xgb.XGBRegressor(
    objective='reg:squarederror',
    random_state=42,
    n_jobs=-1
)

# 6. 网格搜索调优超参数（使用明确的KFold对象避免版本兼容问题）
param_grid = {
    'n_estimators': [50, 100, 150, 200],
    'max_depth': [1, 2, 3],
    'learning_rate': [0.001, 0.01, 0.1],
    'subsample': [0.6, 0.8, 1.0],
    'colsample_bytree': [0.2, 0.4, 0.6, 0.8, 1.0]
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

print(f"\n训练集R²分数: {train_r2:.4f}")
print(f"测试集R²分数: {test_r2:.4f}")
print(f"训练集MSE: {train_mse:.4f}")
print(f"测试集MSE: {test_mse:.4f}")

# # 9. 可视化结果
# # 9.1 训练过程中的性能变化
# eval_set = [(X_train, y_train), (X_test, y_test)]
# eval_result = {}
#
# xgb_model = xgb.XGBRegressor(** grid_search.best_params_,
#                              objective='reg:squarederror',
#                              random_state=42,
#                              use_label_encoder=False
#                              )
# xgb_model.fit(
#     X_train, y_train,
#     eval_set=eval_set,
#     eval_metric='rmse',
#     early_stopping_rounds=50,
#     verbose=False,
#     evals_result=eval_result
# )
#
# plt.figure(figsize=(12, 6))
# plt.plot(eval_result['validation_0']['rmse'], label='训练集RMSE')
# plt.plot(eval_result['validation_1']['rmse'], label='测试集RMSE')
# plt.title('XGBoost训练过程中RMSE的变化')
# plt.xlabel('树的数量')
# plt.ylabel('RMSE')
# plt.legend()
# plt.grid(True, linestyle='--', alpha=0.7)
# plt.show()
#
# # 9.2 误差占比图
# error_ratio = (y_test - y_test_pred) / y_test.replace(0, np.nan)
#
# plt.figure(figsize=(12, 6))
# plt.plot(error_ratio.index, error_ratio, 'o-', alpha=0.7)
# plt.axhline(y=0, color='r', linestyle='--')
# plt.title('测试集预测值与真实值的误差占比')
# plt.xlabel('样本索引')
# plt.ylabel('误差占比')
# plt.grid(True, linestyle='--', alpha=0.7)
# plt.show()
#
# # 9.3 预测值与真实值对比图
# plt.figure(figsize=(10, 6))
# plt.scatter(y_test, y_test_pred, alpha=0.6)
# plt.plot([y.min(), y.max()], [y.min(), y.max()], 'r--')
# plt.title('测试集预测值 vs 真实值')
# plt.xlabel('真实值')
# plt.ylabel('预测值')
# plt.grid(True, linestyle='--', alpha=0.7)
# plt.show()
#
# # 9.4 特征重要性图
# xgb.plot_importance(best_model, importance_type='weight', title='特征重要性',
#                     xlabel='权重', ylabel='特征', figsize=(10, 8))
# plt.tight_layout()
# plt.show()
