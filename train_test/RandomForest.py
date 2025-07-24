import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split, GridSearchCV, KFold
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.impute import KNNImputer

# 1. 读取数据
data = pd.read_excel("./data003.xlsx")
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

# 3. 特征选择
# 基于相关性筛选特征
correlations = X_imputed.corrwith(y).abs().sort_values(ascending=False)
print("\n特征与目标变量的相关性：")
print(correlations)

# 保留相关性较高的特征
high_corr_features = correlations[correlations > 0.2].index.tolist()
print(f"\n保留的高相关性特征：{high_corr_features}")

# 确保有足够的特征
if len(high_corr_features) <= 3:
    high_corr_features = correlations[:5].index.tolist()
    print(f"调整后保留的特征：{high_corr_features}")

X_selected = X_imputed[high_corr_features].copy()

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

# 5. 划分数据集（修正分层抽样问题）
# 计算合适的分箱数量，确保每个分箱至少有2个样本
min_samples_per_bin = 5  # 每个分箱至少的样本数
n_bins = max(2, min(10, len(y) // min_samples_per_bin))  # 动态计算分箱数
print(f"使用 {n_bins} 个分箱进行分层抽样")

try:
    y_bins = pd.cut(y, bins=n_bins)
    # 检查每个分箱的样本数量
    bin_counts = y_bins.value_counts()
    print("每个分箱的样本数量：")
    print(bin_counts)

    # 如果有分箱样本数太少，不使用分层抽样
    if any(count < 2 for count in bin_counts):
        print("存在样本数过少的分箱，使用普通随机抽样")
        X_train, X_test, y_train, y_test = train_test_split(
            X_selected, y, test_size=0.2, random_state=42
        )
    else:
        # 使用分层抽样
        X_train, X_test, y_train, y_test = train_test_split(
            X_selected, y, test_size=0.2, random_state=42,
            stratify=y_bins
        )
except ValueError:
    # 如果分箱失败，使用普通随机抽样
    print("分箱失败，使用普通随机抽样")
    X_train, X_test, y_train, y_test = train_test_split(
        X_selected, y, test_size=0.2, random_state=42
    )

# 仅对训练集移除异常值
X_train_clean, y_train_clean = remove_outliers(X_train, y_train)

# 对测试集也进行异常值处理
# X_test_clean, y_test_clean = remove_outliers(X_test, y_test)


# 6. 初始化随机森林回归模型
rf_model = RandomForestRegressor(
    random_state=42,
    n_jobs=-1  # 使用所有可用CPU
)

# 7. 随机森林参数网格（重点控制过拟合）
param_grid = {
    'n_estimators': [10, 25, 50, 75, 100],
    'max_depth': [3, 5, 7, 10, 15],
    'bootstrap': [True]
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

