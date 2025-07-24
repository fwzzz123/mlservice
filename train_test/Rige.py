import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.linear_model import Ridge, RidgeCV
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.impute import KNNImputer

# 设置中文显示
plt.rcParams["font.family"] = ["SimHei"]
plt.rcParams["axes.unicode_minus"] = False  # 解决负号显示问题

# 1. 读取数据
data = pd.read_excel("./data003.xlsx")
print("原始数据预览：")
print(data.head())

# 2. 数据预处理
# 2.1 分离特征和目标变量
X = data.drop(columns=['absolute_open_flow_init'])
y = data['absolute_open_flow_init']

# 2.2 处理缺失值
numeric_features = X.select_dtypes(include=['number']).columns.tolist()
imputer = KNNImputer(n_neighbors=5)
X_imputed = pd.DataFrame(
    imputer.fit_transform(X[numeric_features]),
    columns=numeric_features,
    index=X.index
)

# 2.3 处理重复值
duplicate_mask = data.duplicated()
if duplicate_mask.sum() > 0:
    print(f"删除了 {duplicate_mask.sum()} 条重复数据")
    X_imputed = X_imputed[~duplicate_mask].copy()  # 使用copy避免视图警告
    y = y[~duplicate_mask].copy()

# 3. 特征工程（按实际开发最佳实践）
# 3.1 基于相关性筛选核心特征（只保留有意义的特征）
correlations = X_imputed.corrwith(y).abs().sort_values(ascending=False)
print("\n特征与目标变量的相关性：")
print(correlations)

# 实际开发中：只保留相关性较高的特征（通常阈值0.1-0.3）
corr_threshold = 0.1  # 可根据实际情况调整
high_corr_features = correlations[correlations > corr_threshold].index.tolist()
print(f"\n保留的高相关性特征（相关系数>{corr_threshold}）：{high_corr_features}")

# 确保至少保留一定数量的特征
if len(high_corr_features) < 3:
    high_corr_features = correlations[:5].index.tolist()  # 至少保留前5个
    print(f"调整后保留的特征：{high_corr_features}")

X_selected = X_imputed[high_corr_features].copy()  # 使用copy避免后续修改警告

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
X_selected, y = remove_outliers(X_selected, y)

# 3.2 特征增强（实际开发中的选择策略）
# 只对核心特征进行增强，避免特征爆炸
# 1. 首先确定需要增强的特征（相关性最高的前N个）
top_features = correlations[:min(5, len(high_corr_features))].index.tolist()
print(f"\n对核心特征进行增强：{top_features}")

# 2. 实际开发中常用的特征增强方式（根据数据类型选择）
for feature in top_features:
    # 检查特征分布特性，选择合适的转换方式
    feature_vals = X_selected[feature]

    # （1）平方项：适用于特征与目标可能存在二次关系
    X_selected[f'{feature}_square'] = feature_vals **2

    # （2）对数转换：适用于右偏分布且值为正的特征
    if (feature_vals > 0).all():
        # 检查是否有必要（偏度较大的特征才需要）
        if abs(feature_vals.skew()) > 0.5:
            X_selected[f'{feature}_log'] = np.log(feature_vals)

    # （3）平方根：适用于轻度右偏分布
    if (feature_vals.min() >= 0) and (feature_vals.skew() > 0.3):
        X_selected[f'{feature}_sqrt'] = np.sqrt(feature_vals)

    # （4）交互项：只保留与目标相关性高的特征之间的交互
    for other_feature in top_features:
        if other_feature > feature:  # 避免重复
            X_selected[f'{feature}_x_{other_feature}'] = feature_vals * X_selected[other_feature]

# 4. 数据划分和标准化
X_train, X_test, y_train, y_test = train_test_split(
    X_selected, y, test_size=0.4, random_state=42, shuffle=True
)

# 标准化
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# 5. 模型调优与训练
alphas = np.logspace(-4, 6, 100)
ridge_cv = RidgeCV(alphas=alphas, cv=10, scoring='r2')
ridge_cv.fit(X_train_scaled, y_train)
best_alpha = ridge_cv.alpha_
print(f"\n最佳alpha值: {best_alpha:.6f}")

# 训练最终模型
ridge = Ridge(alpha=best_alpha, max_iter=10000)
ridge.fit(X_train_scaled, y_train)

# 6. 模型评估
y_train_pred = ridge.predict(X_train_scaled)
y_test_pred = ridge.predict(X_test_scaled)

print(f"测试集真实与预测的相差占比:\n{abs(y_test-y_test_pred)/y_test}")
print(f"测试集真实值与训练值的平均相差占比:\n{(sum(abs(y_test-y_test_pred)/y_test)/len(y_test))}")
res_compare = [(y_t, y_p) for y_t, y_p in zip(y_test, y_test_pred)]
print(f"真实值与预测值的对比: {res_compare}")

train_r2 = r2_score(y_train, y_train_pred)
test_r2 = r2_score(y_test, y_test_pred)
train_mse = mean_squared_error(y_train, y_train_pred)
test_mse = mean_squared_error(y_test, y_test_pred)

print(f"\n训练集R²分数: {train_r2:.4f}")
print(f"测试集R²分数: {test_r2:.4f}")
print(f"训练集MSE: {train_mse:.4f}")
print(f"测试集MSE: {test_mse:.4f}")

# 7. 特征重要性分析（针对线性模型）
feature_importance = pd.DataFrame({
    '特征': X_selected.columns,
    '重要性': np.abs(ridge.coef_)
}).sort_values('重要性', ascending=False)

print("\n特征重要性（前10名）：")
print(feature_importance.head(10))
