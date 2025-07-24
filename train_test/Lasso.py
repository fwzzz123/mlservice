import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split, cross_val_score, LeaveOneOut, KFold
from sklearn.preprocessing import StandardScaler, PolynomialFeatures
from sklearn.linear_model import Lasso, LassoCV
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from sklearn.feature_selection import SelectKBest, f_regression
from sklearn.pipeline import Pipeline
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.model_selection import StratifiedShuffleSplit

# 自定义特征工程转换器
class FeatureEngineering(BaseEstimator, TransformerMixin):
    def __init__(self, interaction_only=True):
        self.interaction_only = interaction_only
        self.poly = None
        self.selected_features = None

    def fit(self, X, y=None):
        # 创建多项式特征
        self.poly = PolynomialFeatures(degree=2, interaction_only=self.interaction_only, include_bias=False)
        X_poly = self.poly.fit_transform(X)

        # 特征选择
        selector = SelectKBest(score_func=f_regression, k=min(10, X_poly.shape[1]))
        selector.fit(X_poly, y)
        self.selected_features = selector.get_support()

        return self

    def transform(self, X):
        # 应用多项式转换
        X_poly = self.poly.transform(X)

        # 选择特征
        return X_poly[:, self.selected_features]

    def get_feature_names(self, input_features):
        poly_names = self.poly.get_feature_names_out(input_features)
        return poly_names[self.selected_features]

# 1. 数据加载与探索性分析
df = pd.read_excel("./data003.xlsx")
print(f"数据集形状: {df.shape}")
print("\n前5行数据:")
print(df.head())
print("\n数据统计描述:")
print(df.describe())
print("\n缺失值检查:")
print(df.isnull().sum())

# 2. 数据预处理
# 处理缺失值
if df.isnull().sum().any():
    # 对于小数据集，使用中位数填充更稳健
    df = df.fillna(df.median())
    print("\n已用中位数填充缺失值")

# 分离特征和目标变量
X = df.drop(columns=['absolute_open_flow_init'])  # 替换'target'为实际目标列名
y = df['absolute_open_flow_init']  # 替换'target'为实际目标列名

# 3. 创建分层抽样策略（基于目标变量的分位数）
# 这对小数据集的回归问题特别重要
min_samples_per_bin = 5  # 每个分箱至少的样本数
n_bins = max(2, min(10, len(y) // min_samples_per_bin))  # 动态计算分箱数
print(f"使用 {n_bins} 个分箱进行分层抽样")


# 划分测试集训练集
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
            X, y, test_size=0.2, random_state=42
        )
    else:
        # 使用分层抽样
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42,
            stratify=y_bins
        )
except ValueError:
    # 如果分箱失败，使用普通随机抽样
    print("分箱失败，使用普通随机抽样")
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

print(f"\n训练集大小: {X_train.shape[0]}, 测试集大小: {X_test.shape[0]}")

# 4. 创建数据处理管道
pipeline = Pipeline([
    ('feature_eng', FeatureEngineering(interaction_only=True)),
    ('scaler', StandardScaler()),
    ('model', LassoCV(alphas=np.logspace(-6, 2, 100),
                      cv=LeaveOneOut(),
                      max_iter=10000,
                      random_state=42))
])

# 5. 训练模型
pipeline.fit(X_train, y_train)

# 获取最终模型和特征名称
final_model = pipeline.named_steps['model']
feature_names = pipeline.named_steps['feature_eng'].get_feature_names(X_train.columns)
print(f"\n使用的特征 ({len(feature_names)}个):")
print(feature_names)

# 6. 训练集性能评估（交叉验证）
print("\n=== 训练集性能评估 (留一交叉验证) ===")
y_train_pred = pipeline.predict(X_train)
train_mae = mean_absolute_error(y_train, y_train_pred)
train_rmse = np.sqrt(mean_squared_error(y_train, y_train_pred))
train_r2 = r2_score(y_train, y_train_pred)

print(f"MAE: {train_mae:.4f}")
print(f"RMSE: {train_rmse:.4f}")
print(f"R²: {train_r2:.4f}")

# 7. 测试集性能评估
print("\n=== 测试集性能评估 ===")
y_test_pred = pipeline.predict(X_test)
test_mae = mean_absolute_error(y_test, y_test_pred)
test_rmse = np.sqrt(mean_squared_error(y_test, y_test_pred))
test_r2 = r2_score(y_test, y_test_pred)

print(f"测试集真实与预测的相差占比:\n{abs(y_test-y_test_pred)/y_test}")
print(f"测试集真实值与训练值的平均相差占比:\n{(sum(abs(y_test-y_test_pred)/y_test)/len(y_test))}")
# for i in range(len(y_test)):
#     print(f"第{i+1}个数据: 真实值: {y_test[i]}, 预测值: {y_test_pred[i]}")
res_compare = [(y_t, y_p) for y_t, y_p in zip(y_test, y_test_pred)]
print(f"真实值与预测值的对比: {res_compare}")

print(f"MAE: {test_mae:.4f}")
print(f"RMSE: {test_rmse:.4f}")
print(f"R²: {test_r2:.4f}")

# 8. 模型诊断
print(f"\n最佳正则化参数(alpha): {final_model.alpha_:.6f}")
print(f"使用的特征数: {np.sum(final_model.coef_ != 0)}/{len(feature_names)}")

# 10. 特征重要性
coef_df = pd.DataFrame({
    'Feature': feature_names,
    'Coefficient': final_model.coef_,
    'Abs_Coefficient': np.abs(final_model.coef_)
}).sort_values('Abs_Coefficient', ascending=False)





# 12. 输出详细结果
results = {
    'train_size': len(y_train),
    'test_size': len(y_test),
    'best_alpha': final_model.alpha_,
    'num_features': len(feature_names),
    'non_zero_features': np.sum(final_model.coef_ != 0),
    'train_metrics': {
        'MAE': train_mae,
        'RMSE': train_rmse,
        'R2': train_r2
    },
    'test_metrics': {
        'MAE': test_mae,
        'RMSE': test_rmse,
        'R2': test_r2
    },
    'feature_importance': coef_df.to_dict(orient='records')
}

print("\n=== 最终模型结果摘要 ===")
print(f"训练集大小: {results['train_size']}")
print(f"测试集大小: {results['test_size']}")
print(f"最佳alpha: {results['best_alpha']:.6f}")
print(f"特征数量: {results['num_features']} (其中{results['non_zero_features']}个非零系数)")
print("\n训练集性能:")
print(f"  MAE: {results['train_metrics']['MAE']:.4f}")
print(f"  RMSE: {results['train_metrics']['RMSE']:.4f}")
print(f"  R²: {results['train_metrics']['R2']:.4f}")
print("\n测试集性能:")
print(f"  MAE: {results['test_metrics']['MAE']:.4f}")
print(f"  RMSE: {results['test_metrics']['RMSE']:.4f}")
print(f"  R²: {results['test_metrics']['R2']:.4f}")
