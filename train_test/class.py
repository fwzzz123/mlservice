import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score

def pca_unsupervised_classify(df, n_components=2, n_clusters=None):
    """
    使用PCA降维和K-means无监督分类，返回分类数据和可视化数据

    参数:
        df: DataFrame，仅包含特征数据（无标签列）
        n_components: int，PCA降维后的维度，默认2
        n_clusters: int，聚类数量，若为None则自动评估最佳数量

    返回:
        dict，结构如下:
        {
            "classData": {
                "default": 完整数据集,
                "cluster_class1": 第一类数据,
                ...
            },
            "plotData": {
                "pca1": 第一主成分数据,
                "pca2": 第二主成分数据,
                "cluster_label": 聚类标签,
                "explained_variance": 主成分解释方差比例
            }
        }
    """
    # 数据标准化
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(df)

    # PCA降维
    pca = PCA(n_components=n_components)
    X_pca = pca.fit_transform(X_scaled)

    # 确定最佳聚类数量（如果未指定）
    if n_clusters is None:
        best_score = -1
        best_clusters = 2
        # 测试2到10个聚类的效果
        for k in range(2, 11):
            kmeans = KMeans(n_clusters=k, random_state=42, n_init=10)
            labels = kmeans.fit_predict(X_pca)
            score = silhouette_score(X_pca, labels)
            if score > best_score:
                best_score = score
                best_clusters = k
        n_clusters = best_clusters
        print(f"自动选择的最佳聚类数量: {n_clusters} (轮廓系数: {best_score:.3f})")

    # 应用K-means聚类
    kmeans = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)
    cluster_labels = kmeans.fit_predict(X_pca)

    # 构建分类数据字典
    class_data = {}
    class_data['default'] = df.copy()

    # 按聚类标签添加分组
    for i in range(n_clusters):
        group_name = f'cluster_class{i+1}'
        class_data[group_name] = df[cluster_labels == i].copy()

    # 构建可视化数据字典
    plot_data = {
        "pca1": X_pca[:, 0],
        "pca2": X_pca[:, 1] if n_components >= 2 else np.zeros(len(X_pca)),
        "cluster_label": cluster_labels,
        "explained_variance": pca.explained_variance_ratio_
    }

    return {
        "classData": class_data,
        "plotData": plot_data
    }

# 主函数
if __name__ == "__main__":
    # 从sklearn加载鸢尾花数据集（仅使用特征数据，不使用标签）
    data = pd.read_excel("./data04.xlsx")
    # 调用无监督分类函数（可以指定n_clusters，也可以留空自动确定）
    result = pca_unsupervised_classify(data)

    # 打印结果结构信息
    print("返回字典包含的键:", list(result.keys()))
    print("classData包含的键:", list(result["classData"].keys()))
    print(f"共分为{len(result['classData'])-1}个聚类")  # 减去default


