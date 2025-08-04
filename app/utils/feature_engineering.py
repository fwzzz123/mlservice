import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import KFold
from sklearn.metrics import mean_squared_error

import scipy.spatial
from scipy.stats import pearsonr
from sklearn.feature_selection import mutual_info_regression

from app.config import DevelopmentConfig


def select_features_test(proto_features):
    target_col = DevelopmentConfig.get_target_col()
    features = proto_features.drop(columns=[target_col])
    return features

def array_to_dict(arr):
    init_importance = 0
    return {key: init_importance for key in arr}

def select_features_by_CrossValidation(proto_data, target_col=None, n_splits=9):
    """
    基于交叉验证的特征筛选流程
    :param df: 包含特征和标签的DataFrame
    :param n_splits: 交叉验证折数 (默认9)
    :return: (最佳特征数量, 筛选后的特征列表)
    """
    # 分离特征和标签
    target_col = DevelopmentConfig.get_target_col()

    X = proto_data.drop(columns=[target_col])
    y = proto_data[target_col]
    # 将特征提取出来用于后续的删除和获取
    feature_names = X.columns.tolist()
    n_features = len(feature_names)
    importance_features = array_to_dict(feature_names)


    # 存储每折的结果
    all_mses = np.zeros((n_splits, n_features))  # 每折的MES记录  9 * 9


    # 初始化9折交叉验证
    # 返回每一份的X , y
    kf = KFold(n_splits=n_splits, shuffle=True, random_state=42)

    # 第一层循环：每折数据
    for fold_idx, (train_idx, val_idx) in enumerate(kf.split(X)):
        X_train, X_val = X.iloc[train_idx], X.iloc[val_idx]
        y_train, y_val = y.iloc[train_idx], y.iloc[val_idx]

        print(f"数据条数:{len(X_train)+len(X_val)}")

        current_features = feature_names.copy()  # 当前特征集合
        # print(f"第{fold_idx}份，目前的特征为{current_features}")

        fold_mses = []  # 当前折的MES记录


        # 第二层循环：逐步剔除特征 (从n_features到1)
        for num in range(n_features, 0, -1):
            # 1. 使用当前特征训练随机森林
            model = RandomForestRegressor(n_estimators=100, random_state=42)
            model.fit(X_train[current_features], y_train)

            # 2. 计算验证集MES
            y_pred = model.predict(X_val[current_features])
            mse = mean_squared_error(y_val, y_pred)

            fold_mses.append(mse)

            # 4. 剔除重要性最低的特征 (只剩1个特征时不剔除)，并修改重要性
            if num > 1:
                imp = model.feature_importances_
                min_imp_idx = np.argmin(imp)
                removed_feature = current_features[min_imp_idx]
                current_ele = current_features.pop(min_imp_idx)
                for key in current_features:
                    importance_features[key] += 1


                # print(f"第{fold_idx}份数据第{n_features - num}次遍历, 提出出{current_ele}")

        # 保存当前折结果
        all_mses[fold_idx] = fold_mses


    # ===== 结果整合 =====
    # 1. 计算平均MES并确定最佳特征数量
    print(f"打印all_mes:{all_mses}")
    print("\n")
    mean_mses = np.mean(all_mses, axis=0)
    print(f"答应mean_mses:{mean_mses}")
    best_num_features = n_features - np.argmin(mean_mses)  # 因为是插入数据，故而前面是10个特征后面依次减少

    print("="*50)
    print("特征数量与平均MES关系:")
    for num, mse_val in zip(range(n_features, 1, -1), mean_mses):
        print(f"特征数 {num}: 平均MES = {mse_val:.4f}")
    print(f"\n最佳特征数量: {best_num_features} (最低平均MES = {np.min(mean_mses):.4f})")

    print("\n特征重要性排名:")
    for i,(feature, importance) in enumerate(importance_features.items()):
        print(f"{i+1}. {feature}: {importance}")


    # 2. 计算平均特征重要性并选择最佳特征
    sorted_importance = sorted(importance_features.items(), key=lambda item: item[1], reverse=True)
    best_features = sorted_importance[:best_num_features]



    print("\n特征重要性排名:")
    selected_features = []
    for i,(feature, importance) in enumerate(best_features):
        print(f"{i+1}. {feature}: {importance}")
        selected_features.append(feature)

    print("\n最终筛选特征:")
    for feat in selected_features:
        print(f"- {feat}")

    return proto_data[selected_features]

def distance_correlation(X, Y):
    """
    计算距离相关性系数 (Distance Correlation)
    :param X: 特征值数组
    :param Y: 标签值数组
    :return: 距离相关性系数
    """
    X = np.asarray(X)
    Y = np.asarray(Y)

    # 计算距离矩阵
    def _centered_distance(x):
        x = scipy.spatial.distance.pdist(x[:, np.newaxis])
        x = scipy.spatial.distance.squareform(x)
        mean_row = np.mean(x, axis=1)
        mean_col = np.mean(x, axis=0)
        mean_all = np.mean(x)
        return x - mean_row[:, np.newaxis] - mean_col + mean_all

    centered_X = _centered_distance(X)
    centered_Y = _centered_distance(Y)

    # 计算距离协方差和方差
    dcov_XY = np.sqrt(np.mean(centered_X * centered_Y))
    dcov_XX = np.sqrt(np.mean(centered_X * centered_X))
    dcov_YY = np.sqrt(np.mean(centered_Y * centered_Y))

    return dcov_XY / np.sqrt(dcov_XX * dcov_YY)

def permutation_test_distance_corr(x, y, n_permutations=1000):
    # 计算观测距离相关系数
    obs_dcor = distance_correlation(x, y)

    # 执行置换检验
    perm_dcor_values = np.zeros(n_permutations)
    for i in range(n_permutations):
        y_perm = np.random.permutation(y)
        perm_dcor = distance_correlation(x, y_perm)
        perm_dcor_values[i] = perm_dcor

    # 计算p值
    p_value = np.mean(perm_dcor_values >= obs_dcor)
    return obs_dcor, p_value

def normalized_mi(x, y):
    # 计算原始互信息
    mi = mutual_info_regression(x, y)[0]

    # 估计熵（使用k-NN方法，可替换为其他熵估计器）
    def entropy(z):
        n_samples = len(z)
        # 计算最近邻距离
        distances = np.sort(np.abs(z - z[:, np.newaxis]), axis=1)[:, 1]
        # 熵估计公式（基于k-NN）
        h = np.mean(np.log(n_samples * distances + np.finfo(float).eps))
        return h

    h_x = entropy(x)
    h_y = entropy(y)

    # 归一化
    return mi / min(h_x, h_y) if min(h_x, h_y) > 0 else 0

def permutation_test_mi(x, y, n_permutations=1000):
    # 计算观测互信息（需reshape为二维数组）
    x = x.to_numpy()
    y = y.to_numpy()
    obs_mi = normalized_mi(x.reshape(-1, 1), y)


    # 执行置换检验
    perm_mi_values = np.zeros(n_permutations)
    for i in range(n_permutations):
        y_perm = np.random.permutation(y)
        perm_mi = normalized_mi(x.reshape(-1, 1), y_perm)
        perm_mi_values[i] = perm_mi

    # 计算p值
    p_value = np.mean(perm_mi_values >= obs_mi)
    return obs_mi, p_value


def select_features_by_correlation(proto_data, target_col=None,
                                   pearson_threshold=0.3,
                                   dcor_threshold=0.2,
                                   mutual_info_threshold=0.1):
    """
    基于多维度相关性的特征筛选
    :param proto_data: 原始数据(包含特征和标签)
    :param target_col: 目标列名
    :param pearson_threshold: 皮尔逊相关系数阈值
    :param dcor_threshold: 距离相关系数阈值
    :param mutual_info_threshold: 互信息阈值
    :return: 筛选后的特征DataFrame
    """

    target_col = DevelopmentConfig.get_target_col()
    # 数据预处理 - 遵循项目规范
    if proto_data.isnull().values.any():
        proto_data = proto_data.fillna(proto_data.mean())

    # 分离特征和标签
    X = proto_data.drop(columns=[target_col])
    y = proto_data[target_col]

    # 初始化结果存储
    selected_features = set()
    feature_scores = []


    i = 0
    # 计算各特征的相关性指标
    for col in X.columns:
        i = i + 1
        print(f"正在计算特征{col}的相关性指标...{i}/{len(X.columns.tolist())}")
        # 皮尔逊相关系数 (线性关系)
        pearson_corr, pearson_p = pearsonr(X[col], y)
        # 距离相关系数 (非线性关系)
        dcor, dcor_p = permutation_test_distance_corr(X[col], y)
        # 互信息 (非线性关系)
        mi, mi_p = permutation_test_mi(X[col], y)


        # 记录特征得分
        feature_scores.append({
            'feature': col,
            'pearson': [abs(pearson_corr), pearson_p],
            'dcor': [dcor, dcor_p],
            'mutual_info': [mi, mi_p],
            'combined_score': (abs(pearson_corr) + dcor + mi) / 3
        })


        # 满足任一条件即可入选
        if ((abs(pearson_corr) >= pearson_threshold and pearson_p < 0.05) or
                (dcor >= dcor_threshold and dcor_p < 0.05) or
                (mi >= mutual_info_threshold and mi_p < 0.05)):
            selected_features.add(col)


    # 打印特征评分详情
    print("\n特征相关性评分:")
    for score in sorted(feature_scores, key=lambda x: -x['combined_score']):
        print(f"{score['feature']}: pearson={score['pearson'][0]:.3f}, "
              f"dcor={score['dcor'][0]:.3f}, mi={score['mutual_info'][0]:.3f}, "
              f"combined={score['combined_score']:.3f}")

    # 如果没有特征满足阈值，选择综合评分最高的3个特征
    if not selected_features:
        # 计算所有特征的综合得分均值
        mean_score = sum(f['combined_score'] for f in feature_scores) / len(feature_scores)

        # 选择综合评分大于均值的特征
        top_features = [f for f in feature_scores if f['combined_score'] > mean_score]

        if top_features:
            selected_features = {f['feature'] for f in top_features}
            print(f"\n警告: 没有特征满足阈值条件，自动选择综合评分大于均值({mean_score:.4f})的特征")
        else:
            # 如果没有特征大于均值，则选择评分最高的一个特征
            top_features = sorted(feature_scores, key=lambda x: -x['combined_score'])[:1]
            selected_features = {f['feature'] for f in top_features}
            print(f"\n警告: 没有特征满足阈值条件，且所有特征评分均低于均值({mean_score:.4f})，选择评分最高的1个特征")

    print("\n最终筛选特征:")
    for feat in selected_features:
        print(f"- {feat}")

    return proto_data[list(selected_features)]




def feature_enhancement(X):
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
        print(X[col].min())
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


def get_db_fields_from_property(prop_list):
    """
    根据中文属性名称列表获取对应的数据库字段名列表
    通过调用远程API获取字段映射关系

    :param prop_list: 中文属性名称列表 (comment)
    :return: 对应的数据库字段名列表 (field)
    """
    import requests

    # 调用远程API获取字段映射关系
    api_url = "https://frp-dog.com:49299/well/field-comments"

    try:
        response = requests.get(api_url, timeout=1000, verify=False)
        response.raise_for_status()
        field_mappings = response.json()
    except Exception as e:
        # 如果API调用失败，返回空列表或者抛出异常
        raise Exception(f"无法从API获取字段映射关系: {str(e)}")

    # 创建中文注释到字段名的映射字典
    comment_to_field = {item['comment']: item['field'] for item in field_mappings}
    print(comment_to_field)

    # 根据传入的中文属性列表获取对应的字段名
    result_fields = []
    for prop in prop_list:
        if prop in comment_to_field:
            result_fields.append(comment_to_field[prop])
        else:
            # 如果找不到对应的字段，可以抛出异常或跳过
            raise ValueError(f"未找到属性 '{prop}' 对应的数据库字段")

    return result_fields

def get_property_from_db_fields(field_list):
    """
    根据数据库字段名列表获取对应的中文属性名称列表
    通过调用远程API获取字段映射关系

    :param field_list: 数据库字段名列表 (field)
    :return: 对应的中文属性名称列表 (comment)
    """
    import requests

    # 调用远程API获取字段映射关系
    api_url = "https://frp-dog.com:49299/well/field-comments"

    try:
        response = requests.get(api_url, timeout=1000, verify=False)
        response.raise_for_status()
        field_mappings = response.json()
    except Exception as e:
        # 如果API调用失败，抛出异常
        raise Exception(f"无法从API获取字段映射关系: {str(e)}")

    # 创建字段名到中文注释的映射字典
    field_to_comment = {item['field']: item['comment'] for item in field_mappings}

    # 根据传入的字段名列表获取对应的中文属性名称
    result_comments = []
    for field in field_list:
        if field in field_to_comment:
            result_comments.append(field_to_comment[field])
        else:
            # 如果找不到对应的中文属性，抛出异常
            raise ValueError(f"未找到字段 '{field}' 对应的中文属性")

    return result_comments

