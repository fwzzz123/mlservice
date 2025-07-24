import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import KFold
from sklearn.metrics import mean_squared_error

import scipy.spatial
from scipy.stats import pearsonr
from sklearn.feature_selection import mutual_info_regression

def select_features_test(proto_features):
    features = proto_features.drop(columns=['absolute_open_flow_init'])
    return features

def array_to_dict(arr):
    init_importance = 0
    return {key: init_importance for key in arr}

def select_features_by_CrossValidation(proto_data, target_col='absolute_open_flow_init', n_splits=9):
    """
    基于交叉验证的特征筛选流程
    :param df: 包含特征和标签的DataFrame
    :param n_splits: 交叉验证折数 (默认9)
    :return: (最佳特征数量, 筛选后的特征列表)
    """
    # 分离特征和标签
    print(proto_data)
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
    print(x)
    print(y)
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


def select_features_by_correlation(proto_data, target_col='absolute_open_flow_init',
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
    # 数据预处理 - 遵循项目规范
    if proto_data.isnull().values.any():
        proto_data = proto_data.fillna(proto_data.mean())

    # 分离特征和标签
    X = proto_data.drop(columns=[target_col])
    y = proto_data[target_col]

    # 初始化结果存储
    selected_features = set()
    feature_scores = []



    # 计算各特征的相关性指标
    for col in X.columns:
        # 皮尔逊相关系数 (线性关系)

        # print("---1-----")
        pearson_corr, pearson_p = pearsonr(X[col], y)
        # print("---2-----")

        # 距离相关系数 (非线性关系)
        dcor, dcor_p = permutation_test_distance_corr(X[col], y)
        # print("---3-----")
        # 互信息 (非线性关系)
        mi, mi_p = permutation_test_mi(X[col], y)
        # print(f"{col}:obs_mi={mi}")
        # print("---4-----")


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

def get_db_fields_from_property(prop_list):
    """
    将Java类中的属性名列表转换为对应的数据库字段名列表

    参数:
        prop_list: 包含Java类属性名的列表

    返回:
        list: 对应的数据库字段名列表，若属性不存在映射则返回原属性名
    """
    # Java属性到数据库字段的映射关系
    prop_to_db = {
        # 基本信息
        "wellId": "well_id",
        "folderName": "folder_name",

        # 产能与类型
        "capacity": "absolute_open_flow",
        "wellType": "well_type",

        # 储层基本参数
        "mudContent": "shale_content",
        "k": "permeability_effective",
        "h": "thickness",
        "phi": "porosity",
        "effectiveHorizontalLength": "effective_horizontal_length",

        # 流体性质参数
        "lambdaG": "lambda_g",
        "lambdaW": "lambda_w",
        "krg": "permeability_relative_gas",
        "muG": "viscosity_gas",
        "bG": "factor_gas_volume",
        "fGAvg": "factor_gas_compression",
        "cG": "factor_gas_compression_",
        "sG": "saturation_gas",
        "sW": "saturation_water",
        "hydrocarbonSaturation": "hydrocarbon_saturation",

        # 压力相关参数
        "pE": "pressure_boundary",
        "pBH": "pressure_borehole",
        "dpGdt": "dpg_dt",
        "dSWdt": "dsw_dt",

        # 半径参数
        "rE": "radius_border",
        "rW": "radius_well",
        "radiusCapillary": "radius_capillary",

        # 其他参数
        "cUnit": "c_unit",
        "theta": "theta",
        "temperature": "temperature",

        # 气体成分
        "c1Content": "c1_content",
        "c2Content": "c2_content",
        "c3Content": "c3_content",
        "c4PlusContent": "c4plus_content",
        "co2Content": "co2_content",
        "n2Content": "n2_content",

        # 测井相关参数
        "logPorosity": "porosity_log",
        "logPermeability": "permeability_log",
        "saturationWaterLog": "saturation_water_log",
        "saturationGasLog": "saturation_gas_log",
        "gamma": "gamma",
        "density": "density",
        "neutron": "neutron",
        "vp": "vp",
        "vs": "vs",
        "deepResistance": "deep_resistance",
        "mediumResistance": "medium_resistance",
        "shallowResistance": "shallow_resistance",
        "sp": "sp",
        "caliper": "caliper",
        "peIndex": "pe_index",
        "permeability": "permeability",
        "waterSaturation": "water_saturation",
        "shaleContentLog": "shale_content_log",
        "shaleContentExplan": "shale_content_explan",
        "porosityExplan": "porosity_explan",
        "waterSaturationExplan": "water_saturation_explan",
        "permeabilityExplan": "permeability_explan"
    }

    # 转换输入的属性列表
    return [prop_to_db.get(prop, prop) for prop in prop_list]