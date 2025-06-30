import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import KFold
from sklearn.metrics import mean_squared_error

def select_features_test(proto_features):
    features = proto_features.drop(columns=['AOF'])
    return features

def select_features_by_CrossValidation(proto_data, target_col='AOF', n_splits=9):
    """
    基于交叉验证的特征筛选流程
    :param proto_data: 包含特征和标签的DataFrame
    :param n_splits: 交叉验证折数 (默认9)
    :return: (最佳特征数量, 筛选后的特征列表)
    """
    # 分离特征和标签
    X = proto_data.drop(columns=[target_col])
    y = proto_data[target_col]
    # 将特征提取出来用于后续的删除和获取
    feature_names = X.columns.tolist()
    n_features = len(feature_names)

    # 存储每折的结果
    all_mses = np.zeros((n_splits, n_features))  # 每折的MES记录  9 * 9
    all_importances = []  # 每折的全特征重要性

    # 初始化9折交叉验证
    # 返回每一份的X , y
    kf = KFold(n_splits=n_splits, shuffle=True, random_state=42)

    # 第一层循环：每折数据
    for fold_idx, (train_idx, val_idx) in enumerate(kf.split(X)):
        X_train, X_val = X.iloc[train_idx], X.iloc[val_idx]
        y_train, y_val = y.iloc[train_idx], y.iloc[val_idx]

        current_features = feature_names.copy()  # 当前特征集合
        # print(f"第{fold_idx}份，目前的特征为{current_features}")

        fold_mses = []  # 当前折的MES记录
        fold_full_importance = None  # 当前折的全特征重要性

        # 第二层循环：逐步剔除特征 (从n_features到1)
        for num in range(n_features, 0, -1):
            # 1. 使用当前特征训练随机森林
            model = RandomForestRegressor(n_estimators=100, random_state=42)
            model.fit(X_train[current_features], y_train)

            # 2. 计算验证集MES
            y_pred = model.predict(X_val[current_features])
            mse = mean_squared_error(y_val, y_pred)
            fold_mses.append(mse)

            # 3. 记录全特征状态的重要性 (只在第一次循环时记录)
            if num == n_features:
                fold_full_importance = model.feature_importances_

            # 4. 剔除重要性最低的特征 (只剩1个特征时不剔除)
            if num > 1:
                imp = model.feature_importances_
                min_imp_idx = np.argmin(imp)
                removed_feature = current_features[min_imp_idx]
                current_ele = current_features.pop(min_imp_idx)
                # print(f"第{fold_idx}份数据第{n_features - num}次遍历, 提出出{current_ele}")

        # 保存当前折结果
        all_mses[fold_idx] = fold_mses
        all_importances.append(fold_full_importance)

    # ===== 结果整合 =====
    # 1. 计算平均MES并确定最佳特征数量
    print(f"打印all_mes:{all_mses}")
    print("\n")
    mean_mses = np.mean(all_mses, axis=0)
    print(f"答应mean)mses:{mean_mses}")
    print("\n")
    best_num_features = n_features - np.argmin(mean_mses) # 索引0对应特征数1，所以+1

    print("="*50)
    print("特征数量与平均MES关系:")
    for num, mse_val in zip(range(n_features, 1, -1), mean_mses):
        print(f"特征数 {num}: 平均MES = {mse_val:.4f}")
    print(f"\n最佳特征数量: {best_num_features} (最低平均MES = {np.min(mean_mses):.4f})")

    # 2. 计算平均特征重要性并选择最佳特征
    avg_importances = np.mean(all_importances, axis=0)
    sorted_idx = np.argsort(avg_importances)[::-1]  # 重要性从高到低排序
    selected_features = [feature_names[i] for i in sorted_idx[:best_num_features]]

    print("\n特征重要性排名:")
    for i, idx in enumerate(sorted_idx):
        print(f"{i+1}. {feature_names[idx]}: {avg_importances[idx]:.4f}")

    print("\n最终筛选特征:")
    for feat in selected_features:
        print(f"- {feat}")

    return proto_data[selected_features]