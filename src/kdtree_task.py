import pandas as pd
import numpy as np
from sklearn.neighbors import KDTree


# =========================
# 1. 数据预处理
# =========================
def remove_zero_columns(train_df, test_df):
    """
    删除列名中包含 zero 的列
    """
    train_df = train_df.loc[:, ~train_df.columns.str.contains("zero", case=False)].copy()
    test_df = test_df.loc[:, ~test_df.columns.str.contains("zero", case=False)].copy()
    return train_df, test_df


def prepare_kdtree_data(train_df, test_df, feature_cols=None, target_col="2urvived"):
    """
    只保留指定特征，处理缺失值，并做归一化
    默认只保留 Age 和 Fare
    """
    train_df, test_df = remove_zero_columns(train_df, test_df)

    if feature_cols is None:
        feature_cols = ["Age", "Fare"]

    train_df = train_df.copy()
    test_df = test_df.copy()

    # 缺失值填充
    for col in feature_cols:
        median_val = train_df[col].median()
        train_df[col] = train_df[col].fillna(median_val)
        test_df[col] = test_df[col].fillna(median_val)

    # 标签缺失兜底
    train_df[target_col] = train_df[target_col].fillna(train_df[target_col].mode()[0])
    test_df[target_col] = test_df[target_col].fillna(test_df[target_col].mode()[0])

    X_train = train_df[feature_cols].values.astype(float)
    y_train = train_df[target_col].values.astype(int)

    X_test = test_df[feature_cols].values.astype(float)
    y_test = test_df[target_col].values.astype(int)

    # 归一化
    min_val = X_train.min(axis=0)
    max_val = X_train.max(axis=0)
    diff = max_val - min_val
    diff[diff == 0] = 1.0

    X_train_norm = (X_train - min_val) / diff
    X_test_norm = (X_test - min_val) / diff

    return {
        "X_train": X_train_norm,
        "y_train": y_train,
        "X_test": X_test_norm,
        "y_test": y_test,
        "feature_cols": feature_cols,
        "target_col": target_col,
        "min_val": min_val,
        "max_val": max_val
    }


# =========================
# 2. 构建 KDTree
# =========================
def build_kdtree(X_train):
    """
    用训练集构建 sklearn 的 KDTree
    """
    return KDTree(X_train)


# =========================
# 3. 查询最近邻
# =========================
def query_k_neighbors(tree, X_test, k=5):
    """
    查询每个测试样本最近的 k 个邻居
    返回距离和下标
    """
    distances, indices = tree.query(X_test, k=k)
    return distances, indices


# =========================
# 4. 多数投票预测
# =========================
def majority_vote(labels):
    """
    对邻居标签做多数投票
    """
    return np.bincount(labels).argmax()


def predict_with_kdtree(tree, X_test, y_train, k=5):
    """
    利用 KDTree 查询最近邻并完成预测
    """
    distances, indices = query_k_neighbors(tree, X_test, k=k)

    predictions = []
    detail_list = []

    for i in range(len(X_test)):
        neighbor_idx = indices[i]
        neighbor_labels = y_train[neighbor_idx]

        pred = majority_vote(neighbor_labels)
        predictions.append(pred)

        detail_list.append({
            "sample_index": i,
            "test_point": X_test[i],
            "neighbor_indices": neighbor_idx.tolist(),
            "neighbor_labels": neighbor_labels.tolist(),
            "prediction": int(pred)
        })

    predictions = np.array(predictions)
    return predictions, detail_list


# =========================
# 5. 评估
# =========================
def evaluate_kdtree_predictions(y_true, y_pred):
    """
    计算准确率
    """
    accuracy = np.mean(y_pred == y_true)
    correct_count = int(np.sum(y_pred == y_true))
    total_count = len(y_true)

    return {
        "accuracy": accuracy,
        "correct_count": correct_count,
        "total_count": total_count
    }


# =========================
# 6. 一站式执行
# =========================
def run_kdtree_task(train_df, test_df, feature_cols=None, target_col="2urvived", k=5):
    """
    一站式执行：
    数据处理 -> 构建 KDTree -> 查询最近邻 -> 投票预测 -> 评估
    """
    data_dict = prepare_kdtree_data(
        train_df=train_df,
        test_df=test_df,
        feature_cols=feature_cols,
        target_col=target_col
    )

    X_train = data_dict["X_train"]
    y_train = data_dict["y_train"]
    X_test = data_dict["X_test"]
    y_test = data_dict["y_test"]

    tree = build_kdtree(X_train)
    predictions, detail_list = predict_with_kdtree(tree, X_test, y_train, k=k)
    eval_result = evaluate_kdtree_predictions(y_test, predictions)

    return {
        "tree": tree,
        "predictions": predictions,
        "details": detail_list,
        "evaluation": eval_result,
        "X_train": X_train,
        "y_train": y_train,
        "X_test": X_test,
        "y_test": y_test
    }


if __name__ == "__main__":
    print("kdtree_task.py 已成功加载。该文件是模块文件，请在 main.py 中调用。")