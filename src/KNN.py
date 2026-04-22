import numpy as np
import pandas as pd
from collections import Counter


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


def fill_missing_with_train_median(train_df, test_df):
    """
    用训练集数值列中位数填充训练集和测试集缺失值
    """
    train_df = train_df.copy()
    test_df = test_df.copy()

    medians = train_df.median(numeric_only=True)
    train_df = train_df.fillna(medians)
    test_df = test_df.fillna(medians)

    return train_df, test_df


def split_features_target(train_df, test_df, target_col="2urvived"):
    """
    划分特征和标签
    """
    X_train = train_df.drop(columns=[target_col]).values.astype(float)
    y_train = train_df[target_col].values.astype(int)

    X_test = test_df.drop(columns=[target_col]).values.astype(float)
    y_test = test_df[target_col].values.astype(int)

    return X_train, y_train, X_test, y_test


def minmax_scale(train_X, test_X):
    """
    使用训练集统计量对训练集和测试集统一归一化
    """
    train_X = np.asarray(train_X, dtype=float)
    test_X = np.asarray(test_X, dtype=float)

    min_val = train_X.min(axis=0)
    max_val = train_X.max(axis=0)
    diff = max_val - min_val
    diff[diff == 0] = 1.0

    train_scaled = (train_X - min_val) / diff
    test_scaled = (test_X - min_val) / diff

    return train_scaled, test_scaled, min_val, max_val


def prepare_titanic_knn_data(train_df, test_df, target_col="2urvived"):
    """
    一站式处理 Titanic KNN 数据：
    删除 zero 列 -> 填缺失 -> 划分特征标签 -> 归一化
    """
    train_df, test_df = remove_zero_columns(train_df, test_df)
    train_df, test_df = fill_missing_with_train_median(train_df, test_df)

    X_train, y_train, X_test, y_test = split_features_target(
        train_df, test_df, target_col=target_col
    )

    X_train_scaled, X_test_scaled, min_val, max_val = minmax_scale(X_train, X_test)

    return {
        "X_train": X_train_scaled,
        "y_train": y_train,
        "X_test": X_test_scaled,
        "y_test": y_test,
        "target_col": target_col,
        "min_val": min_val,
        "max_val": max_val
    }


# =========================
# 2. 评估指标
# =========================
def accuracy_score_manual(y_true, y_pred):
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    return np.mean(y_true == y_pred)


# =========================
# 3. 普通 KNN
# =========================
class KNNClassifier:
    def __init__(self, k=3):
        self.k = k
        self.X_train = None
        self.y_train = None

    def fit(self, X, y):
        self.X_train = np.asarray(X, dtype=float)
        self.y_train = np.asarray(y)

    def predict_one(self, x):
        x = np.asarray(x, dtype=float)

        distances = np.sqrt(np.sum((self.X_train - x) ** 2, axis=1))
        k_idx = np.argsort(distances)[:self.k]
        labels = self.y_train[k_idx]

        vote = Counter(labels).most_common(1)[0][0]
        return vote

    def predict(self, X):
        X = np.asarray(X, dtype=float)
        preds = [self.predict_one(x) for x in X]
        return np.array(preds)

    def score(self, X, y):
        y_pred = self.predict(X)
        return accuracy_score_manual(y, y_pred)


# =========================
# 4. KD-Tree KNN
# =========================
class KDNode:
    def __init__(self, point, label, axis, left, right):
        self.point = point
        self.label = label
        self.axis = axis
        self.left = left
        self.right = right


class KDTreeKNN:
    def __init__(self, k=3):
        self.k = k
        self.n_features = None
        self.root = None

    def fit(self, X, y):
        X = np.asarray(X, dtype=float)
        y = np.asarray(y)

        self.n_features = X.shape[1]
        data = list(zip(X, y))
        self.root = self.build(data, 0)

    def build(self, data, depth):
        if not data:
            return None

        axis = depth % self.n_features
        data.sort(key=lambda item: item[0][axis])
        mid = len(data) // 2

        return KDNode(
            point=data[mid][0],
            label=data[mid][1],
            axis=axis,
            left=self.build(data[:mid], depth + 1),
            right=self.build(data[mid + 1:], depth + 1)
        )

    @staticmethod
    def distance(a, b):
        a = np.asarray(a, dtype=float)
        b = np.asarray(b, dtype=float)
        return np.sqrt(np.sum((a - b) ** 2))

    def search(self, node, target, best):
        if node is None:
            return

        dist = self.distance(node.point, target)
        best.append((dist, node.label))
        best.sort(key=lambda x: x[0])

        if len(best) > self.k:
            best.pop()

        axis = node.axis
        diff = target[axis] - node.point[axis]

        first = node.left if diff < 0 else node.right
        second = node.right if diff < 0 else node.left

        self.search(first, target, best)

        if len(best) < self.k or abs(diff) < best[-1][0]:
            self.search(second, target, best)

    def predict_one(self, x):
        best = []
        self.search(self.root, np.asarray(x, dtype=float), best)

        labels = [label for _, label in best]
        vote = Counter(labels).most_common(1)[0][0]
        return vote

    def predict(self, X):
        X = np.asarray(X, dtype=float)
        preds = [self.predict_one(x) for x in X]
        return np.array(preds)

    def score(self, X, y):
        y_pred = self.predict(X)
        return accuracy_score_manual(y, y_pred)


# =========================
# 5. 批量评估不同 k
# =========================
def evaluate_knn_for_k_range(X_train, y_train, X_test, y_test, k_range=range(3, 11)):
    """
    评估普通 KNN 在不同 k 下的准确率
    """
    results = []

    for k in k_range:
        model = KNNClassifier(k=k)
        model.fit(X_train, y_train)

        y_pred = model.predict(X_test)
        acc = accuracy_score_manual(y_test, y_pred)

        results.append({
            "k": k,
            "accuracy": acc
        })

    return results


def evaluate_kdtree_for_k_range(X_train, y_train, X_test, y_test, k_range=range(3, 11)):
    """
    评估 KD-Tree KNN 在不同 k 下的准确率
    """
    results = []

    for k in k_range:
        model = KDTreeKNN(k=k)
        model.fit(X_train, y_train)

        y_pred = model.predict(X_test)
        acc = accuracy_score_manual(y_test, y_pred)

        results.append({
            "k": k,
            "accuracy": acc
        })

    return results


def extract_accuracy_list(results):
    """
    从结果字典列表中提取 accuracy 列表
    """
    return [item["accuracy"] for item in results]


if __name__ == "__main__":
    print("KNN.py 已成功加载。该文件是模块文件，请在 main.py 中调用。")