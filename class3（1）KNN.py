import pandas as pd
import numpy as np
import time
from collections import Counter
import matplotlib.pyplot as plt

# =========================
# 1. 读取数据
# =========================
train_df = pd.read_csv(r"D:\360MoveData\Users\HW\Desktop\titanic_pubic\homework3\KNN_homework\titanic_train_knn.csv")
test_df = pd.read_csv(r"D:\360MoveData\Users\HW\Desktop\titanic_pubic\homework3\KNN_homework\titanic_test_knn.csv")

print("训练集形状:", train_df.shape)
print("测试集形状:", test_df.shape)

# =========================
# 2. 删除无用列（zero列）
# =========================
train_df = train_df.loc[:, ~train_df.columns.str.contains('zero')]
test_df = test_df.loc[:, ~test_df.columns.str.contains('zero')]

print("清洗后训练集列:", train_df.columns.tolist())

# =========================
# 3. 指定标签列
# =========================
target_col = "2urvived"

# =========================
# 4. 缺失值处理
# =========================
train_df = train_df.fillna(train_df.median(numeric_only=True))
test_df = test_df.fillna(train_df.median(numeric_only=True))

# =========================
# 5. 特征划分
# =========================
X_train = train_df.drop(columns=[target_col]).values.astype(float)
y_train = train_df[target_col].values.astype(int)

X_test = test_df.drop(columns=[target_col]).values.astype(float)
y_test = test_df[target_col].values.astype(int)

# =========================
# 6. 归一化（非常关键）
# =========================
def minmax_scale(train_X, test_X):
    min_val = train_X.min(axis=0)
    max_val = train_X.max(axis=0)
    diff = max_val - min_val
    diff[diff == 0] = 1

    train_scaled = (train_X - min_val) / diff
    test_scaled = (test_X - min_val) / diff
    return train_scaled, test_scaled

X_train, X_test = minmax_scale(X_train, X_test)

# =========================
# 7. 准确率
# =========================
def accuracy(y_true, y_pred):
    return np.mean(y_true == y_pred)

# =========================
# 8. 手写KNN（向量化距离）
# =========================
class MyKNN:
    def __init__(self, k):
        self.k = k

    def fit(self, X, y):
        self.X = X
        self.y = y

    def predict(self, X_test):
        preds = []
        for x in X_test:
            distances = np.sqrt(np.sum((self.X - x) ** 2, axis=1))
            k_idx = np.argsort(distances)[:self.k]
            labels = self.y[k_idx]
            vote = Counter(labels).most_common(1)[0][0]
            preds.append(vote)
        return np.array(preds)

# =========================
# 9. KD-Tree实现
# =========================
class KDNode:
    def __init__(self, point, label, axis, left, right):
        self.point = point
        self.label = label
        self.axis = axis
        self.left = left
        self.right = right

class KDTreeKNN:
    def __init__(self, k):
        self.k = k

    def fit(self, X, y):
        self.n_features = X.shape[1]
        data = list(zip(X, y))
        self.root = self.build(data, 0)

    def build(self, data, depth):
        if not data:
            return None
        axis = depth % self.n_features
        data.sort(key=lambda x: x[0][axis])
        mid = len(data) // 2

        return KDNode(
            data[mid][0],
            data[mid][1],
            axis,
            self.build(data[:mid], depth + 1),
            self.build(data[mid+1:], depth + 1)
        )

    def distance(self, a, b):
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

    def predict(self, X):
        preds = []
        for x in X:
            best = []
            self.search(self.root, x, best)
            labels = [l for _, l in best]
            vote = Counter(labels).most_common(1)[0][0]
            preds.append(vote)
        return np.array(preds)

# =========================
# 10. 遍历k
# =========================
k_range = range(3, 11)

knn_acc = []
kdtree_acc = []

print("\n===== 普通KNN =====")
for k in k_range:
    model = MyKNN(k)
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)
    acc = accuracy(y_test, y_pred)
    knn_acc.append(acc)
    print(f"k={k}, acc={acc:.4f}")

print("\n===== KD-Tree KNN =====")
for k in k_range:
    model = KDTreeKNN(k)
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)
    acc = accuracy(y_test, y_pred)
    kdtree_acc.append(acc)
    print(f"k={k}, acc={acc:.4f}")

# =========================
# 11. 画图
# =========================
plt.plot(list(k_range), knn_acc, marker='o', label='KNN')
plt.plot(list(k_range), kdtree_acc, marker='s', label='KD-Tree')
plt.xlabel("k值")
plt.ylabel("准确率")
plt.title("K值 vs 准确率")
plt.legend()
plt.grid()
plt.show()