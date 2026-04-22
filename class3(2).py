import pandas as pd
import numpy as np
from sklearn.neighbors import KDTree

# =========================
# 1. 读取数据
# =========================
train_df = pd.read_csv(r"D:\360MoveData\Users\HW\Desktop\titanic_pubic\homework3\KNN_homework\titanic_train_knn.csv")
test_df = pd.read_csv(r"D:\360MoveData\Users\HW\Desktop\titanic_pubic\homework3\KNN_homework\titanic_test_knn.csv")

print("训练集形状:", train_df.shape)
print("测试集形状:", test_df.shape)

# =========================
# 2. 删除 zero 列
# =========================
train_df = train_df.loc[:, ~train_df.columns.str.contains("zero")]
test_df = test_df.loc[:, ~test_df.columns.str.contains("zero")]

print("清洗后训练集列:", train_df.columns.tolist())
print("清洗后测试集列:", test_df.columns.tolist())

# =========================
# 3. 只保留 Age 和 Fare 两个特征
# =========================
feature_cols = ["Age", "Fare"]
target_col = "2urvived"

# 缺失值处理：用训练集对应列中位数填充
for col in feature_cols:
    median_val = train_df[col].median()
    train_df[col] = train_df[col].fillna(median_val)
    test_df[col] = test_df[col].fillna(median_val)

# 标签如果有缺失，一般不会发生，这里保险处理
train_df[target_col] = train_df[target_col].fillna(train_df[target_col].mode()[0])
test_df[target_col] = test_df[target_col].fillna(test_df[target_col].mode()[0])

X_train = train_df[feature_cols].values.astype(float)
y_train = train_df[target_col].values.astype(int)

X_test = test_df[feature_cols].values.astype(float)
y_test = test_df[target_col].values.astype(int)

# =========================
# 4. 归一化
# =========================
min_val = X_train.min(axis=0)
max_val = X_train.max(axis=0)
diff = max_val - min_val
diff[diff == 0] = 1

X_train_norm = (X_train - min_val) / diff
X_test_norm = (X_test - min_val) / diff
train_data = np.column_stack((X_train_norm, y_train))



# =========================
# 7. 用现成 KDTree 做最近邻搜索
# =========================
tree = KDTree(X_train_norm)

# 查询每个测试样本最近的5个邻居
distances, indices = tree.query(X_test_norm, k=5)

# =========================
# 8. 打印每条测试数据的5个最近邻分类结果，并投票预测
# =========================
predictions = []

print("\n================ 每条测试数据的5个最近邻结果 ================\n")

for i in range(len(X_test_norm)):
    neighbor_idx = indices[i]
    neighbor_labels = y_train[neighbor_idx]

    # 多数投票
    pred = np.bincount(neighbor_labels).argmax()
    predictions.append(pred)

    print(f"测试样本 {i + 1}:")
    print(f"  测试点(归一化后) = {X_test_norm[i]}")
    print(f"  5个最近邻下标 = {neighbor_idx.tolist()}")
    print(f"  5个最近邻类别 = {neighbor_labels.tolist()}")
    print(f"  投票预测结果 = {pred}")
    print(f"  真实标签 = {int(y_test[i])}")
    print("-" * 60)

predictions = np.array(predictions)

# =========================
# 9. 计算准确率
# =========================
accuracy = np.mean(predictions == y_test)

print("\n================ 最终结果 ================\n")
print("测试集总数:", len(y_test))
print("预测正确数:", int(np.sum(predictions == y_test)))
print("测试准确率: {:.4f}".format(accuracy))