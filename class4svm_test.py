import pandas as pd
import numpy as np
import pickle
from sklearn.metrics import accuracy_score

# =========================
# 1. 读取测试数据
# =========================
test_df = pd.read_csv(r"D:\360MoveData\Users\HW\Desktop\titanic_pubic\homework3\KNN_homework\titanic_test_knn.csv")

print("原始测试集形状:", test_df.shape)

# =========================
# 2. 删除 zero 列
# =========================
test_df = test_df.loc[:, ~test_df.columns.str.contains("zero")]

print("清洗后测试集列名:", test_df.columns.tolist())

# =========================
# 3. 指定标签列
# =========================
target_col = "2urvived"

# =========================
# 4. 划分特征和标签
# =========================
X_test_df = test_df.drop(columns=[target_col]).copy()
y_test = test_df[target_col].values.astype(int)

# =========================
# 5. 类别特征编码
# =========================
if "Sex" in X_test_df.columns:
    if X_test_df["Sex"].dtype == object:
        X_test_df["Sex"] = X_test_df["Sex"].map({"male": 0, "female": 1})

if "Embarked" in X_test_df.columns:
    if X_test_df["Embarked"].dtype == object:
        X_test_df["Embarked"] = X_test_df["Embarked"].map({"S": 0, "C": 1, "Q": 2})

# 全部转成数值，转不了的变成 NaN
X_test_df = X_test_df.apply(pd.to_numeric, errors="coerce")

# =========================
# 6. 加载训练阶段保存的内容
# =========================
with open("svm_model.pkl", "rb") as f:
    model = pickle.load(f)

with open("imputer.pkl", "rb") as f:
    imputer = pickle.load(f)

with open("scaler.pkl", "rb") as f:
    scaler = pickle.load(f)

with open("feature_columns.pkl", "rb") as f:
    train_columns = pickle.load(f)

# =========================
# 7. 保证测试集列顺序和训练集一致
# =========================
X_test_df = X_test_df.reindex(columns=train_columns)

# =========================
# 8. 缺失值填充 + 归一化
# =========================
X_test_imputed = imputer.transform(X_test_df)
X_test_scaled = scaler.transform(X_test_imputed)

# =========================
# 9. 预测并计算准确率
# =========================
y_pred = model.predict(X_test_scaled)
acc = accuracy_score(y_test, y_pred)

print("预测结果前20个:", y_pred[:20])
print("真实标签前20个:", y_test[:20])
print("测试集准确率: {:.4f}".format(acc))