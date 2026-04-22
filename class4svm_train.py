import pandas as pd
import numpy as np
import pickle
from sklearn.svm import SVC
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import MinMaxScaler

# =========================
# 1. 读取训练数据
# =========================
train_df = pd.read_csv(r"D:\360MoveData\Users\HW\Desktop\titanic_pubic\homework3\KNN_homework\titanic_train_knn.csv")

print("原始训练集形状:", train_df.shape)

# =========================
# 2. 删除 zero 列
# =========================
train_df = train_df.loc[:, ~train_df.columns.str.contains("zero")]

print("清洗后训练集列名:", train_df.columns.tolist())

# =========================
# 3. 指定标签列
# =========================
target_col = "2urvived"

# =========================
# 4. 划分特征和标签
# =========================
X_train_df = train_df.drop(columns=[target_col]).copy()
y_train = train_df[target_col].values.astype(int)

# =========================
# 5. 类别特征编码
# =========================
if "Sex" in X_train_df.columns:
    if X_train_df["Sex"].dtype == object:
        X_train_df["Sex"] = X_train_df["Sex"].map({"male": 0, "female": 1})

if "Embarked" in X_train_df.columns:
    if X_train_df["Embarked"].dtype == object:
        X_train_df["Embarked"] = X_train_df["Embarked"].map({"S": 0, "C": 1, "Q": 2})

# 全部转成数值，转不了的变成 NaN
X_train_df = X_train_df.apply(pd.to_numeric, errors="coerce")

# =========================
# 6. 缺失值填充
# =========================
imputer = SimpleImputer(strategy="median")
X_train_imputed = imputer.fit_transform(X_train_df)

# =========================
# 7. 归一化
# =========================
scaler = MinMaxScaler()
X_train_scaled = scaler.fit_transform(X_train_imputed)

# =========================
# 8. 训练 SVM 模型
# =========================
# 先用 RBF 核，通常对 Titanic 这类数据表现较稳
model = SVC(kernel="rbf", C=1.0, gamma="scale")
model.fit(X_train_scaled, y_train)

print("SVM 模型训练完成")

# =========================
# 9. 保存模型和预处理器
# =========================
with open("svm_model.pkl", "wb") as f:
    pickle.dump(model, f)

with open("imputer.pkl", "wb") as f:
    pickle.dump(imputer, f)

with open("scaler.pkl", "wb") as f:
    pickle.dump(scaler, f)

with open("feature_columns.pkl", "wb") as f:
    pickle.dump(X_train_df.columns.tolist(), f)

print("模型、缺失值填充器、归一化器、特征列已保存")