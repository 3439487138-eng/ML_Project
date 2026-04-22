import numpy as np
import pandas as pd
from sklearn.svm import SVC
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import accuracy_score


# =========================
# 1. 删除 zero 列
# =========================
def remove_zero_columns(train_df, test_df):
    """
    删除列名中包含 zero 的列
    """
    train_df = train_df.loc[:, ~train_df.columns.str.contains("zero", case=False)].copy()
    test_df = test_df.loc[:, ~test_df.columns.str.contains("zero", case=False)].copy()
    return train_df, test_df


# =========================
# 2. 类别特征编码
# =========================
def encode_titanic_columns(train_df, test_df):
    """
    对 Titanic 中常见类别列做编码
    Sex: male->0, female->1
    Embarked: S->0, C->1, Q->2
    """
    train_df = train_df.copy()
    test_df = test_df.copy()

    if "Sex" in train_df.columns:
        if train_df["Sex"].dtype == object:
            train_df["Sex"] = train_df["Sex"].map({"male": 0, "female": 1})
        if test_df["Sex"].dtype == object:
            test_df["Sex"] = test_df["Sex"].map({"male": 0, "female": 1})

    if "Embarked" in train_df.columns:
        if train_df["Embarked"].dtype == object:
            train_df["Embarked"] = train_df["Embarked"].map({"S": 0, "C": 1, "Q": 2})
        if test_df["Embarked"].dtype == object:
            test_df["Embarked"] = test_df["Embarked"].map({"S": 0, "C": 1, "Q": 2})

    return train_df, test_df


# =========================
# 3. 缺失值填充
# =========================
def fill_missing_with_train_median(train_df, test_df):
    """
    用训练集数值列中位数填充训练集和测试集
    """
    train_df = train_df.copy()
    test_df = test_df.copy()

    medians = train_df.median(numeric_only=True)
    train_df = train_df.fillna(medians)
    test_df = test_df.fillna(medians)

    return train_df, test_df


# =========================
# 4. 划分特征和标签
# =========================
def split_features_target(train_df, test_df, target_col="2urvived"):
    """
    划分特征和标签
    """
    X_train_df = train_df.drop(columns=[target_col]).copy()
    y_train = train_df[target_col].astype(int).values

    X_test_df = test_df.drop(columns=[target_col]).copy()
    y_test = test_df[target_col].astype(int).values

    # 全部转成数值，转不了的变成 NaN
    X_train_df = X_train_df.apply(pd.to_numeric, errors="coerce")
    X_test_df = X_test_df.apply(pd.to_numeric, errors="coerce")

    # 保证训练集和测试集列顺序一致
    X_test_df = X_test_df.reindex(columns=X_train_df.columns)

    # 再做一次兜底填充
    train_medians = X_train_df.median(numeric_only=True)
    X_train_df = X_train_df.fillna(train_medians)
    X_test_df = X_test_df.fillna(train_medians)

    return X_train_df, y_train, X_test_df, y_test


# =========================
# 5. 归一化
# =========================
def scale_features(X_train_df, X_test_df):
    """
    使用训练集拟合 Min-Max，再变换训练集和测试集
    """
    scaler = MinMaxScaler()
    X_train_scaled = scaler.fit_transform(X_train_df)
    X_test_scaled = scaler.transform(X_test_df)
    return X_train_scaled, X_test_scaled, scaler


# =========================
# 6. 一站式 Titanic SVM 数据预处理
# =========================
def prepare_titanic_svm_data(train_df, test_df, target_col="2urvived"):
    """
    整合：
    删除 zero 列 -> 编码 -> 填缺失 -> 划分特征标签 -> 归一化
    """
    train_df, test_df = remove_zero_columns(train_df, test_df)
    train_df, test_df = encode_titanic_columns(train_df, test_df)
    train_df, test_df = fill_missing_with_train_median(train_df, test_df)

    X_train_df, y_train, X_test_df, y_test = split_features_target(
        train_df, test_df, target_col=target_col
    )

    X_train_scaled, X_test_scaled, scaler = scale_features(X_train_df, X_test_df)

    return {
        "X_train": X_train_scaled,
        "y_train": y_train,
        "X_test": X_test_scaled,
        "y_test": y_test,
        "scaler": scaler,
        "target_col": target_col,
        "feature_columns": X_train_df.columns.tolist()
    }


# =========================
# 7. SVM 分类器
# =========================
class SVMClassifier:
    def __init__(self, kernel="rbf", C=1.0, gamma="scale"):
        self.kernel = kernel
        self.C = C
        self.gamma = gamma
        self.model = SVC(kernel=self.kernel, C=self.C, gamma=self.gamma)

    def fit(self, X, y):
        self.model.fit(X, y)
        return self

    def predict(self, X):
        return self.model.predict(X)

    def score(self, X, y):
        return self.model.score(X, y)


# =========================
# 8. 训练与评估接口
# =========================
def train_svm_model(X_train, y_train, kernel="rbf", C=1.0, gamma="scale"):
    model = SVMClassifier(kernel=kernel, C=C, gamma=gamma)
    model.fit(X_train, y_train)
    return model


def evaluate_svm_model(model, X_train, y_train, X_test, y_test):
    y_pred_train = model.predict(X_train)
    y_pred_test = model.predict(X_test)

    train_acc = accuracy_score(y_train, y_pred_train)
    test_acc = accuracy_score(y_test, y_pred_test)

    return {
        "train_accuracy": train_acc,
        "test_accuracy": test_acc,
        "y_pred_train": y_pred_train,
        "y_pred_test": y_pred_test
    }


if __name__ == "__main__":
    print("SVM.py 已成功加载。该文件是模块文件，请在 main.py 中调用。")