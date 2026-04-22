import numpy as np
import pandas as pd
from sklearn.preprocessing import MinMaxScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score


# =========================
# 1. 数据清洗
# =========================
def clean_titanic_data(train_df, test_df):
    """
    对 Titanic 数据做基础清洗：
    1. 年龄缺失值用训练集均值填补
    2. Fare 缺失值用训练集均值填补
    3. Fare 用 IQR 方法截断异常值
    """
    train_df = train_df.copy()
    test_df = test_df.copy()

    if "Age" in train_df.columns:
        age_mean = train_df["Age"].mean()
        train_df["Age"] = train_df["Age"].fillna(age_mean)
        test_df["Age"] = test_df["Age"].fillna(age_mean)

    if "Fare" in train_df.columns:
        fare_mean = train_df["Fare"].mean()
        train_df["Fare"] = train_df["Fare"].fillna(fare_mean)
        test_df["Fare"] = test_df["Fare"].fillna(fare_mean)

        q1 = train_df["Fare"].quantile(0.25)
        q3 = train_df["Fare"].quantile(0.75)
        iqr = q3 - q1
        lower = q1 - 1.5 * iqr
        upper = q3 + 1.5 * iqr

        train_df["Fare"] = train_df["Fare"].clip(lower=lower, upper=upper)
        test_df["Fare"] = test_df["Fare"].clip(lower=lower, upper=upper)

    return train_df, test_df


# =========================
# 2. 删除 zero 列
# =========================
def remove_zero_columns(train_df, test_df):
    """
    删除列名中包含 zero 的列
    """
    train_df = train_df.loc[:, ~train_df.columns.str.contains("zero", case=False)].copy()
    test_df = test_df.loc[:, ~test_df.columns.str.contains("zero", case=False)].copy()
    return train_df, test_df


# =========================
# 3. One-Hot 编码
# =========================
def one_hot_encode_titanic(train_df, test_df):
    """
    对类别列统一做 One-Hot，避免训练集和测试集列不一致
    """
    train_df = train_df.copy()
    test_df = test_df.copy()

    categorical_cols = []
    for col in ["Sex", "Pclass", "Embarked"]:
        if col in train_df.columns:
            categorical_cols.append(col)

    combined_df = pd.concat([train_df, test_df], axis=0, ignore_index=True)
    combined_df = pd.get_dummies(combined_df, columns=categorical_cols, drop_first=False)

    train_encoded = combined_df.iloc[:len(train_df), :].copy()
    test_encoded = combined_df.iloc[len(train_df):, :].copy()

    return train_encoded, test_encoded


# =========================
# 4. 划分特征和标签
# =========================
def split_features_target(train_df, test_df, target_col=None):
    """
    自动识别标签列并划分 X, y
    """
    train_df = train_df.copy()
    test_df = test_df.copy()

    if target_col is None:
        for col in train_df.columns:
            if str(col).lower() in ["survived", "2urvived"]:
                target_col = col
                break

    if target_col is None:
        target_col = train_df.columns[-1]

    X_train = train_df.drop(columns=[target_col])
    y_train = train_df[target_col].astype(int)

    X_test = test_df.drop(columns=[target_col])
    y_test = test_df[target_col].astype(int)

    X_train, X_test = X_train.align(X_test, join="left", axis=1, fill_value=0)

    return X_train, y_train, X_test, y_test, target_col


# =========================
# 5. 归一化
# =========================
def scale_features(X_train, X_test):
    """
    使用训练集拟合 Min-Max，再变换训练集和测试集
    """
    scaler = MinMaxScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    return X_train_scaled, X_test_scaled, scaler


# =========================
# 6. sklearn 逻辑回归
# =========================
def train_sklearn_logistic(X_train, y_train, max_iter=1000):
    model = LogisticRegression(max_iter=max_iter)
    model.fit(X_train, y_train)
    return model


def evaluate_sklearn_logistic(model, X_train, y_train, X_test, y_test):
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


# =========================
# 7. 手写 mini-batch 逻辑回归
# =========================
def sigmoid(z):
    z = np.clip(z, -500, 500)
    return 1 / (1 + np.exp(-z))


def compute_loss(X, y, w, b, lam):
    m = X.shape[0]
    z = np.dot(X, w) + b
    y_hat = sigmoid(z)

    eps = 1e-8
    y_hat = np.clip(y_hat, eps, 1 - eps)

    loss = -np.mean(y * np.log(y_hat) + (1 - y) * np.log(1 - y_hat))
    l2_loss = (lam / (2 * m)) * np.sum(w ** 2)
    return loss + l2_loss


class MiniBatchLogisticRegression:
    def __init__(self, lr=0.1, epochs=300, batch_size=16, lam=0.01, random_state=42):
        self.lr = lr
        self.epochs = epochs
        self.batch_size = batch_size
        self.lam = lam
        self.random_state = random_state

        self.w = None
        self.b = 0.0
        self.loss_history = []

    def fit(self, X, y):
        X = np.asarray(X, dtype=float)
        y = np.asarray(y, dtype=float)

        m, n = X.shape
        self.w = np.zeros(n)
        self.b = 0.0
        self.loss_history = []

        rng = np.random.default_rng(self.random_state)

        for _ in range(self.epochs):
            indices = rng.permutation(m)
            X_shuffled = X[indices]
            y_shuffled = y[indices]

            for start in range(0, m, self.batch_size):
                end = start + self.batch_size
                X_batch = X_shuffled[start:end]
                y_batch = y_shuffled[start:end]

                batch_m = X_batch.shape[0]

                z = np.dot(X_batch, self.w) + self.b
                y_hat = sigmoid(z)

                dw = (1 / batch_m) * np.dot(X_batch.T, (y_hat - y_batch)) + (self.lam / batch_m) * self.w
                db = (1 / batch_m) * np.sum(y_hat - y_batch)

                self.w -= self.lr * dw
                self.b -= self.lr * db

            loss = compute_loss(X, y, self.w, self.b, self.lam)
            self.loss_history.append(loss)

        return self

    def predict_proba(self, X):
        X = np.asarray(X, dtype=float)
        probs = sigmoid(np.dot(X, self.w) + self.b)
        return probs

    def predict(self, X, threshold=0.5):
        probs = self.predict_proba(X)
        return (probs >= threshold).astype(int)

    def score(self, X, y):
        y_pred = self.predict(X)
        return accuracy_score(y, y_pred)


def evaluate_manual_logistic(model, X_train, y_train, X_test, y_test):
    y_pred_train = model.predict(X_train)
    y_pred_test = model.predict(X_test)

    train_acc = accuracy_score(y_train, y_pred_train)
    test_acc = accuracy_score(y_test, y_pred_test)

    return {
        "train_accuracy": train_acc,
        "test_accuracy": test_acc,
        "y_pred_train": y_pred_train,
        "y_pred_test": y_pred_test,
        "loss_history": model.loss_history
    }


# =========================
# 8. 一站式处理 Titanic 逻辑回归数据
# =========================
def prepare_titanic_logistic_data(train_df, test_df, target_col=None):
    """
    整合：
    删除 zero 列 -> 清洗 -> one-hot -> 划分特征标签 -> 归一化
    """
    train_df, test_df = remove_zero_columns(train_df, test_df)
    train_df, test_df = clean_titanic_data(train_df, test_df)
    train_df, test_df = one_hot_encode_titanic(train_df, test_df)

    X_train, y_train, X_test, y_test, target_col = split_features_target(
        train_df, test_df, target_col=target_col
    )

    X_train_scaled, X_test_scaled, scaler = scale_features(X_train, X_test)

    return {
        "X_train": X_train_scaled,
        "y_train": y_train.values if isinstance(y_train, pd.Series) else y_train,
        "X_test": X_test_scaled,
        "y_test": y_test.values if isinstance(y_test, pd.Series) else y_test,
        "scaler": scaler,
        "target_col": target_col,
        "feature_columns": X_train.columns.tolist()
    }