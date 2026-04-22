import numpy as np


# =========================
# 1. 数据处理辅助函数
# =========================
def add_bias(X):
    """
    给特征矩阵添加偏置项 x0=1
    """
    X = np.asarray(X, dtype=float)
    ones = np.ones((X.shape[0], 1))
    return np.hstack([ones, X])


def standardize_fit(X):
    """
    计算标准化所需的均值和标准差
    """
    X = np.asarray(X, dtype=float)
    mean = np.mean(X, axis=0)
    std = np.std(X, axis=0)
    std[std == 0] = 1.0
    return mean, std


def standardize_transform(X, mean, std):
    """
    使用给定均值和标准差对数据做标准化
    """
    X = np.asarray(X, dtype=float)
    std = np.where(std == 0, 1.0, std)
    return (X - mean) / std


def train_test_standardize(X_train, X_test):
    """
    使用训练集参数对训练集和测试集统一标准化
    """
    mean, std = standardize_fit(X_train)
    X_train_std = standardize_transform(X_train, mean, std)
    X_test_std = standardize_transform(X_test, mean, std)
    return X_train_std, X_test_std, mean, std


# =========================
# 2. 评估指标
# =========================
def mse(y_true, y_pred):
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    return np.mean((y_true - y_pred) ** 2)


def rmse(y_true, y_pred):
    return np.sqrt(mse(y_true, y_pred))


def mae(y_true, y_pred):
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    return np.mean(np.abs(y_true - y_pred))


def r2_score_manual(y_true, y_pred):
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)

    ss_res = np.sum((y_true - y_pred) ** 2)
    ss_tot = np.sum((y_true - np.mean(y_true)) ** 2)

    if ss_tot == 0:
        return 0.0
    return 1 - ss_res / ss_tot


# =========================
# 3. 最小二乘法 / 正规方程
# =========================
class LinearRegressionClosedForm:
    """
    线性回归：最小二乘法（正规方程）
    """

    def __init__(self):
        self.w = None

    def fit(self, X, y, add_bias_term=True):
        X = np.asarray(X, dtype=float)
        y = np.asarray(y, dtype=float)

        if add_bias_term:
            X = add_bias(X)

        # 使用伪逆，避免矩阵不可逆报错
        self.w = np.linalg.pinv(X.T @ X) @ X.T @ y
        return self

    def predict(self, X, add_bias_term=True):
        X = np.asarray(X, dtype=float)

        if add_bias_term:
            X = add_bias(X)

        return X @ self.w

    def evaluate(self, X, y, add_bias_term=True):
        y_pred = self.predict(X, add_bias_term=add_bias_term)
        return {
            "mse": mse(y, y_pred),
            "rmse": rmse(y, y_pred),
            "mae": mae(y, y_pred),
            "r2": r2_score_manual(y, y_pred),
            "y_pred": y_pred
        }


# =========================
# 4. 梯度下降法
# =========================
class LinearRegressionGD:
    """
    线性回归：梯度下降
    """

    def __init__(self, lr=0.01, epochs=1000):
        self.lr = lr
        self.epochs = epochs
        self.w = None
        self.loss_history = []

    def fit(self, X, y, add_bias_term=True):
        X = np.asarray(X, dtype=float)
        y = np.asarray(y, dtype=float)

        if add_bias_term:
            X = add_bias(X)

        n_samples, n_features = X.shape
        self.w = np.zeros(n_features)
        self.loss_history = []

        for _ in range(self.epochs):
            y_pred = X @ self.w
            error = y_pred - y

            grad = (X.T @ error) / n_samples
            self.w -= self.lr * grad

            loss = np.mean(error ** 2)
            self.loss_history.append(loss)

        return self

    def predict(self, X, add_bias_term=True):
        X = np.asarray(X, dtype=float)

        if add_bias_term:
            X = add_bias(X)

        return X @ self.w

    def evaluate(self, X, y, add_bias_term=True):
        y_pred = self.predict(X, add_bias_term=add_bias_term)
        return {
            "mse": mse(y, y_pred),
            "rmse": rmse(y, y_pred),
            "mae": mae(y, y_pred),
            "r2": r2_score_manual(y, y_pred),
            "y_pred": y_pred,
            "loss_history": self.loss_history
        }


# =========================
# 5. 一站式预处理接口
# =========================
def prepare_house_regression_data(X_train, X_test, use_standardize=True):
    """
    对房价数据做预处理：
    1. 可选标准化
    2. 返回训练集、测试集和标准化参数
    """
    X_train = np.asarray(X_train, dtype=float)
    X_test = np.asarray(X_test, dtype=float)

    if use_standardize:
        X_train_processed, X_test_processed, mean, std = train_test_standardize(X_train, X_test)
        return {
            "X_train": X_train_processed,
            "X_test": X_test_processed,
            "mean": mean,
            "std": std
        }
    else:
        return {
            "X_train": X_train,
            "X_test": X_test,
            "mean": None,
            "std": None
        }


if __name__ == "__main__":
    print("linear_regression.py 已成功加载。该文件是模块文件，请在 main.py 中调用。")