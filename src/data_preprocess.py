import pandas as pd
import numpy as np


def remove_zero_columns(train_df, test_df=None):
    """
    删除列名中包含 zero 的列
    """
    train_df = train_df.loc[:, ~train_df.columns.str.contains("zero", case=False)].copy()

    if test_df is not None:
        test_df = test_df.loc[:, ~test_df.columns.str.contains("zero", case=False)].copy()
        return train_df, test_df

    return train_df


def encode_titanic_columns(df):
    """
    对 Titanic 中常见类别列进行编码
    """
    df = df.copy()

    if "Sex" in df.columns and df["Sex"].dtype == object:
        df["Sex"] = df["Sex"].map({"male": 0, "female": 1})

    if "Embarked" in df.columns and df["Embarked"].dtype == object:
        df["Embarked"] = df["Embarked"].map({"S": 0, "C": 1, "Q": 2})

    return df


def fill_missing_with_train_median(train_df, test_df=None):
    """
    用训练集各列中位数填充缺失值
    """
    train_df = train_df.copy()
    medians = train_df.median(numeric_only=True)

    train_df = train_df.fillna(medians)

    if test_df is not None:
        test_df = test_df.copy()
        test_df = test_df.fillna(medians)
        return train_df, test_df

    return train_df


def minmax_fit(X):
    """
    计算归一化所需参数
    """
    X = np.asarray(X, dtype=float)
    x_min = X.min(axis=0)
    x_max = X.max(axis=0)
    diff = x_max - x_min
    diff[diff == 0] = 1.0
    return x_min, x_max


def minmax_transform(X, x_min, x_max):
    """
    依据给定参数做 Min-Max 归一化
    """
    X = np.asarray(X, dtype=float)
    diff = x_max - x_min
    diff[diff == 0] = 1.0
    return (X - x_min) / diff


def train_test_minmax_scale(X_train, X_test):
    """
    对训练集和测试集做统一归一化
    """
    x_min, x_max = minmax_fit(X_train)
    X_train_scaled = minmax_transform(X_train, x_min, x_max)
    X_test_scaled = minmax_transform(X_test, x_min, x_max)
    return X_train_scaled, X_test_scaled, x_min, x_max


def add_bias(X):
    """
    给线性回归 / 逻辑回归添加偏置项
    """
    X = np.asarray(X, dtype=float)
    ones = np.ones((X.shape[0], 1))
    return np.hstack([ones, X])


def load_titanic_train_test(train_path, test_path, target_col="2urvived"):
    """
    统一读取 Titanic 训练集与测试集
    """
    train_df = pd.read_csv(train_path)
    test_df = pd.read_csv(test_path)

    train_df, test_df = remove_zero_columns(train_df, test_df)
    train_df = encode_titanic_columns(train_df)
    test_df = encode_titanic_columns(test_df)
    train_df, test_df = fill_missing_with_train_median(train_df, test_df)

    X_train = train_df.drop(columns=[target_col]).apply(pd.to_numeric, errors="coerce").fillna(0).values
    y_train = train_df[target_col].astype(int).values

    X_test = test_df.drop(columns=[target_col]).apply(pd.to_numeric, errors="coerce").fillna(0).values
    y_test = test_df[target_col].astype(int).values

    return X_train, y_train, X_test, y_test


def load_house_data(data_path, target_col=None):
    """
    读取房价数据
    若未指定 target_col，默认最后一列为标签
    """
    df = pd.read_csv(data_path)

    if target_col is None:
        target_col = df.columns[-1]

    df = df.apply(pd.to_numeric, errors="coerce")
    df = df.fillna(df.median(numeric_only=True))

    X = df.drop(columns=[target_col]).values.astype(float)
    y = df[target_col].values.astype(float)

    return X, y, target_col