import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.preprocessing import MinMaxScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score

# =========================
# 1. 读取数据
# =========================
train_df = pd.read_csv(r"D:\360MoveData\Users\HW\Desktop\titanic_pubic\logistics_regression_homework\titanic_train.csv")
test_df = pd.read_csv(r"D:\360MoveData\Users\HW\Desktop\titanic_pubic\logistics_regression_homework\titanic_test.csv")

# =========================
# 2. 删除全0列（以训练集为准）
# =========================
zero_cols = [col for col in train_df.columns if (train_df[col] == 0).all()]

train_df = train_df.drop(columns=zero_cols)
test_df = test_df.drop(columns=zero_cols, errors='ignore')

# =========================
# 3. 数据清洗函数（统一处理）
# =========================
# 年龄有缺失值，票价有异常值
# ====== TODO: 学生完成 ======
def clean_data(train_df, test_df):
    train_df = train_df.copy()
    test_df = test_df.copy()

    # 处理年龄缺失值：用训练集年龄均值填补
    if 'Age' in train_df.columns:
        age_mean = train_df['Age'].mean()
        train_df['Age'] = train_df['Age'].fillna(age_mean)
        test_df['Age'] = test_df['Age'].fillna(age_mean)

    # 处理 Fare 缺失值和异常值
    if 'Fare' in train_df.columns:
        fare_mean = train_df['Fare'].mean()
        train_df['Fare'] = train_df['Fare'].fillna(fare_mean)
        test_df['Fare'] = test_df['Fare'].fillna(fare_mean)

        # 用 IQR 方法对异常值进行截断，而不是直接删除
        Q1 = train_df['Fare'].quantile(0.25)
        Q3 = train_df['Fare'].quantile(0.75)
        IQR = Q3 - Q1
        lower = Q1 - 1.5 * IQR
        upper = Q3 + 1.5 * IQR

        train_df['Fare'] = train_df['Fare'].clip(lower=lower, upper=upper)
        test_df['Fare'] = test_df['Fare'].clip(lower=lower, upper=upper)

    return train_df, test_df


train_df, test_df = clean_data(train_df, test_df)

# =========================
# 4. One-Hot 编码（含 pclass）
# =========================
# 部分特征是类别特征，需要转换成onehot编码
# ====== TODO: 学生完成 ======
categorical_cols = []
for col in ['Sex', 'Pclass', 'Embarked']:
    if col in train_df.columns:
        categorical_cols.append(col)

# 合并后统一编码，避免训练集和测试集列不一致
combined_df = pd.concat([train_df, test_df], axis=0, ignore_index=True)
combined_df = pd.get_dummies(combined_df, columns=categorical_cols, drop_first=False)

# 再拆回训练集和测试集
train_df = combined_df.iloc[:len(train_df), :].copy()
test_df = combined_df.iloc[len(train_df):, :].copy()
# =========================
# 5. 划分特征和标签
# =========================
# ====== TODO: 学生完成 ======
target_col = None
for col in train_df.columns:
    if str(col).lower() in ['survived', '2urvived']:
        target_col = col
        break

if target_col is None:
    target_col = train_df.columns[-1]

X_train = train_df.drop(columns=[target_col])
y_train = train_df[target_col].astype(int)

X_test = test_df.drop(columns=[target_col])
y_test = test_df[target_col].astype(int)

# 保证训练集和测试集特征列完全一致
X_train, X_test = X_train.align(X_test, join='left', axis=1, fill_value=0)


# =========================
# 6. 归一化（测试集和训练集都需要归一化）
# =========================
# ====== TODO: 学生完成 ======
scaler = MinMaxScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)


# =========================
# 7. 训练逻辑回归模型（利用sklearn的LogisticRegression方法直接计算）
# =========================
# ====== TODO: 学生完成 ======
model = LogisticRegression(max_iter=1000)
model.fit(X_train, y_train)


# =========================
# 8. 训练逻辑回归模型（手写逻辑回归，用mini-batch，带L2正则，记录loss，画出loss曲线）
# =========================
# ====== TODO: 学生完成 ======
def sigmoid(z):
    return 1 / (1 + np.exp(-z))

def compute_loss(X, y, w, b, lam):
    m = X.shape[0]
    z = np.dot(X, w) + b
    y_hat = sigmoid(z)

    # 防止 log(0)
    eps = 1e-8
    y_hat = np.clip(y_hat, eps, 1 - eps)

    loss = -np.mean(y * np.log(y_hat) + (1 - y) * np.log(1 - y_hat))
    l2_loss = (lam / (2 * m)) * np.sum(w ** 2)
    return loss + l2_loss

def mini_batch_logistic_regression(X, y, lr=0.1, epochs=300, batch_size=16, lam=0.01):
    m, n = X.shape
    w = np.zeros(n)
    b = 0.0
    loss_history = []

    for epoch in range(epochs):
        # 每轮打乱数据
        indices = np.random.permutation(m)
        X_shuffled = X[indices]
        y_shuffled = y.iloc[indices].values if isinstance(y, pd.Series) else y[indices]

        for start in range(0, m, batch_size):
            end = start + batch_size
            X_batch = X_shuffled[start:end]
            y_batch = y_shuffled[start:end]

            batch_m = X_batch.shape[0]

            z = np.dot(X_batch, w) + b
            y_hat = sigmoid(z)

            # 梯度
            dw = (1 / batch_m) * np.dot(X_batch.T, (y_hat - y_batch)) + (lam / batch_m) * w
            db = (1 / batch_m) * np.sum(y_hat - y_batch)

            # 参数更新
            w -= lr * dw
            b -= lr * db

        # 每轮记录一次总loss
        loss = compute_loss(X, y.values if isinstance(y, pd.Series) else y, w, b, lam)
        loss_history.append(loss)

    return w, b, loss_history

def predict_manual(X, w, b):
    probs = sigmoid(np.dot(X, w) + b)
    return (probs >= 0.5).astype(int)

# 手写模型训练
w, b, loss_history = mini_batch_logistic_regression(
    X_train, y_train, lr=0.1, epochs=300, batch_size=16, lam=0.01
)

# 绘制 loss 曲线
plt.figure(figsize=(8, 5))
plt.plot(range(1, len(loss_history) + 1), loss_history)
plt.xlabel('Epoch')
plt.ylabel('Loss')
plt.title('Mini-batch Logistic Regression Loss Curve')
plt.grid(True)
plt.show()

# 手写模型在训练集和测试集上的准确率
y_pred_train_manual = predict_manual(X_train, w, b)
y_pred_test_manual = predict_manual(X_test, w, b)

accuracy_train_manual = accuracy_score(y_train, y_pred_train_manual)
accuracy_test_manual = accuracy_score(y_test, y_pred_test_manual)

print("手写mini-batch逻辑回归训练集准确率:", accuracy_train_manual)
print("手写mini-batch逻辑回归测试集准确率:", accuracy_test_manual)


# =========================
# 9. 在训练集和测试集上评估分别评估，为了看是否有过拟合
# =========================
y_pred_train = model.predict(X_train)

accuracy_train = accuracy_score(y_train, y_pred_train)

y_pred = model.predict(X_test)

accuracy = accuracy_score(y_test, y_pred)

print("训练集预测准确率:", accuracy_train)
print("测试集预测准确率:", accuracy)
