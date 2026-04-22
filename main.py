import argparse
import os
import pickle
import pandas as pd
from sklearn.model_selection import train_test_split

# 导入你写的模块
from src.data_preprocess import load_house_data
from src.linear_regression import (
    prepare_house_regression_data,
    LinearRegressionGD,
    LinearRegressionClosedForm
)
from src.logistic_regression import (
    prepare_titanic_logistic_data,
    train_sklearn_logistic,
    evaluate_sklearn_logistic
)
from src.KNN import (
    prepare_titanic_knn_data,
    evaluate_knn_for_k_range,
    evaluate_kdtree_for_k_range
)
from src.SVM import (
    prepare_titanic_svm_data,
    train_svm_model,
    evaluate_svm_model
)
from src.kdtree_task import run_kdtree_task


# =========================
# 工具函数
# =========================
def save_model(model, name):
    os.makedirs("models", exist_ok=True)
    path = os.path.join("models", name)
    with open(path, "wb") as f:
        pickle.dump(model, f)
    print("模型已保存:", path)


def save_result(text):
    os.makedirs("results", exist_ok=True)
    with open("results/result.txt", "a", encoding="utf-8") as f:
        f.write(text + "\n")


# =========================
# 房价任务
# =========================
def run_house():
    print("\n===== 房价预测 =====")

    X, y, _ = load_house_data("data/house/house_data.csv")

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    data = prepare_house_regression_data(X_train, X_test)
    X_train = data["X_train"]
    X_test = data["X_test"]

    # 梯度下降
    model = LinearRegressionGD(lr=0.01, epochs=2000)
    model.fit(X_train, y_train)

    result = model.evaluate(X_test, y_test)

    print("MSE:", result["mse"])
    print("RMSE:", result["rmse"])
    print("MAE:", result["mae"])
    print("R2:", result["r2"])

    save_model(model, "linear_house.pkl")
    save_result(f"House: MSE={result['mse']}, RMSE={result['rmse']}")


# =========================
# Titanic - KNN
# =========================
def run_knn():
    print("\n===== Titanic KNN =====")

    train_df = pd.read_csv("data/titanic/titanic_train.csv")
    test_df = pd.read_csv("data/titanic/titanic_test.csv")

    data = prepare_titanic_knn_data(train_df, test_df)

    X_train = data["X_train"]
    y_train = data["y_train"]
    X_test = data["X_test"]
    y_test = data["y_test"]

    results = evaluate_knn_for_k_range(X_train, y_train, X_test, y_test)

    best = max(results, key=lambda x: x["accuracy"])

    print("各k结果:", results)
    print("最优k:", best["k"], "准确率:", best["accuracy"])

    save_result(f"KNN best k={best['k']} acc={best['accuracy']}")


# =========================
# Titanic - 逻辑回归
# =========================
def run_logistic():
    print("\n===== Titanic 逻辑回归 =====")

    train_df = pd.read_csv("data/titanic/titanic_train.csv")
    test_df = pd.read_csv("data/titanic/titanic_test.csv")

    data = prepare_titanic_logistic_data(train_df, test_df)

    X_train = data["X_train"]
    y_train = data["y_train"]
    X_test = data["X_test"]
    y_test = data["y_test"]

    model = train_sklearn_logistic(X_train, y_train)
    result = evaluate_sklearn_logistic(model, X_train, y_train, X_test, y_test)

    print("训练集准确率:", result["train_accuracy"])
    print("测试集准确率:", result["test_accuracy"])

    save_model(model, "logistic_titanic.pkl")
    save_result(f"Logistic acc={result['test_accuracy']}")


# =========================
# Titanic - SVM
# =========================
def run_svm():
    print("\n===== Titanic SVM =====")

    train_df = pd.read_csv("data/titanic/titanic_train.csv")
    test_df = pd.read_csv("data/titanic/titanic_test.csv")

    data = prepare_titanic_svm_data(train_df, test_df)

    X_train = data["X_train"]
    y_train = data["y_train"]
    X_test = data["X_test"]
    y_test = data["y_test"]

    model = train_svm_model(X_train, y_train)
    result = evaluate_svm_model(model, X_train, y_train, X_test, y_test)

    print("训练集准确率:", result["train_accuracy"])
    print("测试集准确率:", result["test_accuracy"])

    save_model(model, "svm_titanic.pkl")
    save_result(f"SVM acc={result['test_accuracy']}")


# =========================
# Titanic - KDTree任务
# =========================
def run_kdtree():
    print("\n===== KDTree任务 =====")

    train_df = pd.read_csv("data/titanic/titanic_train.csv")
    test_df = pd.read_csv("data/titanic/titanic_test.csv")

    result = run_kdtree_task(train_df, test_df)

    print("准确率:", result["evaluation"]["accuracy"])
    print("正确数:", result["evaluation"]["correct_count"])

    save_result(f"KDTree acc={result['evaluation']['accuracy']}")


# =========================
# 主函数
# =========================
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--task", type=str, default="all")

    args = parser.parse_args()

    if args.task == "house":
        run_house()

    elif args.task == "knn":
        run_knn()

    elif args.task == "logistic":
        run_logistic()

    elif args.task == "svm":
        run_svm()

    elif args.task == "kdtree":
        run_kdtree()

    elif args.task == "all":
        print("\n====== 开始执行全部任务 ======\n")

        run_house()
        run_knn()
        run_logistic()
        run_svm()
        run_kdtree()

        print("\n====== 全部任务执行完成 ======\n")

    else:
        print("任务错误")


if __name__ == "__main__":
    main()