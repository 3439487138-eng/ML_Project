# ==============================
# Titanic 数据箱线图完整代码
# ==============================

import seaborn as sns
import matplotlib.pyplot as plt
import pandas as pd

# ------------------------------
# 1. 读取数据
# ------------------------------
titanic = sns.load_dataset('titanic')

# 可选：删除缺失值（避免画图报错）
titanic = titanic.dropna(subset=['age', 'fare', 'sex', 'pclass', 'survived'])

# ------------------------------
# 2. 设置风格（论文级）
# ------------------------------
sns.set(style="whitegrid", font_scale=1.2)

# ------------------------------
# 3. 创建 2×2 子图（推荐用于报告）
# ------------------------------
fig, axes = plt.subplots(2, 2, figsize=(12, 10))

# ------------------------------
# (1) 年龄 vs 性别
# ------------------------------
sns.boxplot(
    x='sex',
    y='age',
    data=titanic,
    ax=axes[0, 0]
)
axes[0, 0].set_title('Age Distribution by Sex')

# ------------------------------
# (2) 年龄 vs 生存
# ------------------------------
sns.boxplot(
    x='survived',
    y='age',
    data=titanic,
    ax=axes[0, 1]
)
axes[0, 1].set_title('Age Distribution by Survival')

# ------------------------------
# (3) 票价 vs 舱位等级 ⭐重点
# ------------------------------
sns.boxplot(
    x='pclass',
    y='fare',
    data=titanic,
    ax=axes[1, 0]
)
axes[1, 0].set_title('Fare Distribution by Passenger Class')

# ------------------------------
# (4) 性别 + 生存（多因素）
# ------------------------------
sns.boxplot(
    x='sex',
    y='age',
    hue='survived',
    data=titanic,
    ax=axes[1, 1]
)
axes[1, 1].set_title('Age by Sex and Survival')

# ------------------------------
# 4. 调整布局
# ------------------------------
plt.tight_layout()

# ------------------------------
# 5. 保存图片（论文用）⭐
# ------------------------------
plt.savefig('titanic_boxplots.png', dpi=300)

# ------------------------------
# 6. 显示图像
# ------------------------------
plt.show()