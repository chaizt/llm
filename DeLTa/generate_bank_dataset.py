# generate_bank_dataset.py
import numpy as np
import os
from ucimlrepo import fetch_ucirepo
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder

# 创建目录
os.makedirs("example_datasets/bank", exist_ok=True)

# 获取数据
bank_marketing = fetch_ucirepo(id=222)
X = bank_marketing.data.features
y = bank_marketing.data.targets

# 打印所有列名，确认真实字段名
print("✅ Available columns in the dataset:")
print(X.columns.tolist())

# 将目标变量 "yes"/"no" 转为 1/0
y = (y['y'] == 'yes').astype(int).values  # shape: (45211,)

# 分离数值和类别特征 —— 根据上面打印的列名调整！
# 分离数值和类别特征
# 分离数值和类别特征
num_cols = ['age', 'balance', 'duration', 'campaign', 'pdays', 'previous']  # ✅ 正确：移除了 'day'
# 或者，如果你想使用 'day_of_week'：
# num_cols = ['age', 'balance', 'day_of_week', 'duration', 'campaign', 'pdays', 'previous']
cat_cols = ['job', 'marital', 'education', 'default', 'housing', 'loan', 'contact', 'month', 'poutcome']
X_num = X[num_cols].values.astype(np.float32)
X_cat = X[cat_cols].values

# 对类别特征进行标签编码（转为整数）
X_cat_encoded = np.zeros_like(X_cat, dtype=int)
for i in range(X_cat.shape[1]):
    le = LabelEncoder()
    X_cat_encoded[:, i] = le.fit_transform(X_cat[:, i])

# 划分 train/val/test (按原数据集比例: ~64/16/20)
X_num_train, X_num_temp, y_train, y_temp = train_test_split(
    X_num, y, test_size=0.36, random_state=42, stratify=y
)
X_cat_train, X_cat_temp = train_test_split(
    X_cat_encoded, test_size=0.36, random_state=42, stratify=y
)

X_num_val, X_num_test, y_val, y_test = train_test_split(
    X_num_temp, y_temp, test_size=0.556, random_state=42, stratify=y_temp
)
X_cat_val, X_cat_test = train_test_split(
    X_cat_temp, test_size=0.556, random_state=42, stratify=y_temp
)

# 保存为 .npy
np.save("example_datasets/bank/N_train.npy", X_num_train)
np.save("example_datasets/bank/N_val.npy", X_num_val)
np.save("example_datasets/bank/N_test.npy", X_num_test)

np.save("example_datasets/bank/C_train.npy", X_cat_train)
np.save("example_datasets/bank/C_val.npy", X_cat_val)
np.save("example_datasets/bank/C_test.npy", X_cat_test)

np.save("example_datasets/bank/y_train.npy", y_train)
np.save("example_datasets/bank/y_val.npy", y_val)
np.save("example_datasets/bank/y_test.npy", y_test)

print("✅ Bank dataset generated successfully in example_datasets/bank/")
print(f"Train size: {len(y_train)}, Val: {len(y_val)}, Test: {len(y_test)}")