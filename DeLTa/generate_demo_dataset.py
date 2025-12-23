# generate_demo_dataset.py
# coding=utf-8
import numpy as np
import os
import json
from sklearn.datasets import make_classification, make_regression
from sklearn.model_selection import train_test_split

# ============= 配置参数 =============
DATASET_NAME = "demo"             # 数据集名称
TASK_TYPE = "binclass"           # 可选: "binclass", "multiclass", "regression"
N_NUM_FEATURES = 8               # 数值特征数量
N_CAT_FEATURES = 5               # 类别特征数量（将用整数编码模拟）

N_SAMPLES = 10000                # 总样本数
RANDOM_STATE = 42
# ===================================

# 创建目录
os.makedirs(f"example_datasets/{DATASET_NAME}", exist_ok=True)

# 1. 生成数值特征 X_num 和标签 y
if TASK_TYPE == "binclass":
    X_num, y = make_classification(
        n_samples=N_SAMPLES,
        n_features=N_NUM_FEATURES,
        n_informative=N_NUM_FEATURES // 2,
        n_redundant=N_NUM_FEATURES // 4,
        n_classes=2,
        random_state=RANDOM_STATE
    )
elif TASK_TYPE == "multiclass":
    X_num, y = make_classification(
        n_samples=N_SAMPLES,
        n_features=N_NUM_FEATURES,
        n_informative=N_NUM_FEATURES // 2,
        n_redundant=N_NUM_FEATURES // 4,
        n_classes=4,
        n_clusters_per_class=1,
        random_state=RANDOM_STATE
    )
elif TASK_TYPE == "regression":
    X_num, y = make_regression(
        n_samples=N_SAMPLES,
        n_features=N_NUM_FEATURES,
        n_informative=N_NUM_FEATURES // 2,
        noise=10.0,
        random_state=RANDOM_STATE
    )
    y = y.astype(np.float32)
else:
    raise ValueError("TASK_TYPE must be 'binclass', 'multiclass', or 'regression'")

# 转换为 float32
X_num = X_num.astype(np.float32)

# 2. 生成类别特征（用随机整数模拟）
np.random.seed(RANDOM_STATE)
X_cat = np.random.randint(0, 10, size=(N_SAMPLES, N_CAT_FEATURES), dtype=np.int64)

# 3. 划分 train/val/test (60/20/20)
X_num_train, X_num_temp, y_train, y_temp = train_test_split(X_num, y, test_size=0.4, random_state=RANDOM_STATE, stratify=y if TASK_TYPE != "regression" else None)
X_cat_train, X_cat_temp = train_test_split(X_cat, test_size=0.4, random_state=RANDOM_STATE, stratify=y if TASK_TYPE != "regression" else None)

X_num_val, X_num_test, y_val, y_test = train_test_split(X_num_temp, y_temp, test_size=0.5, random_state=RANDOM_STATE, stratify=y_temp if TASK_TYPE != "regression" else None)
X_cat_val, X_cat_test = train_test_split(X_cat_temp, test_size=0.5, random_state=RANDOM_STATE, stratify=y_temp if TASK_TYPE != "regression" else None)

# 4. 保存为 .npy
np.save(f"example_datasets/{DATASET_NAME}/N_train.npy", X_num_train)
np.save(f"example_datasets/{DATASET_NAME}/N_val.npy", X_num_val)
np.save(f"example_datasets/{DATASET_NAME}/N_test.npy", X_num_test)

np.save(f"example_datasets/{DATASET_NAME}/C_train.npy", X_cat_train)
np.save(f"example_datasets/{DATASET_NAME}/C_val.npy", X_cat_val)
np.save(f"example_datasets/{DATASET_NAME}/C_test.npy", X_cat_test)

np.save(f"example_datasets/{DATASET_NAME}/y_train.npy", y_train)
np.save(f"example_datasets/{DATASET_NAME}/y_val.npy", y_val)
np.save(f"example_datasets/{DATASET_NAME}/y_test.npy", y_test)

# 5. 生成 info.json
info = {
    "task_type": TASK_TYPE,
    "n_num_features": N_NUM_FEATURES,
    "n_cat_features": N_CAT_FEATURES
}
if TASK_TYPE in ["binclass", "multiclass"]:
    info["num_classes"] = len(np.unique(y_train))

with open(f"example_datasets/{DATASET_NAME}/info.json", "w") as f:
    json.dump(info, f, indent=4)

print(f"✅ 合成数据集 '{DATASET_NAME}' 已生成！")
print(f"   路径: example_datasets/{DATASET_NAME}/")
print(f"   任务类型: {TASK_TYPE}")
print(f"   数值特征: {N_NUM_FEATURES}, 类别特征: {N_CAT_FEATURES}")
print(f"   样本数 - Train: {len(y_train)}, Val: {len(y_val)}, Test: {len(y_test)}")