from pathlib import Path
import pandas as pd
from sklearn.model_selection import train_test_split
import numpy as np

if __name__ == "__main__":
    # ==================== 修改你的路径 ====================
    root_path = Path("./DataSets/-6_dB_fan/fan")

    data_list = []   # 只收集 normal 数据

    print("正在扫描 normal 数据...\n")

    for machine_dir in sorted(root_path.iterdir()):
        if not machine_dir.is_dir():
            continue

        machine_id = machine_dir.name

        normal_dir = machine_dir / "normal"
        if normal_dir.exists():
            normal_files = sorted(normal_dir.glob("*.wav"))
            print(f"{machine_id} → 找到 {len(normal_files)} 条正常样本")

            for wav_file in normal_files:
                data_list.append({
                    "path": str(wav_file),
                    "label": 0,
                    "machine_id": machine_id,
                    "condition": "normal",
                    "split": "train"          # 临时标记，后续会修改
                })
        else:
            print(f"警告: {machine_id} 下没有 normal 文件夹")

    df_normal = pd.DataFrame(data_list)

    # ==================== 划分 Train / Val / Test ====================
    # 按 machine_id 分层划分，保证每个 machine_id 的比例一致（推荐做法）
    train_dfs = []
    val_dfs = []
    test_normal_dfs = []

    for machine_id, group in df_normal.groupby("machine_id"):
        # 对每个 machine_id 单独划分
        train_val, test_normal = train_test_split(
            group, 
            test_size=0.10,      # 10% 作为 normal 测试集
            random_state=42,
            shuffle=True
        )
        
        train_set, val_set = train_test_split(
            train_val,
            test_size=0.111,     # 约占总 normal 的 10%（0.9 * 0.111 ≈ 0.1）
            random_state=42,
            shuffle=True
        )
        
        train_set = train_set.copy()
        val_set = val_set.copy()
        test_normal = test_normal.copy()
        
        train_set["split"] = "train"
        val_set["split"] = "val"
        test_normal["split"] = "test_normal"
        
        train_dfs.append(train_set)
        val_dfs.append(val_set)
        test_normal_dfs.append(test_normal)

    # 合并
    df_train = pd.concat(train_dfs, ignore_index=True)
    df_val = pd.concat(val_dfs, ignore_index=True)
    df_test_normal = pd.concat(test_normal_dfs, ignore_index=True)

    # ==================== 加载 abnormal 数据（仅用于最终测试） ====================
    abnormal_list = []
    for machine_dir in sorted(root_path.iterdir()):
        if not machine_dir.is_dir():
            continue
        machine_id = machine_dir.name
        abnormal_dir = machine_dir / "abnormal"
        if abnormal_dir.exists():
            for wav_file in sorted(abnormal_dir.glob("*.wav")):
                abnormal_list.append({
                    "path": str(wav_file),
                    "label": 1,
                    "machine_id": machine_id,
                    "condition": "abnormal",
                    "split": "test_abnormal"
                })

    df_test_abnormal = pd.DataFrame(abnormal_list)

    # ==================== 最终合并并保存 ====================
    df = pd.concat([df_train, df_val, df_test_normal, df_test_abnormal], ignore_index=True)

    print("\n" + "="*70)
    print("数据集划分完成（仅 normal 用于训练/验证）:")
    print(f"训练集 (Train)       : {len(df_train):5d} 条 (全部 normal)")
    print(f"验证集 (Val)         : {len(df_val):5d} 条 (全部 normal)")
    print(f"测试集 - Normal      : {len(df_test_normal):5d} 条")
    print(f"测试集 - Abnormal    : {len(df_test_abnormal):5d} 条")
    print(f"总计样本数           : {len(df):5d} 条")
    print("="*70)

    # 按 split 和 machine_id 统计
    print("\n详细统计:")
    print(df.groupby(["split", "machine_id"]).size().unstack(fill_value=0))

    # 保存三个 csv 文件，方便后续使用
    df_train.to_csv("./filelists/fan_train.csv", index=False)
    df_val.to_csv("./filelists/fan_val.csv", index=False)
    df.to_csv("./filelists/fan_full_split.csv", index=False)   # 包含所有数据（推荐训练时用这个）

    print("\n已保存以下文件：")
    print("   • fan_train.csv          ← 用于训练 Autoencoder")
    print("   • fan_val.csv            ← 用于验证")
    print("   • fan_full_split.csv     ← 完整划分（推荐）")