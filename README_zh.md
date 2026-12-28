# SoluBat: A Bidirectional Mamba Framework for High-Throughput Protein Solubility Prediction in Bioprocess Optimization

<p align="center">
  <a href="README.md"><img src="https://img.shields.io/badge/Language-English-e2e8f0?style=for-the-badge" alt="English"></a>
  <a href="README_zh.md"><img src="https://img.shields.io/badge/语言-简体中文-007d70?style=for-the-badge" alt="简体中文"></a>
</p>

<p align="center">
  <a href="https://doi.org/10.1016/j.procbio.2025.12.006"><img src="https://img.shields.io/badge/Process%20Biochemistry-2026-007d70.svg" alt="Paper"></a>
  <a href="#许可证"><img src="https://img.shields.io/badge/License-MIT-blue.svg" alt="License"></a>
  <a href="https://www.python.org/"><img src="https://img.shields.io/badge/Python-3.10+-3776ab.svg" alt="Python"></a>
</p>

## 更新动态
- **2026-12**：发布 **SoluBat Hybrid**（内置 5 折集成权重）与中英文双语本地工作台，支持批量 FASTA/CSV 预测与自建数据集训练。

## 简介

**SoluBat** 是一个基于 **双向 Mamba（Bi-Mamba）** 的高通量蛋白质可溶性预测多模态深度学习框架。

![Figure 1](https://github.com/user-attachments/assets/9478ca65-461c-4352-ae94-4ae9a794bf2f)

## 核心功能

- **SoluBat Hybrid（默认主力）**：Bi-Mamba 核心 + SE-Gating 融合冻结的 **ESM-2 650M** 表征与 **30 维理化性质**（已内置 5 折集成权重）。
- **SoluBat Tiny**：纯序列 Bi-Mamba 轻量版（12.5 万参数），无需 ESM-2 权重即可快速训练与预测。
- **批量可溶性预测**：支持粘贴 FASTA 或导入 `.fasta` / `.fa` / `.csv` / `.tsv` 文件（单批最多 256 条、最长 2,000 残基，超 1,022 残基自动分块），结果一键导出 CSV。
- **自建数据集训练**：支持在网页端直接上传标注好的 CSV/TSV 文件训练（内置模板下载、自动去重，未提供 `split` 列时自动按 80/10/10 分层划分）。
- **一键本地工作台**：支持中英文切换（默认英文），启动脚本自动检测环境、按需安装依赖并在首次使用时自动下载 ESM-2 650M 权重。

## 基准测试（NetSolP / NESG，1,322 条）

| 模型 | ROC-AUC | Precision | MCC | Accuracy |
| :--- | :---: | :---: | :---: | :---: |
| **SoluBat Hybrid（5 折）** | **0.7809** | **0.8013** | **0.4023** | **0.7126** |
| NetSolP | 0.72 ± 0.02 | 0.75 ± 0.03 | 0.29 ± 0.02 | 0.71 ± 0.06 |
| ProtT5-P | 0.73 ± 0.06 | 0.76 ± 0.03 | 0.32 ± 0.04 | 0.70 ± 0.02 |

*单折最高验证 ROC-AUC 达 **0.8237**（Fold 0）；阈值 0.50 下 MCC 达 **0.4138**、Accuracy 达 **0.7345**。基线数据引自原论文 Table 3。*

## 使用方法

### 1. 本地网页工作台（推荐）

![SoluBat 本地工作台](assets/workbench.png)

直接启动即可——脚本会自动检测环境并按需安装 `requirements.txt`：

- **Windows**：双击 `Start-SoluBat.cmd`
- **Linux / WSL**：`bash start-solubat.sh`
- **手动命令行**：
  ```shell
  pip install -r requirements.txt
  python scripts/studio.py --open
  ```

打开浏览器（`http://127.0.0.1:8765`）后：
- **模型概览**：查看 5 折交叉验证表现、测试集基准对比，并可发起新训练任务。
- **序列预测**：粘贴 FASTA 序列或点击 **导入文件**（`.fasta`、`.fa`、`.csv`、`.tsv`），运行预测并导出 CSV。

### 2. 序列可溶性预测

![序列可溶性预测演示](assets/sequence-prediction.gif)

1. 切换到 **序列预测** 页签，选择模型（默认为 **SoluBat Hybrid · 5 折集成**）。
2. 直接粘贴 FASTA 序列、点击 **填入示例**，或点击 **导入文件** 上传 `.fasta` / `.fa` / `.csv` / `.tsv`（单批最多 256 条、单条最长 2,000 残基；CSV/TSV 需包含 `sequence` 列）。
3. 点击 **运行预测** 即可查看每条序列的可溶概率与分类结果，点击 **下载 CSV** 导出。

### 3. 导入自建数据集训练

![导入自建数据集训练演示](assets/custom-training.gif)

点击 **＋ 新建训练** → 选择 **SoluBat Hybrid** 或 **SoluBat Tiny** → 数据方案选择 **导入自建数据集（上传 CSV / TSV）**，按如下格式上传（弹窗内可直接下载模板）：

```csv
id,sequence,label,split
P001,MKTAYIAKQRQISFVKSHFSRQ,1,train
P002,MVLSPADKTNVKAAWGKVGAHA,0,val
P003,GLSDGEWQLVLNVWGKVEADIP,1,test
```

- 必需列：`sequence`（1–2,000 残基）和 `label`（`1` = 可溶，`0` = 难溶）。
- 可选列：`id` 和 `split`（`train` / `val` / `test`；不填时自动按 80/10/10 分层划分）。

### 4. 命令行训练（可选）

```shell
# 使用自建 CSV 训练 SoluBat Hybrid
python scripts/solubat_mamba_esm.py runs/native/my_run --managed --dataset data.csv --epochs 18 --batch 64

# 使用自建 CSV 训练轻量版 SoluBat Tiny
python scripts/native.py runs/native/my_tiny --architecture tiny --dataset data.csv --epochs 15 --batch 64
```

## 原论文实验结果

![ee6be48ea487bb6261b1d97ae4747907](https://github.com/user-attachments/assets/cf9b75eb-4355-431d-9708-6f43f6814d4b)

## 引用

```bibtex
@article{wu2026solubat,
  title={SoluBat: A bidirectional mamba framework for high-throughput protein solubility prediction in bioprocess optimization},
  author={Wu, Linjie and Zhang, Chen and Hu, Zijian and Wang, Xurong and Liu, Hongrong and Zhu, Bin},
  journal={Process Biochemistry},
  volume={161},
  pages={139--151},
  year={2026},
  doi={10.1016/j.procbio.2025.12.006}
}
```

## 许可证

MIT License。
