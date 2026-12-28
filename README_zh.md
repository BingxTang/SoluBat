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

## 简介

**SoluBat** 是一个基于 **双向 Mamba（Bi-Mamba）** 的高通量蛋白质可溶性预测多模态深度学习框架。

![Figure 1](https://github.com/user-attachments/assets/9478ca65-461c-4352-ae94-4ae9a794bf2f)

## SoluBat Hybrid 与本地工作台

- **SoluBat Hybrid**：Bi-Mamba 核心 + SE-Gating 融合冻结的 **ESM-2 650M**（`esm2_t33_650M_UR50D`）与 **30 维理化性质**（已内置 5 折集成权重）。
- **SoluBat Tiny**：纯序列 Bi-Mamba 轻量版（12.5 万参数，无需 ESM-2 权重）。
- **本地工作台**：中英文双语界面（默认英文），支持批量导入 FASTA/CSV 预测（单批最多 256 条、最长 2,000 残基）及自建 CSV/TSV 数据集训练。

### 基准测试（NetSolP / NESG，1,322 条）

| 模型 | ROC-AUC | Precision | MCC | Accuracy |
| :--- | :---: | :---: | :---: | :---: |
| **SoluBat Hybrid（5 折）** | **0.7809** | **0.8013** | **0.4023** | **0.7126** |
| NetSolP | 0.72 ± 0.02 | 0.75 ± 0.03 | 0.29 ± 0.02 | 0.71 ± 0.06 |
| ProtT5-P | 0.73 ± 0.06 | 0.76 ± 0.03 | 0.32 ± 0.04 | 0.70 ± 0.02 |

*单折最高验证 ROC-AUC 达 **0.8237**（Fold 0）；阈值 0.50 下 MCC 达 **0.4138**、Accuracy 达 **0.7345**。基线数据引自原论文 Table 3。*

### 快速开始

1. 一键启动（自动检测环境并按需安装 `requirements.txt`；首次运行 `SoluBat Hybrid` 若本地无 ESM-2 650M 权重将自动下载）：
   - Windows：双击 `Start-SoluBat.cmd`
   - Linux / WSL：`bash start-solubat.sh`
   - 手动命令行：`pip install -r requirements.txt && python scripts/studio.py --open`
2. **自建数据集格式**（CSV/TSV；`split` 可选，不填自动 80/10/10 分层划分）：
   ```csv
   id,sequence,label,split
   P001,MKTAYIAKQRQISFVKSHFSRQ,1,train
   P002,MVLSPADKTNVKAAWGKVGAHA,0,val
   P003,GLSDGEWQLVLNVWGKVEADIP,1,test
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
