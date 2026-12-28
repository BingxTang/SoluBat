# SoluBat: A Bidirectional Mamba Framework for High-Throughput Protein Solubility Prediction in Bioprocess Optimization

<p align="center">
  <a href="README.md"><img src="https://img.shields.io/badge/Language-English-007d70?style=for-the-badge" alt="English"></a>
  <a href="README_zh.md"><img src="https://img.shields.io/badge/语言-简体中文-e2e8f0?style=for-the-badge" alt="简体中文"></a>
</p>

<p align="center">
  <a href="https://doi.org/10.1016/j.procbio.2025.12.006"><img src="https://img.shields.io/badge/Process%20Biochemistry-2026-007d70.svg" alt="Paper"></a>
  <a href="#license"><img src="https://img.shields.io/badge/License-MIT-blue.svg" alt="License"></a>
  <a href="https://www.python.org/"><img src="https://img.shields.io/badge/Python-3.10+-3776ab.svg" alt="Python"></a>
</p>

## Introduction

**SoluBat** is a hybrid multimodal deep learning framework for high-throughput protein solubility prediction built around a **Bidirectional Mamba (Bi-Mamba)** architecture.

![Figure 1](https://github.com/user-attachments/assets/9478ca65-461c-4352-ae94-4ae9a794bf2f)

## SoluBat Hybrid & Local Workbench

- **SoluBat Hybrid**: Bi-Mamba core with SE-Gating fusing frozen **ESM-2 650M** (`esm2_t33_650M_UR50D`) representations and **30-dim physicochemical properties** (5-fold ensemble checkpoints included).
- **SoluBat Tiny**: Sequence-only Bi-Mamba (125K params, no ESM-2 required).
- **Workbench UI**: Bilingual (EN / 中文) local web app supporting batch FASTA/CSV prediction (up to 256 sequences, 2,000 aa each) and custom CSV/TSV dataset training.

### Benchmark (NetSolP / NESG, 1,322 Sequences)

| Model | ROC-AUC | Precision | MCC | Accuracy |
| :--- | :---: | :---: | :---: | :---: |
| **SoluBat Hybrid (5-Fold)** | **0.7809** | **0.8013** | **0.4023** | **0.7126** |
| NetSolP | 0.72 ± 0.02 | 0.75 ± 0.03 | 0.29 ± 0.02 | 0.71 ± 0.06 |
| ProtT5-P | 0.73 ± 0.06 | 0.76 ± 0.03 | 0.32 ± 0.04 | 0.70 ± 0.02 |

*Peak single-fold validation ROC-AUC reaches **0.8237** (Fold 0). At threshold 0.50, MCC reaches **0.4138** and Accuracy reaches **0.7345**. Baseline metrics are from Table 3 of the paper.*

### Quick Start

1. Launch directly (auto-detects environment and installs `requirements.txt` if missing; ESM-2 650M is downloaded automatically on first use if not cached):
   - Windows: double-click `Start-SoluBat.cmd`
   - Linux / WSL: `bash start-solubat.sh`
   - Manual CLI: `pip install -r requirements.txt && python scripts/studio.py --open`
2. **Custom Dataset Format** (CSV/TSV; `split` is optional, auto 80/10/10 stratified if omitted):
   ```csv
   id,sequence,label,split
   P001,MKTAYIAKQRQISFVKSHFSRQ,1,train
   P002,MVLSPADKTNVKAAWGKVGAHA,0,val
   P003,GLSDGEWQLVLNVWGKVEADIP,1,test
   ```

## Original Paper Results

![ee6be48ea487bb6261b1d97ae4747907](https://github.com/user-attachments/assets/cf9b75eb-4355-431d-9708-6f43f6814d4b)

## Citation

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

## License

MIT License.
