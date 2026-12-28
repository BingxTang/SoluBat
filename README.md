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

## News
- **2026-12**: Released **SoluBat Hybrid** (5-fold ensemble checkpoints included) and the bilingual local web workbench with batch FASTA/CSV prediction and custom dataset training.

## Introduction

**SoluBat** is a hybrid multimodal deep learning framework for high-throughput protein solubility prediction built around a **Bidirectional Mamba (Bi-Mamba)** architecture.

![Figure 1](https://github.com/user-attachments/assets/9478ca65-461c-4352-ae94-4ae9a794bf2f)

## Features

- **SoluBat Hybrid (Default)**: Bi-Mamba core + SE-Gating fusing frozen **ESM-2 650M** representations and **30-dim physicochemical properties** (5-fold ensemble weights included).
- **SoluBat Tiny**: Sequence-only Bi-Mamba (125K params) for fast training/inference without external PLM checkpoints.
- **Batch Solubility Prediction**: Paste FASTA or import `.fasta` / `.fa` / `.csv` / `.tsv` files (up to 256 sequences per batch, max 2,000 residues each with automatic chunking for > 1,022 aa) and export results to CSV.
- **Custom Dataset Training**: Upload your own labeled CSV/TSV dataset in the UI (built-in template, automatic deduplication, and 80/10/10 stratified splitting if `split` is omitted).
- **One-Click Local Workbench**: Bilingual UI (English / 中文) with automatic Python environment detection, dependency installation, and ESM-2 checkpoint download on first use.

## Benchmark (NetSolP / NESG, 1,322 Sequences)

| Model | ROC-AUC | Precision | MCC | Accuracy |
| :--- | :---: | :---: | :---: | :---: |
| **SoluBat Hybrid (5-Fold)** | **0.7809** | **0.8013** | **0.4023** | **0.7126** |
| NetSolP | 0.72 ± 0.02 | 0.75 ± 0.03 | 0.29 ± 0.02 | 0.71 ± 0.06 |
| ProtT5-P | 0.73 ± 0.06 | 0.76 ± 0.03 | 0.32 ± 0.04 | 0.70 ± 0.02 |

*Peak single-fold validation ROC-AUC reaches **0.8237** (Fold 0). At threshold 0.50, MCC reaches **0.4138** and Accuracy reaches **0.7345**. Baseline metrics are from Table 3 of the paper.*

## Usage

### 1. Local Web Workbench (Recommended)

![SoluBat Workbench](assets/workbench.png)

Launch directly — the script auto-detects your environment and installs `requirements.txt` if needed:

- **Windows**: double-click `Start-SoluBat.cmd`
- **Linux / WSL**: `bash start-solubat.sh`
- **Manual CLI**:
  ```shell
  pip install -r requirements.txt
  python scripts/studio.py --open
  ```

In the browser (`http://127.0.0.1:8765`):
- **Overview**: inspect 5-fold validation performance, benchmark comparisons, and start new training runs.
- **Sequence Prediction**: paste FASTA sequences or click **Import File** (`.fasta`, `.fa`, `.csv`, `.tsv`), run prediction, and download CSV results.

### 2. Sequence Solubility Prediction

![Sequence Prediction Demo](assets/sequence-prediction.gif)

1. Switch to the **Sequence Prediction** tab and choose a model (defaults to **SoluBat Hybrid · 5-Fold Ensemble**).
2. Paste sequences in FASTA format, click **Load Example**, or click **Import File** to upload `.fasta` / `.fa` / `.csv` / `.tsv` (up to 256 sequences per batch, max 2,000 residues each; CSV/TSV requires a `sequence` column).
3. Click **Run Prediction** to view solubility probabilities and binary classes, then click **Download CSV** to export.

### 3. Custom Dataset Training

![Custom Dataset Training Demo](assets/custom-training.gif)

Click **+ New Training** → choose **SoluBat Hybrid** or **SoluBat Tiny** → select **Custom Dataset (Upload CSV / TSV)** and upload a file in the following format (template downloadable in UI):

```csv
id,sequence,label,split
P001,MKTAYIAKQRQISFVKSHFSRQ,1,train
P002,MVLSPADKTNVKAAWGKVGAHA,0,val
P003,GLSDGEWQLVLNVWGKVEADIP,1,test
```

- Required columns: `sequence` (1–2,000 aa) and `label` (`1` = soluble, `0` = insoluble).
- Optional columns: `id` and `split` (`train` / `val` / `test`; auto 80/10/10 stratified split if omitted).

### 4. Command-Line Training (Optional)

```shell
# Train SoluBat Hybrid on a custom CSV dataset
python scripts/solubat_mamba_esm.py runs/native/my_run --managed --dataset data.csv --epochs 18 --batch 64

# Train lightweight SoluBat Tiny on a custom CSV dataset
python scripts/native.py runs/native/my_tiny --architecture tiny --dataset data.csv --epochs 15 --batch 64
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
