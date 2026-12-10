# English-to-Portuguese Machine Translation with PTT5 and OPUS-100 — NLP (Extra Activity)

*[Ler em Português](README.pt-br.md)*

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/aj1no/PLN_Atividade_Extra_T5/blob/main/NotebookExtra_T5.ipynb)
[![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?style=flat-square&logo=python&logoColor=white)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0%2B-EE4C2C?style=flat-square&logo=pytorch&logoColor=white)](https://pytorch.org/)
[![PyTorch Lightning](https://img.shields.io/badge/PyTorch%20Lightning-1.9.5-792EE5?style=flat-square&logo=lightning&logoColor=white)](https://lightning.ai/)
[![HuggingFace](https://img.shields.io/badge/HuggingFace-Transformers-FFD21E?style=flat-square&logo=huggingface&logoColor=black)](https://huggingface.co/)
[![SacreBLEU](https://img.shields.io/badge/Metric-SacreBLEU-blue?style=flat-square)](https://github.com/mjpost/sacrebleu)
[![License MIT](https://img.shields.io/badge/License-MIT-green?style=flat-square)](LICENSE)

This repository contains the solution for the **Extra Activity: Fine-Tuning the T5 Model (PTT5) for English-to-Portuguese Translation**, developed for the **Natural Language Processing (NLP)** course.

---

## Academic Information

* **Program:** Data Science (5th Semester)
* **Course:** Natural Language Processing (NLP)
* **Professor:** Leonardo de Lellis Rossi
* **Student:** Rodolfo Vinicius Cima Takemoto
* **Assignment:** Extra Activity (Fine-Tuning T5 / PTT5 for EN -> PT Machine Translation)

---

## Objective and Overview

The main objective of this activity is to perform supervised fine-tuning of the **T5 (Text-to-Text Transfer Transformer)** architecture using the **PTT5** variant ([unicamp-dl/ptt5-small-portuguese-vocab](https://huggingface.co/unicamp-dl/ptt5-small-portuguese-vocab)), pretrained on a Portuguese corpus with a dedicated vocabulary.

### Key Highlights of the Approach:
1. **OPUS-100 (`en-pt`) Dataset:**
   - Training: 100,000 English $\rightarrow$ Portuguese sentence pairs.
   - Validation: 5,000 sentence pairs.
   - Test: 5,000 sentence pairs.
2. **Tokenization and Encoding:**
   - `T5Tokenizer` with controlled truncation and padding (`max_length=128`).
   - Masking target padding positions with `-100` so padding tokens are ignored in the loss computation.
3. **SacreBLEU Metric:**
   - Standardized machine translation evaluation via `sacrebleu.corpus_bleu`, ensuring reproducibility and uniform text preprocessing.
4. **PyTorch Lightning (`pl.LightningModule`):**
   - Modular structure covering training steps, validation with autoregressive generation (`model.generate`), automatic metric logging (`avg_val_loss`, `avg_val_bleu`), checkpointing, and gradient accumulation (`accumulate_grad_batches=2`).

---

## Notebook Structure

The notebook [`NotebookExtra_T5.ipynb`](NotebookExtra_T5.ipynb) is organized into the following stages:

### 1. General Settings and Dependencies
* Global hyperparameters: `model_name="unicamp-dl/ptt5-small-portuguese-vocab"`, `batch_size=64`, `accumulate_grad_batches=2`, `learning_rate=1e-3`, `max_length=128`.
* Installed packages: `sacrebleu`, `pytorch-lightning==1.9.5`, `transformers`, `sentencepiece`, `datasets`, `nvidia-ml-py`.

### 2. Reproducibility and Hardware
* Fixed random seeds (`seed=123`) across `random`, `torch`, and `torch.cuda`.
* GPU VRAM usage monitoring via `pynvml`.
* Google Drive mounting for checkpoint persistence (`epoch=1.ckpt`).

### 3. OPUS-100 Extraction and Splitting
* Streaming loading of `Helsinki-NLP/opus-100` (`en-pt`).
* Reproducible sampling and shuffling (`seed=42`) into train (100k), validation (5k), and test (5k).

### 4. Custom `MyDataset` Class
* Custom `torch.utils.data.Dataset` subclass.
* Parallel encoding of source (English) and target (Portuguese) sentences returning `source_token_ids`, `source_mask`, `target_token_ids`, `target_mask`, and original texts.

### 5. `T5Finetuner` Architecture (PyTorch Lightning)
* **`forward`:** Dual support for supervised training with loss calculation or inference via autoregressive decoding (`generate`).
* **`training_step`:** Forward step execution and live `train_loss` logging.
* **`validation_step` & `test_step`:** Simultaneous loss evaluation and batch text decoding (`tokenizer.batch_decode`).
* **`validation_epoch_end` & `test_epoch_end`:** Corpus-level **SacreBLEU** computation over the full validation/test set plus comparative samples (Target vs. Prediction).
* **`configure_optimizers`:** Adam optimizer with constant learning rate monitoring `avg_val_bleu`.

### 6. Validation and Mini-Batch Overfit Check
* **Fast Dev Run (`fast_dev_run=True`):** Full pipeline sanity check across 1 batch of train/validation/test.
* **Controlled Overfitting (`overfit_batches=0.005`):** Sanity test verifying loss convergence toward 0 on a tiny slice.

### 7. Full Training and Final Evaluation
* Multi-epoch training with automatic checkpointing.
* Blind final test evaluation (`trainer.test`) reporting final SacreBLEU score and sample translations.

---

## Tools Used

In accordance with academic transparency guidelines:

* **Tool:** Google Colab / Antigravity IDE
  * **Usage:** Development environment, script execution, and notebook editing.
* **Tool:** Gemini 3.7 Flash (High) / Antigravity
  * **Usage:** Implementation of `MyDataset` and `T5Finetuner` (PyTorch Lightning), SacreBLEU integration, and documentation structuring.
* **Tool:** Git / GitHub
  * **Usage:** Version control and publishing of the academic repository.

---

## How to Run

### Option 1: Run on Google Colab (Recommended)
Click the badge below to open and run directly on a T4/A100 GPU in Google Colab:

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/aj1no/PLN_Atividade_Extra_T5/blob/main/NotebookExtra_T5.ipynb)

### Option 2: Local Execution

1. Clone the repository:
   ```bash
   git clone https://github.com/aj1no/PLN_Atividade_Extra_T5.git
   cd PLN_Atividade_Extra_T5
   ```

2. Create and activate a virtual environment:
   ```bash
   python -m venv venv
   source venv/bin/activate  # Linux/macOS
   # or
   .\venv\Scripts\activate   # Windows
   ```

3. Install dependencies:
   ```bash
   pip install torch torchvision transformers sentencepiece sacrebleu pytorch-lightning==1.9.5 datasets nvidia-ml-py
   ```

4. Launch Jupyter Notebook:
   ```bash
   jupyter notebook NotebookExtra_T5.ipynb
   ```
