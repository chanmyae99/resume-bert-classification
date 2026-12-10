# Resume Classification with BERT

A transformer-based Natural Language Processing (NLP) project for classifying resumes into 25 professional categories using a fine-tuned BERT model. The project focuses on data quality, leakage-aware dataset preparation, model fine-tuning, and systematic hyperparameter experimentation.

**Peak validation accuracy: 97.73% | Baseline: 50.00% | 25 classes**

## Overview

Unstructured resumes vary in length, formatting, vocabulary, and writing style, making automated categorization challenging. This project explores how pretrained language models can capture contextual information from resume text to perform multi-class classification.

Rather than fine-tuning a model directly on the raw dataset, the pipeline begins with data quality analysis and preprocessing, followed by tokenization, supervised training, and iterative performance optimization.

## Technical Stack

- **Language:** Python
- **Deep Learning:** PyTorch
- **NLP:** Hugging Face Transformers, BERT (`bert-base-uncased`)
- **Data Processing:** Pandas, NumPy, regular expressions
- **Evaluation:** Scikit-learn, Matplotlib
- **Development Environment:** Google Colab, Jupyter Notebook

## Machine Learning Pipeline

```mermaid
graph TD
    A[Raw Resume Dataset] --> B[Text Quality Analysis]
    B --> C[Deduplication and Preprocessing]
    C --> D[Label Encoding and Stratified Split]
    D --> E[BERT WordPiece Tokenization]
    E --> F[PyTorch DataLoaders]
    F --> G[BERT Fine-Tuning]
    G --> H[Validation and Hyperparameter Experiments]
    H --> I[Performance Analysis]
```

## Dataset and Data Quality

| Metric | Value |
| --- | ---: |
| Original records | 962 |
| Missing values in resume and category columns | 0 |
| Exact duplicate resumes removed | 744 |
| Unique resumes | 218 |
| Professional categories | 25 |
| Training samples | 174 |
| Validation samples | 44 |

Approximately 77.34% of the original records were exact duplicate resume texts. Deduplication was performed **before the train-validation split** to reduce the risk of identical resumes appearing in both sets and inflating evaluation metrics.

The preprocessing pipeline applies lowercasing, special-character removal, whitespace normalization, and consecutive word deduplication. Stemming, lemmatization, and stopword removal were intentionally avoided to retain contextual information for BERT.

## Model Architecture and Training

The model uses `BertForSequenceClassification` initialized from `bert-base-uncased`, with a 12-layer transformer encoder, a hidden size of 768, and a classification head producing logits for 25 categories.

- **Tokenization:** WordPiece with input IDs, attention masks, padding, and truncation.
- **Sequence length:** 512 tokens, selected after analyzing the resume token-length distribution and considering BERT's context limit.
- **Dataset split:** Stratified 80/20 train-validation split with `random_state=42`.
- **Training:** Custom PyTorch training and validation loops, AdamW optimization, and batch size of 8.
- **Regularization:** Weight decay with bias and LayerNorm weights excluded; validation-loss-based early stopping with patience of 3 and minimum improvement of 0.001.
- **Evaluation:** Training and validation loss, accuracy curves, and a per-class classification report in the initial training experiment.

## Experiments and Results

The baseline model was progressively refined through changes to training duration, learning rate, regularization, and stopping criteria.

| Experiment | Epochs run | Learning rate | Weight decay configuration | Peak val. accuracy | Last-epoch val. accuracy |
| --- | ---: | ---: | --- | ---: | ---: |
| Baseline | 7 | 5e-5 | AdamW default | 50.00% | 50.00% |
| Increased epochs | 10 | 5e-5 | AdamW default | 88.64% | 86.36% |
| Reduced learning rate | 30 | 2e-5 | AdamW default | 93.18% | 90.91% |
| Weight decay | 40 | 2e-5 | 0.03, selective | 97.73% | 95.45% |
| Early stopping | 39 | 2e-5 | 0.02, selective | 97.73% | 93.18% |

The highest observed validation accuracy was **97.73% (43 out of 44 resumes)**, an improvement of 47.73 percentage points over the baseline. The early-stopping experiment reached this accuracy at epoch 30 and terminated at epoch 39.

The separate initial training experiment achieved 86.36% validation accuracy, with a macro F1-score of 0.80 and a weighted F1-score of 0.84.

These results are based on saved notebook outputs. They describe validation performance rather than independently measured test performance.

## Repository Structure

| Notebook | Description |
| --- | --- |
| [01_text_quality_analysis.ipynb](notebooks/01_text_quality_analysis.ipynb) | Dataset profiling, duplicate detection, and text quality analysis |
| [02_text_preprocessing.ipynb](notebooks/02_text_preprocessing.ipynb) | Text cleaning, deduplication, and processed dataset export |
| [03_bert_tokenizer.ipynb](notebooks/03_bert_tokenizer.ipynb) | Token-length analysis, tokenization, initial training, and classification report |
| [03_bert_training.ipynb](notebooks/03_bert_training.ipynb) | Baseline training, hyperparameter experiments, and early stopping |

Datasets:
- `data/raw/resume_dataset.csv` — original dataset.
- `data/preprocessed/resume_dataset_preprocessed.csv` — deduplicated, cleaned dataset.

## Running the Project

Clone the repository and open the notebooks in Google Colab in the order listed above. A GPU runtime is recommended for model training. The notebooks use repository-relative dataset paths; ensure the working directory is `notebooks/` and place the exported `resume_dataset_preprocessed.csv` in `data/preprocessed/` if regenerating it.

```bash
git clone https://github.com/chanmyae99/resume-bert-classification.git
```

[Open the model training notebook in Google Colab](https://colab.research.google.com/github/chanmyae99/resume-bert-classification/blob/main/notebooks/03_bert_training.ipynb)

## Limitations and Future Improvements

- The dataset contains only 218 unique resumes, with 44 validation samples across 25 classes. Further evaluation on a larger independent test set is required.
- The validation set was reused for model optimization, so peak validation accuracy may be optimistic.
- Resumes exceeding 512 tokens are truncated, potentially losing relevant information. Chunk-based or long-context classification could be explored.
- Future improvements include reproducible training seeds, robust best-checkpoint persistence and restoration, and evaluation of the optimized model using macro F1 and per-class metrics.
- Before any real-world recruitment use, evaluate bias, privacy, and generalization. The current project is a notebook-based classification experiment, not an automated hiring decision system.
