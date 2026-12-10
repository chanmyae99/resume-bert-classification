# Resume Classification with BERT

A transformer-based NLP project that fine-tunes a pretrained BERT model to classify unstructured resume text into 25 professional categories.

The project investigates how data quality, model-compatible text preprocessing, sequence-length constraints and training hyperparameters affect multi-class classification performance. The implementation uses custom PyTorch training loops rather than an end-to-end training abstraction, making the optimization and evaluation process explicit.

| Peak validation accuracy | Baseline accuracy | Target classes | Unique resumes |
| :---: | :---: | :---: | :---: |
| **97.73%** | 50.00% | 25 | 218 |

> Results are measured on a 44-sample validation set reused for model development, not on an independent test set.

## 1. Problem Definition and Approach

Resume documents contain heterogeneous information, including technical skills, education, work experience and professional qualifications. Formatting, document length and terminology vary substantially between resumes.

The task is formulated as **single-label, multi-class text classification**: given the text of a resume, predict one of 25 predefined professional categories, such as Data Science, Java Developer or Mechanical Engineer. It is not a candidate suitability or hiring decision model.

BERT was selected as a contextual language model rather than a purely keyword-based classifier. Its bidirectional self-attention can represent words in relation to surrounding text, while transfer learning provides a pretrained representation instead of requiring a language model to be trained from scratch on a small labeled dataset. Traditional bag-of-words models would provide a useful complementary baseline, but were not evaluated in this repository.

## 2. Pipeline Architecture

```mermaid
flowchart TD
    A[Raw resume CSV] --> B[Data quality profiling]
    B --> C[Exact duplicate removal]
    C --> D[Text normalization]
    D --> E[Processed resume CSV]
    E --> F[Label encoding]
    F --> G[Stratified train-validation split]
    G --> H[WordPiece tokenization]
    H --> I[PyTorch datasets and DataLoaders]
    I --> J[Pretrained BERT fine-tuning]
    J --> K[Validation loss and accuracy]
    K --> L[Hyperparameter experiments]
    L --> J
    K --> M[Performance analysis]
```

**Technology stack:** Python, PyTorch, Hugging Face Transformers, Pandas, NumPy, scikit-learn, Matplotlib, Google Colab and Jupyter Notebook.

## 3. Data Quality Analysis

**Notebook:** [01_text_quality_analysis.ipynb](notebooks/01_text_quality_analysis.ipynb)

The raw dataset contains 962 records with two columns: `Resume` (input text) and `Category` (target label). Before applying transformations, the dataset was profiled in its original form to identify issues that could affect model input quality or evaluation validity.

### 3.1 Completeness and uniqueness

| Check | Method | Observed result |
| --- | --- | ---: |
| Schema and record count | Pandas `info()` | 962 records, 2 columns |
| Missing values | `isnull().sum()` | 0 in both columns |
| Exact duplicate resume texts | `duplicated().sum()` | 744 duplicates |
| Distinct raw resume texts | Exact text matching | 218 |

The most significant finding was that **77.34% of the original records were duplicate resume texts**. Randomly splitting the original dataset could place identical examples in training and validation, allowing the model to memorize inputs rather than generalize to unseen documents. This finding motivated deduplication before splitting.

### 3.2 Text quality profiling

| Dimension | Analysis method | Finding and engineering implication |
| --- | --- | --- |
| Document length | Character count per resume | Mean: 3,161; median: 2,355; range: 142–14,816. A separate token-length analysis is necessary to determine BERT input constraints. |
| Capitalization | Uppercase character ratio among cased letters (with a denominator offset of 1) | Mean: 12.75%; inconsistent formatting motivates case normalization for an uncased model. |
| Special characters | Regex-based inspection of non-word, non-whitespace symbols | Formatting symbols and encoding artifacts were observed; normalization can reduce noise. |
| Line breaks | Count of newline and carriage-return characters | Mean: 85.53 per resume; irregular document formatting motivates whitespace normalization. |
| Repeated words | Frequency analysis using `Counter`, identifying words occurring more than three times | Repeated skills and formatting tokens were observed; unnecessary adjacent repetitions can be removed without globally deleting repeated terms. |

Raw text samples were also inspected qualitatively to understand the structure of skills, education and work experience. The purpose was to make preprocessing decisions based on observed data rather than apply a generic NLP cleaning pipeline.

## 4. Text Preprocessing and Leakage-Aware Preparation

**Notebook:** [02_text_preprocessing.ipynb](notebooks/02_text_preprocessing.ipynb)

Transformations are applied to a copy of the original DataFrame. The raw dataset and retained category labels are preserved separately from the processed text, allowing before-and-after inspection.

| Step | Implementation | Rationale |
| --- | --- | --- |
| Exact deduplication | `drop_duplicates(subset=["Resume"])` | Prevent identical raw resume texts from crossing the training-validation boundary. |
| Case normalization | Convert text to lowercase | Standardize text formatting and align with the uncased BERT tokenizer. This is redundant with the tokenizer's own lowercasing but makes the stored text consistent. |
| Special-character removal | Replace characters outside lowercase ASCII letters, digits and whitespace with spaces | Reduce formatting artifacts and avoid merging adjacent words when removing punctuation. |
| Whitespace normalization | Collapse whitespace sequences into a single space and trim | Standardize inconsistent spacing, tabs and line breaks. |
| Consecutive word deduplication | Compare each word with the previously retained word | Remove immediate repetitions while retaining legitimate repeated terms elsewhere in a document. |

The notebook includes before-and-after text examples and confirms that the exact raw duplicate count drops from 744 to zero after the deduplication step.

Stemming, lemmatization and stopword removal were deliberately excluded because BERT relies on contextual token sequences, not just isolated keyword frequencies. No text augmentation was applied.

**Trade-offs:** The character filter is intentionally simple but can alter meaningful technical terms such as `C++`, `C#` and `.NET`. A domain-aware normalization strategy would preserve such identifiers. Exact deduplication also does not establish that near-duplicates, label conflicts or duplicates introduced by subsequent cleaning are absent; these require additional checks.

The resulting dataset contains 218 records and is stored at `data/preprocessed/resume_dataset_preprocessed.csv`.

## 5. Label Encoding and Dataset Split

**Notebooks:** [03_bert_tokenizer.ipynb](notebooks/03_bert_tokenizer.ipynb) and [03_bert_training.ipynb](notebooks/03_bert_training.ipynb)

The 25 category names are converted into integer class IDs using scikit-learn's `LabelEncoder`. This allows the classification loss to compare model logits against a numerical target for each resume.

A stratified 80/20 train-validation split is performed after preprocessing:

```python
train_texts, val_texts, train_labels, val_labels = train_test_split(
    df["Resume"].tolist(),
    df["label"].tolist(),
    test_size=0.2,
    random_state=42,
    stratify=df["label"]
)
```

| Partition | Samples |
| --- | ---: |
| Training | 174 |
| Validation | 44 |

Stratification was chosen to approximately preserve class proportions in each partition, which is particularly important for a small multi-class dataset. The fixed split seed allows the experiments to use the same partition. It does not guarantee reproducible model training because initialization and sampling seeds were not fully controlled.

## 6. BERT Tokenization and Input Representation

### 6.1 Tokenizer selection

The project uses `BertTokenizer.from_pretrained("bert-base-uncased")` to match the vocabulary and token ID mapping of the pretrained model. A separate vocabulary is not learned from the small resume dataset.

WordPiece tokenization decomposes words into subword units, allowing the model to represent less frequent terms through reusable vocabulary pieces. For example, one of the notebook's recorded tokenization samples decomposes the misspelled word `managent` into `manage` and `##nt`.

### 6.2 Sequence length analysis

Character counts are not equivalent to model token counts. The WordPiece tokenizer was applied to all 218 processed documents to measure actual token lengths before selecting the input size.

| Statistic | WordPiece tokens (before special tokens) |
| --- | ---: |
| Minimum | 19 |
| Median | 344.50 |
| Mean | 461.29 |
| 75th percentile | 616 |
| 95th percentile | 1,240.40 |
| Maximum | 2,316 |

The saved numerical outputs are used here rather than approximate values in notebook narrative.

**Why 512 tokens?** BERT Base has 512 pretrained positional embeddings. The project uses the maximum supported sequence length rather than a smaller limit such as 128 or 256, retaining more resume content at the cost of higher computation and memory usage. The analysis also reveals that many documents are longer than the supported context.

### 6.3 Encoding strategy

```python
encodings = tokenizer(
    texts,
    truncation=True,
    padding="max_length",
    max_length=512,
    return_attention_mask=True,
    return_tensors="pt"
)
```

Each encoded resume contains:

- **Input IDs:** Integer vocabulary indices representing the WordPiece tokens.
- **Attention mask:** Marks real tokens (1) and padding (0), preventing padding positions from being treated as valid context.
- **Special tokens:** `[CLS]` at the beginning, `[SEP]` at the end and `[PAD]` for shorter sequences.

The 512-token limit includes the special tokens, leaving up to 510 content tokens for a single resume. Fixed padding produces consistent tensor shapes and simplifies batching; the training input IDs and attention masks each have shape `[174, 512]`.

The limitation is that truncation can remove important information from long resumes. Dynamic padding, chunking with document-level aggregation or a long-context encoder are possible alternatives, but were not implemented in this experiment.

### 6.4 Batch preparation

The encoded tensors and integer targets are combined with PyTorch `TensorDataset` and loaded using a batch size of 8. Training uses `RandomSampler` to vary example order, while validation uses `SequentialSampler` for deterministic ordering. The small batch size is compatible with the memory demands of full-length BERT inputs; alternative batch sizes were not benchmarked.

## 7. Model Architecture and Fine-Tuning

### 7.1 Transfer learning

The model is initialized using `BertForSequenceClassification.from_pretrained("bert-base-uncased", num_labels=25)`.

```mermaid
flowchart LR
    A[Input IDs and attention mask] --> B[Token and positional embeddings]
    B --> C[12 BERT encoder layers]
    C --> D[Pooled CLS representation]
    D --> E[Dropout]
    E --> F[Linear classifier]
    F --> G[25 class logits]
```

| Component | Configuration |
| --- | --- |
| Pretrained checkpoint | bert-base-uncased |
| Transformer encoder layers | 12 |
| Hidden representation size | 768 |
| Maximum positions | 512 |
| Classification head | Linear projection from 768 to 25 |
| Training objective | Multi-class cross-entropy |
| Optimizer | AdamW |
| Batch size | 8 |

The encoder starts from pretrained weights, while the task-specific classification head is newly initialized. All model parameters are supplied to the optimizer, so the encoder and classification head are fine-tuned jointly rather than training only a frozen feature extractor. This allows the representation to adapt to resume-specific classification patterns, with a risk of overfitting on the small dataset.

### 7.2 Custom training loop

Instead of relying on Hugging Face's high-level Trainer API, the notebooks implement the optimization loop directly in PyTorch:

1. Set the model to training mode and transfer each batch to the selected CPU or CUDA device.
2. Clear gradients with `optimizer.zero_grad()`.
3. Run a forward pass with input IDs, attention masks and labels to obtain logits and cross-entropy loss.
4. Backpropagate using `loss.backward()` and update parameters with `optimizer.step()`.
5. Obtain predicted classes through `argmax` over logits and track average batch loss and sample-level accuracy.
6. Switch to evaluation mode and run validation inside `torch.no_grad()` without updating parameters.

Evaluation mode disables training-time dropout, and disabling gradients reduces validation computation and memory. Tracking both training and validation loss and accuracy provides evidence for diagnosing convergence and possible overfitting rather than relying on accuracy alone.

### 7.3 Optimizer and regularization

AdamW uses adaptive parameter updates and decouples weight decay from the gradient-based update. The initial learning rate is `5e-5`, followed by experiments using `2e-5` to make smaller changes to pretrained parameters.

The later experiments use explicit parameter groups to apply weight decay to most model parameters while excluding biases and LayerNorm weights. The intent is to regularize the model without unnecessarily penalizing these parameters.

## 8. Experimental Strategy and Optimization

**Notebook:** [03_bert_training.ipynb](notebooks/03_bert_training.ipynb)

Rather than select a single configuration without a reference point, the project establishes a BERT baseline and progressively explores alternative training settings. Each experiment initializes a new model from the same pretrained checkpoint and uses the same training-validation partition.

### Experiment 1 — Establishing the baseline

- **Configuration:** 7 epochs, learning rate `5e-5`, AdamW default weight decay.
- **Observation:** Training accuracy reached 43.10% and validation accuracy reached 50.00%; both losses were still decreasing.
- **Interpretation:** The learning curves suggested incomplete convergence. Increasing the training budget was a reasonable next step rather than immediately adding stronger regularization.

### Experiment 2 — Increasing training duration

- **Change:** Increase the budget from 7 to 10 epochs while retaining the baseline learning rate.
- **Rationale:** Allow additional optimization steps to adapt the pretrained model to the classification task.
- **Outcome:** Validation accuracy peaked at 88.64% and ended at 86.36%. Training accuracy ended at 98.28%.
- **Interpretation:** Longer training improved validation performance substantially, but the emerging gap between training and validation accuracy motivated further tuning.

### Experiment 3 — Reducing the learning rate

- **Change:** Learning rate `5e-5 → 2e-5`; training budget increased to 30 epochs.
- **Rationale:** Smaller updates can help retain useful pretrained representations and support more gradual task adaptation.
- **Outcome:** Peak validation accuracy reached 93.18%; last-epoch accuracy was 90.91%, while training accuracy reached 100%.
- **Interpretation:** This configuration performed better on the validation set, but the perfect training accuracy warrants caution about memorization. Both learning rate and training duration changed, so their individual effects cannot be isolated.

### Experiment 4 — Selective weight decay

- **Change:** Apply weight decay of 0.03 to selected parameters, use `2e-5` learning rate and train for 40 epochs.
- **Rationale:** Regularize parameter updates to address the risk of overfitting observed in earlier runs.
- **Outcome:** Validation accuracy peaked at 97.73% and ended at 95.45%.
- **Interpretation:** The configuration achieved the highest observed accuracy, although training accuracy remained at 100%. The experiment also changes the training duration and parameter grouping, so improvement cannot be attributed to weight decay alone.

### Experiment 5 — Validation-loss-based early stopping

- **Configuration:** Learning rate `2e-5`, selective weight decay of 0.02, maximum 60 epochs, patience of 3 and minimum validation-loss improvement of 0.001.
- **Rationale:** Validation loss reflects confidence in predictions, including changes that may not affect discrete accuracy. Monitoring it helps stop training when additional epochs no longer improve the objective used for model selection.
- **Outcome:** Peak validation accuracy reached 97.73% at epoch 30; training stopped at epoch 39 after three epochs without sufficient validation-loss improvement. Last-epoch validation accuracy was 93.18%.

The early-stopping function demonstrates stopping logic, but does not persist a checkpoint or restore the best weights. Its reported peak accuracy is a recorded observation, not a claim about an exported model.

## 9. Results and Evaluation

| Experiment | Epochs run | Learning rate | Weight decay | Peak val. accuracy | Last-epoch val. accuracy |
| --- | ---: | ---: | --- | ---: | ---: |
| Baseline | 7 | 5e-5 | AdamW default | 50.00% | 50.00% |
| Increased epochs | 10 | 5e-5 | AdamW default | 88.64% | 86.36% |
| Lower learning rate | 30 | 2e-5 | AdamW default | 93.18% | 90.91% |
| Selective weight decay | 40 | 2e-5 | 0.03 | 97.73% | 95.45% |
| Early stopping | 39 | 2e-5 | 0.02 | 97.73% | 93.18% |

The highest recorded accuracy corresponds to 43 correct predictions out of 44 validation resumes, an absolute improvement of **47.73 percentage points** over the baseline.

The earlier [tokenization and initial training notebook](notebooks/03_bert_tokenizer.ipynb) includes a separate 8-epoch run at learning rate `2e-5` with the following classification report summary:

| Metric | Validation result |
| --- | ---: |
| Accuracy | 86.36% |
| Macro F1 | 0.80 |
| Weighted F1 | 0.84 |

Macro F1 weights every category equally, while weighted F1 accounts for class support. The macro F1 result and class-level report reveal weaker categories that overall accuracy can conceal. Some categories have only one validation example, so per-class metrics are particularly unstable.

The optimized training notebook records loss and accuracy but does not provide a corresponding final classification report. The F1 values above should not be attributed to the 97.73% experiment.

### Interpreting the results

The experiments establish that BERT can learn useful category patterns on this dataset and that alternative training configurations achieved higher validation accuracy than the initial baseline. They do **not** constitute a controlled ablation study: several hyperparameters change together, training seeds are not fully controlled, and the same validation partition is reused for model selection. No independent test performance has been measured.

## 10. Repository Structure

```text
resume-bert-classification/
├── data/
│   ├── raw/
│   │   └── resume_dataset.csv
│   └── preprocessed/
│       └── resume_dataset_preprocessed.csv
├── notebooks/
│   ├── 01_text_quality_analysis.ipynb
│   ├── 02_text_preprocessing.ipynb
│   ├── 03_bert_tokenizer.ipynb
│   └── 03_bert_training.ipynb
└── README.md
```

| Notebook | Purpose |
| --- | --- |
| [01 — Data Quality Analysis](notebooks/01_text_quality_analysis.ipynb) | Profile the raw dataset and identify data quality risks. |
| [02 — Text Preprocessing](notebooks/02_text_preprocessing.ipynb) | Implement targeted cleaning and export processed data. |
| [03 — BERT Tokenization](notebooks/03_bert_tokenizer.ipynb) | Analyze token lengths, encode inputs and evaluate an initial model. |
| [03 — BERT Training](notebooks/03_bert_training.ipynb) | Fine-tune baseline and optimized configurations and compare learning curves. |

## 11. Running the Project

Clone the repository and open the notebooks in Google Colab in the order above. A GPU runtime is recommended.

```bash
git clone https://github.com/chanmyae99/resume-bert-classification.git
cd resume-bert-classification/notebooks
```

The notebooks use paths relative to the `notebooks/` directory and include Colab-specific setup and export cells. If using those cells, avoid cloning an existing copy twice. When regenerating the processed CSV, place the exported file in `data/preprocessed/` before running the tokenization or training notebooks. A processed dataset is already included.

[Open the training notebook in Google Colab](https://colab.research.google.com/github/chanmyae99/resume-bert-classification/blob/main/notebooks/03_bert_training.ipynb)

## 12. Limitations and Engineering Roadmap

The project is a notebook-based model development experiment. The following work would improve its reliability and readiness for further use:

- **Dataset integrity:** Audit conflicting labels, near-duplicates and duplicates after normalization. Verify dataset provenance, licensing and privacy before wider use.
- **Generalization:** Obtain more unique documents and evaluate on an untouched test set; use group-aware splits where related resume variants exist.
- **Controlled experiments:** Fix initialization and sampling seeds, repeat runs and vary one hyperparameter at a time. Compare against a TF-IDF plus linear classifier baseline.
- **Long-document handling:** Benchmark dynamic padding and chunk-based aggregation; preserve domain-specific punctuation and measure the effect of preprocessing.
- **Model selection:** Deep-copy or persist the best checkpoint, restore it before evaluation, and save the tokenizer and label mapping together with model weights.
- **Evaluation:** Report macro F1, per-class precision and recall, confusion matrices and uncertainty for the optimized model. Evaluate fairness and privacy risks before applying the model to real recruitment workflows.

## References

- Devlin, J., Chang, M.-W., Lee, K., and Toutanova, K. (2019). [BERT: Pre-training of Deep Bidirectional Transformers for Language Understanding](https://aclanthology.org/N19-1423/).
- [Hugging Face BERT model documentation](https://huggingface.co/docs/transformers/model_doc/bert).
- [PyTorch AdamW documentation](https://pytorch.org/docs/stable/generated/torch.optim.AdamW.html).
