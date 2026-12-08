# Resolve AI | Intelligent Banking Complaint Management

**Smart AI-Based Customer Complaint Classification and Department Routing System**

An end-to-end NLP application that turns unstructured English banking complaints into structured, categorized and routed cases. Resolve AI combines supervised deep learning, transformer-based classification, semantic retrieval, extractive question answering, an instruction-tuned LLM and OCR in a unified dark-mode Streamlit interface.

> Academic prototype: routing is simulated, bank policies are fictional, and no real banking systems are connected. Use synthetic complaints only.

## Features

- AI assistant for banking FAQs and complaint intake.
- Image-to-text complaint submission with OCR and user review.
- Structured complaint summaries, product classification and department assignment.
- Confidence-based manual review for uncertain classifications.
- Explicit submission confirmation, unique complaint IDs and CSV-based tracking.
- Password-gated admin dashboard with category and department statistics and status updates.
- Comparison of SimpleRNN, BiLSTM and fine-tuned DistilBERT classifiers.

## System architecture

```mermaid
flowchart TD
    A[Text input] --> C[Intent detection: MiniLM]
    B[Image upload] --> O[OpenCV + Tesseract OCR]
    O --> R[User reviews extracted text]
    R --> C
    C -->|FAQ| K[Semantic knowledge-base retrieval]
    K --> Q[DistilBERT extractive QA]
    Q --> U[Assistant response]
    C -->|Greeting or out of scope| U
    C -->|Complaint| L[Qwen 2.5 3B Instruct]
    L --> J[JSON validation]
    J -->|Need more information| U
    J -->|Complaint ready| D[Fine-tuned DistilBERT classifier]
    D --> T{Confidence at least 60%?}
    T -->|Yes| P[Proposed department]
    T -->|No| M[Manual review]
    P --> S[User confirmation]
    M --> S
    S --> F[CSV complaint storage]
    F --> G[Tracking and admin dashboard]
```

## Dataset and preprocessing

**Source:** [CFPB Consumer Complaints dataset on Hugging Face](https://huggingface.co/datasets/vivekkopthsd/cfpb-consumer-complaints).

A random sample of 50,000 records with non-empty narratives was extracted from the Parquet dataset using DuckDB. Selected fields: `date_received`, `narrative`, `product`, `issue`, `company`, `timely_response`. The product field provides the classification target; department names are a project-defined mapping, not ground-truth bank departments.

| Stage | Approach |
|---|---|
| Cleaning | Remove exact duplicates and duplicate narratives; exclude conflicting labels |
| Label consolidation | Merge 20 original product labels into 11 broader categories; exclude two very rare categories |
| Traditional NLP | Lowercase, remove URLs/HTML/mentions and anonymization markers, expand contractions, normalize whitespace, tokenize, remove stopwords while preserving negations, lemmatize |
| Final dataset | 38,832 unique, non-empty processed samples after filtering |
| Split | Stratified 70/15/15: 27,182 train, 5,825 validation, 5,825 test |
| Leakage control | Exact processed-text overlap checked across splits; Keras tokenizer fitted on training data only |
| Imbalance | Balanced class weights for RNN/BiLSTM; standard Trainer for DistilBERT |
| Transformer input | Original narratives with the pretrained tokenizer, rather than stopword removal or TF-IDF |

The sample is not a representative chronological stream; dashboard counts describe stored cases, not real-world complaint volumes or forecasts.

## Model configurations and rationale

### 1. SimpleRNN — recurrent baseline

```text
Input (100 tokens)
  → Embedding (20,000 vocabulary, 128 dimensions, mask_zero=True)
  → SimpleRNN (128 units)
  → Dropout (0.4)
  → Dense (64, ReLU)
  → Dropout (0.3)
  → Dense (9, Softmax)
```

Used to establish a sequential deep-learning baseline and measure the limitations of a basic recurrent architecture on long complaint narratives.

### 2. Bidirectional LSTM — contextual recurrent classifier

```text
Input (100 tokens)
  → Embedding (20,000 vocabulary, 128 dimensions, mask_zero=True)
  → Bidirectional LSTM (128 units per direction)
  → Dropout (0.4)
  → Dense (64, ReLU)
  → Dropout (0.3)
  → Dense (9, Softmax)
```

LSTM gates help retain longer-range information, while bidirectional processing captures context from both directions. This improved performance substantially over the SimpleRNN baseline.

| Training setting | Both recurrent models |
|---|---|
| Framework | TensorFlow / Keras |
| Tokenization | Keras Tokenizer, `<OOV>` token |
| Padding / truncation | Post / post, length 100 |
| Optimizer | Adam |
| Loss | Sparse categorical cross-entropy |
| Batch size | 128 |
| Maximum epochs | 10 |
| Early stopping | Validation loss, patience 3, restore best weights |
| Imbalance handling | Balanced class weights |

### 3. DistilBERT — production-path complaint classifier

Base checkpoint: `distilbert-base-uncased`.

```text
Original narrative → AutoTokenizer (128 tokens)
  → DistilBERT encoder → 9-class classification head → Softmax
  → Predicted category + confidence → Department mapping
```

Chosen for contextual language representations and the best observed held-out test accuracy among the three classifiers. Only this classifier is required by the final chatbot; RNN and BiLSTM remain experimental baselines.

| Fine-tuning setting | Value |
|---|---|
| Framework | PyTorch / Hugging Face Trainer |
| Maximum sequence length | 128 |
| Learning rate | 2e-5 |
| Train / evaluation batch size | 16 / 16 |
| Epochs | 3 |
| Weight decay | 0.01 |
| Evaluation / checkpoint frequency | Each epoch |
| Best checkpoint metric | Macro F1 |
| Output | 9 product categories |

### 4. MiniLM — intent detection and semantic retrieval

Checkpoint: `all-MiniLM-L6-v2` (Sentence Transformers).

| Configuration | Value |
|---|---|
| Embedding dimension | 384 |
| Pooling | Mean pooling, normalized embeddings |
| Intent classes | FAQ, COMPLAINT, GREETING, OUT_OF_SCOPE |
| Reference examples | 10 FAQ, 12 complaint, 8 greeting, 10 out-of-scope |
| Matching | Maximum cosine similarity to reference examples |
| Intent rejection threshold | 40 on a 0–100 similarity scale |
| Knowledge base | 13 fictional banking topics |
| Retrieval threshold | 40 on a 0–100 similarity scale |

Semantic matching recognizes paraphrases without requiring a separate intent-classifier training dataset. The same embedding model retrieves the most relevant knowledge-base passage. Similarity scores are not calibrated probabilities.

### 5. DistilBERT QA — grounded FAQ responses

Checkpoint: `distilbert/distilbert-base-cased-distilled-squad`.

```text
Question + retrieved policy passage → Extractive QA → Answer span + score
```

The pretrained extractive QA model answers from the selected passage instead of generating unrestricted banking policy claims. Retrieval below 40 or QA score below 15 triggers a fallback. These thresholds are heuristic, not validated safety guarantees. No additional QA fine-tuning was performed.

### 6. Qwen 2.5 3B Instruct — complaint understanding

Checkpoint: `Qwen/Qwen2.5-3B-Instruct`.

| Inference configuration | Value |
|---|---|
| Pipeline | Text generation |
| Precision | bfloat16 in the tested environment |
| Temperature | 0.3 |
| Sampling | Enabled |
| Maximum new tokens | 256 |
| Maximum generation attempts | 2 |
| Memory-efficient loading | `low_cpu_mem_usage=True` |
| Device | CUDA when available, otherwise CPU |
| Conversation memory | Not implemented in the model |

Qwen is used through prompting, not fine-tuning, to interpret complaints, request missing details and produce a concise summary for classification. A strict JSON validator checks required keys, types, allowed statuses and summary presence; invalid output is retried before returning a fallback.

```json
{
  "response": "I understand that your card was charged twice.",
  "status": "COMPLAINT_READY",
  "complaint_summary": "The customer reported a duplicate card charge."
}
```

Allowed statuses: `NEED_MORE_INFO`, `COMPLAINT_READY`, `OUT_OF_SCOPE`. Chat history in the UI does not imply multi-turn reasoning by the model; users may need to restate a complete complaint.

### 7. OCR — image-based intake

Tesseract 5.4.0, English language, page segmentation mode 6. OpenCV converts images to grayscale, upscales by 2× with cubic interpolation, applies a 5×5 Gaussian blur and Otsu thresholding. Text cleanup includes basic redaction patterns. The user reviews extracted text before sending it to the assistant. Redaction is best-effort, not a privacy guarantee.

## Evaluation

Reported results from the held-out 5,825-sample test split:

| Classifier | Test accuracy |
|---|---:|
| SimpleRNN | 57.24% |
| BiLSTM | 78.20% |
| **DistilBERT** | **84.74%** |

DistilBERT achieved approximately 0.74 macro F1 and 0.85 weighted F1 on the test set. Best validation accuracy was 85.24%, with macro F1 of 0.7480. Accuracy alone is insufficient because Credit Reporting dominates the dataset.

| Category | Precision | Recall | F1 | Test support |
|---|---:|---:|---:|---:|
| Banking | .77 | .80 | .78 | 379 |
| Cards | .75 | .74 | .74 | 463 |
| Credit Reporting | .91 | .93 | .92 | 3386 |
| Debt Collection | .76 | .69 | .72 | 793 |
| Money Transfer | .75 | .67 | .71 | 187 |
| Mortgage | .88 | .90 | .89 | 289 |
| Personal Loans | .58 | .45 | .51 | 95 |
| Student Loans | .80 | .79 | .80 | 130 |
| Vehicle Loans | .55 | .54 | .55 | 103 |

These are classifier metrics, not end-to-end routing accuracy. Qwen summaries differ from original narratives used for training; broader integrated evaluation remains future work.

## Department routing

| Predicted category | Proposed department |
|---|---|
| Banking | Banking Operations |
| Cards | Card Services |
| Credit Reporting | Credit Reporting Department |
| Debt Collection | Collections Department |
| Money Transfer | Payment Services |
| Mortgage | Mortgage Department |
| Personal Loans | Personal Loan Services |
| Student Loans | Education Loan Services |
| Vehicle Loans | Auto Loan Services |

Confidence below 60% routes to Manual Review. This is a simulated decision rule; confidence is not calibrated and does not reliably detect every out-of-domain input.

## Engineering challenges and solutions

| Challenge | Implemented response / remaining limitation |
|---|---|
| Duplicate narratives and inconsistent labels | Removed duplicates and conflicting labels before splitting to reduce leakage |
| Severe class imbalance | Tested full oversampling, which caused recurrent-model overfitting; switched to class weights for RNN/BiLSTM. Minority-class recall remains limited |
| RNN overfitting and weak context retention | Applied dropout and early stopping; compared BiLSTM and DistilBERT, selecting the strongest test classifier |
| Transformer tokenizer mismatch | Disabled token type IDs for DistilBERT inference |
| Dependency incompatibilities | Pinned Transformers 4.56.2, Sentence Transformers 5.1.0, Tokenizers 0.22.0, Hub 0.34.4 and Datasets 3.6.0 |
| Saved MiniLM configuration incompatible with older runtime | Backed up and adapted module and pooling configuration files to the compatible runtime; retained model weights |
| Invalid LLM JSON | Added schema validation, retry and fallback |
| Unrelated requests | Added intent rejection and an out-of-scope branch; not a complete OOD detector |
| OCR noise | Grayscale, upscaling, blur, thresholding and user review |
| CPU inference latency | Cached model loading in Streamlit; one local Qwen generation took 381.91 seconds. Generation itself has not been optimized |
| Large model artifacts | Separate runtime weights from GitHub source; runtime model artifacts stored separately on Hugging Face; no live app deployed |
| Complaint persistence | Lightweight CSV with unique IDs and explicit confirmation; concurrent writes and durable cloud storage remain limitations |

## End-to-end example

An ATM screenshot stated that the transaction was complete but cash could not be dispensed. After OCR and user review, the integrated system produced:

| Output | Observed result |
|---|---|
| Intent | COMPLAINT (66.05 similarity) |
| Summary | The customer reported an ATM transaction showing completion but no cash dispensed. |
| Category | Banking |
| Classification confidence | 92.71% |
| Department | Banking Operations |
| Routing status | Automatically Routed |

The summary did not assume that money had been deducted. This is one successful integration example, not a comprehensive benchmark.

## Streamlit interface

Dark-mode Resolve AI includes an AI Assistant, OCR intake, complaint tracking, admin dashboard and system information.

<!-- Add your screenshots to assets/ and uncomment these lines when ready.
![AI Assistant](assets/ai-assistant.png)
![OCR Intake](assets/ocr-intake.png)
![Complaint Tracking](assets/complaint-tracking.png)
![Admin Dashboard](assets/admin-dashboard.png)
-->

## Project structure

```text
Resolve-AI/
├── app.py
├── system_integration.py
├── system_integration.ipynb
├── requirements.txt
├── README.md
├── .streamlit/config.toml
├── assets/                       # UI screenshots (to be added)
├── data/complaints.csv            # Generated locally; do not commit records
└── saved_models/                 # Required local runtime artifacts
    ├── bert_complaint_model/
    ├── intent_model/
    ├── qa_model/
    ├── qwen_model/
    ├── bert_label_config.json
    ├── routing_config.json
    ├── knowledge_base.json
    ├── intent_examples.json
    ├── llm_config.json
    ├── qwen_system_prompt.txt
    ├── ocr_config.json
    └── ocr_functions.py
```

Training notebooks and recurrent model artifacts can be kept separately for reproducibility; they are not required for Streamlit inference.

## Model availability and repository contents

The GitHub repository contains the source code, documentation, and configuration files rather than all trained model weights. The full runtime model bundle is approximately 6.8 GB and is stored separately in the [Resolve AI model repository on Hugging Face](https://huggingface.co/youssefeldawey/resolve-ai-models). Access may require permission from the repository owner if it is private. The RNN and BiLSTM weights are not needed for the running application and are not included in that runtime bundle.

Training notebooks may be included for reproducibility. Raw complaint datasets, generated complaint records, credentials, virtual environments, caches and training checkpoints should not be committed. The dataset source is linked above.

## Local setup (Windows / PowerShell)

Clone or download this GitHub repository and open a terminal in its root directory. Python 3.12 is recommended. Use a fresh virtual environment so existing Python projects are not affected:

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

Install Tesseract OCR separately with English language data. Ensure the executable path in `saved_models/ocr_config.json` matches your installation (or that Tesseract is on PATH).

Download the runtime model bundle into `saved_models/` using the Hugging Face CLI installed with the dependencies:

```powershell
.\.venv\Scripts\hf.exe download youssefeldawey/resolve-ai-models --local-dir saved_models
```

If the model repository is private, request access from its owner and authenticate first using `.\.venv\Scripts\hf.exe auth login`. Use your own authorized token; never commit it. Alternatively, obtain the complete saved model bundle from the project authors and extract it into `saved_models/`. Preserve the folder structure shown above, including the compatible MiniLM configuration files. The original integration module loads models locally and does not automatically download missing weights.

Start the application:

```powershell
.\.venv\Scripts\python.exe -m streamlit run app.py
```

Open `http://localhost:8501` in your browser. To enable the admin dashboard, set a private password before launching the app:

```powershell
$env:RESOLVE_ADMIN_PASSWORD = "<your-private-demo-password>"
.\.venv\Scripts\python.exe -m streamlit run app.py
```

Allow sufficient disk space and RAM for the model bundle and runtime. CPU inference, especially Qwen generation, can take several minutes. A compatible GPU may improve performance. The requirements manifest is not a fully tested clean-environment lockfile. Training notebooks require additional libraries such as TensorFlow/Keras, NLTK, emoji, contractions, imbalanced-learn, DuckDB and scikit-learn.

## Deployment status

The complete application runs locally using Streamlit. No public live demo is currently available. GitHub hosts the source code and Hugging Face hosts the separate runtime model bundle; neither is a running application endpoint.

## Limitations and future work

- Improve minority-class recall and evaluate confidence thresholds on separate validation data.
- Evaluate routing accuracy on generated summaries and broader OCR inputs.
- Reduce Qwen latency with compatible GPU hosting or carefully evaluated optimization.
- Add genuine multi-turn complaint context if required.
- Replace CSV with durable, concurrency-safe storage for a multi-user deployment.
- Strengthen privacy controls, authorization and input/output validation before any real-world use.

Do not enter actual account numbers, card details, passwords, PINs, OTPs or personal financial information. The fictional knowledge base is not financial advice or official bank policy.

## Technology stack

Python · PyTorch · TensorFlow/Keras · Hugging Face Transformers · Sentence Transformers · scikit-learn · Pandas · NumPy · DuckDB · NLTK · OpenCV · Tesseract · Streamlit
