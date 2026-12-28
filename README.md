# Resolve AI | Intelligent Banking Complaint Management

**Smart AI-Based Customer Complaint Classification and Department Routing System**

Resolve AI is an academic project for **AIE241 – Natural Language Processing**. The application turns unstructured English banking complaints into structured, categorized and routed cases. Resolve AI combines supervised deep learning, transformer-based classification, semantic retrieval, extractive question answering, an instruction-tuned LLM and OCR in a unified dark-mode Streamlit interface. Two local entry points are provided: a Qwen-based application and a modular Groq API-based application.

> Academic prototype: routing is simulated, bank policies are fictional, and no real banking systems are connected. Use synthetic complaints only.

## Quick navigation

- [Run locally](#local-setup-windows--powershell), [API-based application](#api-based-application-local-streamlit) and [try an example](#try-one-example).
- [Dataset and preprocessing](#dataset-and-preprocessing)
- [Model configurations](#model-configurations-and-rationale)
- [Experimental evaluation](#evaluation)
- [Project files and reproducibility](#project-structure)
- [Limitations and references](#limitations-and-future-work)

The intended users are customers submitting English-language complaints and support staff reviewing and routing simulated cases. The task is **multiclass text classification**, followed by a rule-based department mapping, with an optional FAQ and complaint-intake assistant.

## Application versions

| Component | Local Qwen version | Modular API version |
|---|---|---|
| Streamlit entry point | `app.py` | `app_api_modular.py` |
| Integration | `system_integration.py` | Integrated backend in the app, with API calls delegated to `groq_api.py` |
| Complaint understanding | Qwen2.5-3B-Instruct, local inference | GPT-OSS-120B via Groq (default model) |
| Intent, FAQ and complaint classifier | Local MiniLM and DistilBERT models | Same local MiniLM and DistilBERT models |
| Classifier input | Generated complaint summary | Original user message |
| Complaint storage | `data/complaints.csv` | `data/complaints_api.csv` |
| Local Qwen weights | Required | Not required |
| External generation API | Not required | Required for the complaint-understanding branch |

Both versions are intended for local Streamlit execution. No public live demo is claimed.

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
    C -->|Complaint| V{Application version}
    V -->|Local| L[Qwen 2.5 3B Instruct]
    V -->|API| A1[Groq API: GPT-OSS-120B]
    L --> J[JSON validation]
    A1 --> J
    J -->|Need more information or out of scope| U
    J -->|Complaint ready| I[Classifier input: summary or original message]
    I --> D[Fine-tuned DistilBERT classifier]
    D --> T{Confidence at least 60%?}
    T -->|Yes| P[Proposed department]
    T -->|No| M[Manual review]
    P --> S[User confirmation]
    M --> S
    S --> F[CSV complaint storage]
    F --> G[Tracking and admin dashboard]
```

The diagram covers both integrations. The local Qwen version classifies the generated summary. The modular API version uses `groq_api.py` for complaint understanding and classifies the original user message once the LLM returns `COMPLAINT_READY`. FAQ handling, intent detection, OCR, classification and department routing remain local in both versions.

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

### Data preparation and leakage checks

| Stage | Records |
|---|---:|
| Initial sample | 50,000 |
| After removing full duplicates / missing records | 49,364 |
| Unique narratives after excluding conflicting narrative labels | 41,556 |
| After excluding Debt Management (65) and Other (4) | 41,487 |
| After removing 16 empty processed texts | 41,471 |
| After excluding conflicting processed texts and duplicate processed texts | 38,832 |

The notebook identified 57 conflicting narratives and 20 conflicting processed texts. Exact processed-text overlaps between train/validation, train/test and validation/test were all **0**. This check does not rule out near-duplicate complaints or related cases.

### Final class distribution

| Category | Count | Encoded ID |
|---|---:|---:|
| Banking | 2,526 | 0 |
| Cards | 3,088 | 1 |
| Credit Reporting | 22,568 | 2 |
| Debt Collection | 5,289 | 3 |
| Money Transfer | 1,245 | 4 |
| Mortgage | 1,927 | 5 |
| Personal Loans | 635 | 6 |
| Student Loans | 866 | 7 |
| Vehicle Loans | 688 | 8 |
| **Total** | **38,832** | |

Credit Reporting accounts for about 58% of the final dataset, whereas Personal Loans represents only about 1.64%. Rare labels are harder to learn reliably. Class weights adjust the loss contribution of each class during recurrent model training without inflating the number of samples. The test and validation sets keep the original class distribution.

### Text representation

For the recurrent classifiers, processing removes URLs, HTML, mentions, masked personal information, punctuation and numbers; expands contractions and converts emoji to words; then tokenizes, removes stop words while preserving `not`, `no`, `nor` and `never`, and lemmatizes the tokens. The Keras tokenizer represents words as integer IDs and padding makes each sequence 100 tokens long. This can lose numeric details and text beyond the cutoff. DistilBERT instead uses original narratives and pretrained subword tokenization to preserve more linguistic context, with a 128-token maximum. MiniLM represents a text as a normalized vector of 384 values.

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

### 3. DistilBERT — final complaint classifier

Base checkpoint: `distilbert-base-uncased`.

```text
Original narrative → AutoTokenizer (128 tokens)
  → DistilBERT encoder → 9-class classification head → Softmax
  → Predicted category + confidence → Department mapping
```

Chosen for contextual language representations and the best observed held-out test accuracy among the three classifiers. Only this supervised classifier is required by the final chatbot; RNN and BiLSTM remain experimental baselines.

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

### 6. Qwen 2.5 3B Instruct — local complaint understanding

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
| Conversation memory | Disabled in the integrated controller |

Qwen is used through prompting, not fine-tuning, to interpret complaints, request missing details and produce a concise summary for classification. A strict JSON validator checks required keys, types, allowed statuses and summary presence; invalid output is retried before returning a fallback.

```json
{
  "response": "I understand that your card was charged twice.",
  "status": "COMPLAINT_READY",
  "complaint_summary": "The customer reported a duplicate card charge."
}
```

Allowed statuses: `NEED_MORE_INFO`, `COMPLAINT_READY`, `OUT_OF_SCOPE`. Chat history in the UI does not imply multi-turn reasoning by the model; users may need to restate a complete complaint.

### 7. GPT-OSS-120B via Groq — API-based complaint understanding

Default hosted model: `openai/gpt-oss-120b`. This model replaces **only** the local Qwen generation stage when running `app_api_modular.py`; the trained complaint classifier, intent encoder, and FAQ model are unchanged.

| Inference configuration | Value |
|---|---|
| Provider | Groq |
| API client | LangChain `ChatGroq` |
| Default model | `openai/gpt-oss-120b` (configurable using `GROQ_MODEL`) |
| Temperature | 0.3 |
| Completion token limit | 1,024 with the saved configuration; computed as `max(1024, max_new_tokens)` |
| Request timeout | 60 seconds |
| Client retries | Up to 2 |
| JSON-validation attempts | 2, from `llm_config.json` |
| Response format | JSON object |
| Prompt | `saved_models/qwen_system_prompt.txt` (reused from the local Qwen version) |
| Conversation memory | Disabled |

The API code lives in a standalone module, `groq_api.py`. It creates the system/human prompt using `ChatPromptTemplate`, connects to the model using `ChatGroq`, and parses the response using `StrOutputParser`.

```text
app_api_modular.py
  → generate_groq_response(user_message, temperature)
  → create_chain() in groq_api.py
  → Prompt | ChatGroq | StrOutputParser
  → validate_groq_output()
  → response + status + complaint_summary
  → if COMPLAINT_READY: classify original message using fine-tuned DistilBERT
  → route by category and confidence
```

The validator enforces the same three JSON fields and allowed statuses described for Qwen. It retries invalid output and returns a clarification fallback when validation fails. API connection or HTTP failures are reported separately. GPT-OSS is used through prompting, not fine-tuning. Although the shared prompt filename contains “qwen”, the modular API version does not load or call Qwen. This separation simplifies maintenance without changing the classifier's training or recorded evaluation results.

### 8. OCR — image-based intake

Tesseract 5.4.0, English language, page segmentation mode 6. OpenCV converts images to grayscale, upscales by 2× with cubic interpolation, applies a 5×5 Gaussian blur and Otsu thresholding. Text cleanup includes basic redaction patterns. The user reviews extracted text before sending it to the assistant. Redaction is best-effort, not a privacy guarantee.

## Evaluation

### Held-out test results

The three trained classifiers were evaluated on the same held-out test split (5,825 complaints). Validation data guided checkpoint selection; the test set was not used to fit the Keras tokenizer or train the classifiers. Accuracy is correct predictions divided by test examples. Macro F1 averages precision-recall F1 across the nine classes equally, helping reveal weak minority-class performance.

A majority-class baseline predicts Credit Reporting for every test complaint. Its accuracy is 3,386 / 5,825 = **58.13%**. With zero F1 for the eight other classes, its macro F1 is approximately **0.0817**. These baseline values are calculated directly from the notebook's test support, not a separate model training run.

| Classifier | Test accuracy | Test macro F1 |
|---|---:|---:|
| Majority-class baseline (calculated) | 58.13% | 0.082 |
| SimpleRNN | 57.24% | Not recorded |
| BiLSTM | 78.20% | 0.66 |
| **DistilBERT** | **84.74%** | **0.74** |

DistilBERT exceeds the majority-class baseline by 26.61 percentage points of test accuracy. SimpleRNN is slightly below the majority-class baseline on accuracy, showing why an accuracy-only evaluation is misleading.

### Validation results

| Model | Validation accuracy at selected checkpoint |
|---|---:|
| SimpleRNN | 57.84% |
| BiLSTM | 79.09% |
| DistilBERT | 85.24% |

The recurrent checkpoints were selected by minimum validation loss. DistilBERT was selected by validation macro F1 (0.7480). These validation values are distinct from the held-out test results.

### Architecture comparison

SimpleRNN and BiLSTM shared the same stratified partitions, processed inputs, vocabulary, sequence length, embedding dimensions, class weights, loss, optimizer, training batch size and early stopping criterion. Replacing the recurrent layer with a bidirectional LSTM increased test accuracy from 57.24% to 78.20% (+20.96 percentage points). The architecture also increases trainable parameters, so the result cannot isolate the effect of bidirectionality alone. DistilBERT additionally changes the representation and training procedure, making it a broader model comparison rather than a single-factor ablation.

### DistilBERT per-class results

DistilBERT achieved approximately 0.74 macro F1 and 0.85 weighted F1 on the test set. Selected-checkpoint validation accuracy was 85.24%, with macro F1 of 0.7480. Accuracy alone is insufficient because Credit Reporting dominates the dataset.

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

### Error analysis

| Observed input | Expected handling | Actual classifier result | Interpretation |
|---|---|---|---|
| Someone used my credit card without my permission. | Cards / Card Services | SimpleRNN: Credit Reporting (25.12%); BiLSTM: Cards (46.55%); DistilBERT: Cards (69.58%) | The models disagree on the same text. BiLSTM's correct label is still below the automatic-routing threshold. |
| My health insurance company refused to cover my hospital treatment even though my policy is still active. | Out of scope / manual review | DistilBERT: Debt Collection (42.52%), Manual Review | A closed-set classifier always returns a known category. The confidence rule prevents automatic routing for this example, but it is not a guaranteed out-of-scope detector. |

DistilBERT's lowest class F1 scores are Personal Loans (0.51) and Vehicle Loans (0.55). Overlap among loan-related categories and limited training support are plausible explanations, not proven causes. Inspect misclassified texts and the confusion matrix in the training notebook to investigate.

### Routing rule sensitivity (illustrative replay)

For the same recorded DistilBERT prediction of Cards at 69.58%, a 60% threshold yields Card Services, whereas an 80% threshold yields Manual Review. Only the decision threshold changes in this deterministic replay. This illustrates the routing confidence-versus-coverage trade-off, but does not establish which threshold is optimal. A full validation-set threshold sweep with routing coverage and accuracy among routed cases remains future work.

The results above measure classification, not end-to-end routing accuracy. The local Qwen route classifies summaries, while the modular API-based application passes the original input to the classifier. The team reports that the API application works locally; no separate quantitative end-to-end routing benchmark or controlled Groq-versus-Qwen latency comparison has been reported.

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
| CPU inference latency | Cached model loading in Streamlit; one local Qwen generation took 381.91 seconds. The API variant offloads generation to Groq instead of loading Qwen locally. No controlled latency comparison has been recorded |
| API integration and maintainability | Separated API settings, LangChain prompt chain, JSON validation and API error handling into `groq_api.py`; the Streamlit controller calls the module. API availability and credentials remain external dependencies |
| Large model artifacts | Store model weights separately on Hugging Face to keep the GitHub repository manageable. |
| Complaint persistence | Lightweight CSV with unique IDs and explicit confirmation; concurrent writes and durable cloud storage remain limitations |

## End-to-end example (recorded local run)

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

## Try one example

After completing the local setup and launching either application, open the **AI Assistant** page and enter this synthetic FAQ:

```text
How much does card replacement cost?
```

Recorded result: intent `FAQ`, retrieved topic `cards`, answer **100 EGP**, retrieval similarity 66.60 and extractive QA score 69.88 (fictional policy). It should answer from the knowledge base, not generate a new policy.

Next, try a complaint such as `My credit card was charged twice for the same purchase.` Expected category: Cards; expected department: Card Services if confidence is at least 60%. The standalone classifier previously returned Cards at 92.56%. The local chatbot classifies the generated summary so its precise score may differ. Click submit/confirm to save the case and receive a complaint ID, or discard it to continue without storing it.

For a challenging test, enter an unrelated request such as `My internet connection is not working.` Expected: OUT_OF_SCOPE. For missing information, try `There is something wrong with my loan.` Expected: a clarification request, with no case routed until enough information is supplied. Use new synthetic examples during the live discussion; these illustrations are not a separate quantitative test set.

## Streamlit interface

Dark-mode Resolve AI includes an AI Assistant, OCR intake, complaint tracking, admin dashboard and system information.

<!-- Add your screenshots to assets/ and uncomment these lines when ready.
![AI Assistant](assets/ai-assistant.png)
![OCR Intake](assets/ocr-intake.png)
![Complaint Tracking](assets/complaint-tracking.png)
![Admin Dashboard](assets/admin-dashboard.png)
-->

## Project structure

Expected local layout (not all model weights or data files are committed):

```text
Resolve-AI/
├── app.py                          # Original local Qwen Streamlit entry point
├── app_api_modular.py              # Modular API-based Streamlit entry point
├── groq_api.py                     # Groq/LangChain generation and JSON validation
├── system_integration.py           # Local inference and CSV workflow
├── complaint_classification.ipynb   # Training, evaluation, routing
├── customer_support_llm.ipynb       # Intent, QA, LLM experiments
├── system_integration.ipynb         # Integration tests
├── requirements.txt
├── README.md
├── .gitignore
├── .env.example                    # API/admin settings example, no real secrets
├── .streamlit/config.toml
├── assets/                         # Screenshots and demo media, if included
├── complaints_raw.csv              # Training input, obtain separately
├── data/
│   ├── complaints.csv              # Generated local Qwen complaint records
│   └── complaints_api.csv          # Generated API-version complaint records
│                                   # Do not commit either CSV
└── saved_models/
    ├── bert_complaint_model/        # Fine-tuned classifier and tokenizer
    ├── intent_model/                # MiniLM sentence encoder
    ├── qa_model/                    # Extractive QA model
    ├── qwen_model/                  # Local LLM weights and tokenizer
    ├── bert_label_config.json
    ├── routing_config.json
    ├── knowledge_base.json
    ├── intent_examples.json
    ├── llm_config.json
    ├── qwen_system_prompt.txt
    ├── ocr_config.json
    ├── ocr_functions.py
    ├── chatbot_functions.py
    ├── prediction_functions.py
    ├── rnn_model.keras              # Experimental, optional at inference
    ├── lstm_model.keras             # Experimental, optional at inference
    ├── keras_tokenizer.pkl
    ├── label_encoder.pkl
    └── sequence_config.json
```

The exact filenames may differ if notebooks are in a `notebooks/` folder; launch scripts and place dataset/model paths according to their working directory. For the original Qwen application, `app.py` imports `system_integration.py`. The modular API-based application contains its local NLP backend in `app_api_modular.py` and imports `generate_groq_response` from `groq_api.py`. Keep the classification, LLM and integration notebooks available to reproduce experiments and explain the implementation. RNN and BiLSTM are experimental classifiers, not required for the final chatbot.

## Model availability and repository contents

The GitHub repository contains the source code, documentation, and configuration files rather than all trained model weights. The full runtime model bundle is approximately 6.8 GB and is stored separately in the [Resolve AI model repository on Hugging Face](https://huggingface.co/youssefeldawey/resolve-ai-models). Access may require permission from the repository owner if it is private. The RNN and BiLSTM weights are not needed for the running application and are not included in that runtime bundle.

For `app_api_modular.py`, only three local model directories are needed: `bert_complaint_model/`, `intent_model/` and `qa_model/`, together with the label/routing configurations, knowledge base, intent examples, LLM configuration, shared system prompt, OCR configuration and OCR function. The larger `qwen_model/` directory is required only by `app.py`. Both entry points load their required saved models locally, so cloning the GitHub code alone is not sufficient to run the system.

Include the training and integration notebooks for reproducibility. Raw complaint datasets, generated complaint records, credentials, virtual environments, caches and training checkpoints should not be committed. The dataset source is linked above.

### Obtain the training dataset

The original dataset is available from the linked CFPB dataset source. To reproduce the reported split exactly, obtain the same permitted 50,000-row `complaints_raw.csv` sample from the project authors. A new random sample changes the data and therefore the metrics. If the original sample is unavailable, this extraction recreates the sampling procedure:

```python
import duckdb

url = (
    "https://huggingface.co/datasets/vivekkopthsd/"
    "cfpb-consumer-complaints/resolve/main/complaints.parquet"
)

df = duckdb.execute("""
    SELECT date_received, narrative, product, issue, company, timely_response
    FROM read_parquet(?)
    WHERE narrative IS NOT NULL
      AND length(trim(narrative)) > 30
      AND product IS NOT NULL
    ORDER BY random()
    LIMIT 50000
""", [url]).df()

df.to_csv("complaints_raw.csv", index=False, encoding="utf-8")
```

Install DuckDB and Pandas before running the extraction. If recreating the sample in UTF-8, use `encoding="utf-8"` in the training notebook's corresponding read cell. Follow the data source's terms and avoid committing raw personal narratives. The dataset is required for retraining, not for running the saved models.

### Reproduce the training evaluation

Open `complaint_classification.ipynb` in Jupyter or VS Code. Install the additional notebook dependencies (TensorFlow/Keras, scikit-learn, matplotlib, seaborn, NLTK, emoji, contractions, DuckDB, Hugging Face Datasets and Accelerate) into a separate training environment if necessary. Download the NLTK resources `punkt_tab`, `stopwords` and `wordnet` using `python -m nltk.downloader punkt_tab stopwords wordnet`.

Run data loading, cleaning, label encoding, stratified splitting (random state 42), class-weight calculation, recurrent training/evaluation, DistilBERT fine-tuning and test evaluation in that order. Fit the Keras tokenizer on the training split only. The saved notebook refers to `bert_train_df`, `bert_val_df` and `bert_test_df` before defining them in the visible cells. If running a fresh kernel, define these immediately before creating the three Hugging Face datasets:

```python
def to_bert_frame(frame):
    return frame[["narrative", "Label_encoded"]].rename(
        columns={"narrative": "text", "Label_encoded": "label"}
    )

bert_train_df = to_bert_frame(df_train)
bert_val_df = to_bert_frame(df_val)
bert_test_df = to_bert_frame(df_test)
```

When using Transformers 4.56.2, pass `return_token_type_ids=False` when tokenizing for DistilBERT if necessary, because the model does not accept token type IDs. Training and inference library versions need not be identical, so preserve the tested runtime pins for local inference. Exact model reproduction additionally depends on the original sample, checkpoints, software versions, hardware and training randomness.

## Local setup (Windows / PowerShell)

Clone this GitHub repository and open a terminal in its root directory:

```powershell
git clone https://github.com/youssefeldawey0/Resolve-AI.git
cd Resolve-AI
```

Python 3.12 is recommended. Use a fresh virtual environment so existing Python projects are not affected:

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

Install Tesseract OCR separately with English language data. Ensure the executable path in `saved_models/ocr_config.json` matches your installation (or that Tesseract is on PATH).

Download the runtime model bundle into `saved_models/` using the Hugging Face CLI installed with the dependencies:

```powershell
.\.venv\Scripts\hf.exe download youssefeldawey/resolve-ai-models --local-dir saved_models
```

If the model repository is private, request access from its owner and authenticate first using `.\.venv\Scripts\hf.exe auth login`. Use your own authorized token; never commit it. Alternatively, obtain the complete saved model bundle from the project authors and extract it into `saved_models/`. Preserve the folder structure shown above, including the compatible MiniLM configuration files. The original integration module and the modular API application load model files locally and do not automatically download missing weights. If using only the API variant, obtain the three required model directories and configuration files listed above instead of the full Qwen bundle.

Start the original Qwen-based application (the API-based application is described below):

```powershell
.\.venv\Scripts\python.exe -m streamlit run app.py
```

Open `http://localhost:8501` in your browser. To enable the admin dashboard, set a private password before launching the app:

```powershell
$env:RESOLVE_ADMIN_PASSWORD = "<your-private-demo-password>"
.\.venv\Scripts\python.exe -m streamlit run app.py
```

Allow sufficient disk space and RAM for the model bundle and runtime. CPU inference, especially Qwen generation, can take several minutes. A compatible GPU may improve performance. See [requirements.txt](requirements.txt) for runtime dependencies and compatibility pins. The requirements manifest is not a fully tested clean-environment lockfile. Training notebooks require additional libraries such as TensorFlow/Keras, NLTK, emoji, contractions, imbalanced-learn, DuckDB and scikit-learn.

## API-based application (local Streamlit)

`app_api_modular.py` delegates complaint understanding to `groq_api.py`, which uses LangChain and the Groq chat-completions API (default model: `openai/gpt-oss-120b`). It still loads the local fine-tuned DistilBERT classifier, MiniLM encoder and extractive QA model. It requires the JSON configuration files, prompt and OCR function, but does not need the local Qwen weights. It classifies the original complaint after generation returns `COMPLAINT_READY`, reducing dependence on summary wording. Records are stored separately in `data/complaints_api.csv`.

### API dependencies and configuration

Use the same compatible runtime environment described above, including the pinned Transformer packages. The modular API variant additionally imports:

- `langchain-groq` — the ChatGroq model client.
- `langchain-core` — prompt templates, chains and output parsing.
- `groq` — the underlying client and API error classes.
- `python-dotenv` — reading local API settings.

If these packages are missing from `requirements.txt`, install them in the fresh virtual environment after installing the runtime requirements:

```powershell
.\.venv\Scripts\python.exe -m pip freeze | Set-Content -Encoding ascii constraints.txt
.\.venv\Scripts\python.exe -m pip install -c constraints.txt langchain-groq langchain-core groq python-dotenv
```

The constraints file protects the versions already installed in that environment. If the resolver reports a conflict, stop and resolve it in the separate environment. Include these packages in the API runtime requirements if they are not already listed in `requirements.txt`. Retain the existing NLP compatibility pins; avoid upgrading the transformer packages simply to add the API dependencies. Set up and test dependency changes in a separate virtual environment rather than altering a working environment.

If authorized API credentials are already available, configure them privately via local `.env`, environment variables or Streamlit secrets. The modular API reads settings from `.env` first, then environment variables, then Streamlit secrets. The repository's `.env.example` should contain placeholders only:

```dotenv
GROQ_API_KEY=your_api_key_here
GROQ_MODEL=openai/gpt-oss-120b
RESOLVE_ADMIN_PASSWORD=your_private_demo_password
```

Do not publish the populated `.env`, credentials or actual financial information. Ensure `groq_api.py` is in the same directory as `app_api_modular.py`.

### Launch the modular application

```powershell
.\.venv\Scripts\python.exe -m streamlit run app_api_modular.py
```

The API-based application was developed to address the high CPU latency of local Qwen generation. It is intended for the faster local Streamlit demonstration, subject to API availability. The original Qwen-based application remains available as a local inference alternative.

## Live demonstration

Run the modular API-based Streamlit application locally using `app_api_modular.py`; the original Qwen-based version is also available through `app.py`. The two entry points are alternatives, not two applications that must run together. GitHub hosts the project source code and Hugging Face hosts separate model artifacts. For the course discussion, test the local application on new synthetic inputs and compare the results with the expected categories, answers and routing decisions.

## Limitations and future work

- Improve minority-class recall and evaluate confidence thresholds on separate validation data.
- Evaluate routing accuracy on generated summaries and broader OCR inputs.
- Reduce Qwen latency with compatible GPU hosting or carefully evaluated optimization.
- Evaluate the Groq-based variant's output quality, latency and availability using a controlled end-to-end test set; API generation requires network access and may be subject to provider limits.
- Add genuine multi-turn complaint context if required.
- Replace CSV with durable, concurrency-safe storage for a multi-user deployment.
- Strengthen privacy controls, authorization and input/output validation before any real-world use.

Do not enter actual account numbers, card details, passwords, PINs, OTPs or personal financial information. The fictional knowledge base is not financial advice or official bank policy.

## Troubleshooting

| Problem | What to check |
|---|---|
| Model cannot load / missing configuration | Confirm that all required files in `saved_models/` are non-empty; ensure the extracted bundle is in the correct folder. |
| Question-answering pipeline missing | Use the pinned Transformers 4.x runtime rather than a version that removes the extractive QA pipeline. |
| DistilBERT rejects `token_type_ids` | Disable token type IDs for the model's input. |
| SentenceTransformer module or pooling errors | Use the compatible saved configuration and runtime pins; keep an untouched backup of the original model. |
| Tesseract not found | Install the executable separately and set the correct executable path or PATH. |
| Slow local complaint response | Qwen CPU generation can take minutes. Use the FAQ/classifier for quick component checks and allow sufficient time for the live full-system test. |
| API configuration | Ensure `groq_api.py` is beside `app_api_modular.py`, the additional API dependencies are installed, and authorized API settings are configured privately. Do not commit credentials. |
| API request fails | Check the reported HTTP status, configured model, credential validity, quota and network connectivity. Local FAQ and classification models do not require Groq generation. |

## References and AI assistance

- Consumer Financial Protection Bureau (CFPB), [Consumer Complaint Database](https://www.consumerfinance.gov/data-research/consumer-complaints/).
- Dataset mirror: [CFPB Consumer Complaints on Hugging Face](https://huggingface.co/datasets/vivekkopthsd/cfpb-consumer-complaints).
- Hugging Face, [DistilBERT base uncased](https://huggingface.co/distilbert/distilbert-base-uncased).
- Sentence Transformers, [all-MiniLM-L6-v2](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2).
- Hugging Face, [DistilBERT fine-tuned on SQuAD](https://huggingface.co/distilbert/distilbert-base-cased-distilled-squad).
- Qwen, [Qwen2.5-3B-Instruct](https://huggingface.co/Qwen/Qwen2.5-3B-Instruct).
- OpenAI, [GPT-OSS-120B](https://huggingface.co/openai/gpt-oss-120b); [Groq](https://groq.com/); [LangChain](https://www.langchain.com/).
- [Tesseract OCR](https://github.com/tesseract-ocr/tesseract), [OpenCV](https://opencv.org/), [TensorFlow/Keras](https://www.tensorflow.org/), and [Streamlit](https://streamlit.io/).
- Project source and experimental notebooks: [Resolve-AI](https://github.com/youssefeldawey0/Resolve-AI).

**Reused components:** pretrained transformer checkpoints, tokenizers, library implementations and OCR engine. **Team implementation:** data preparation and label mapping, recurrent model architectures and training, DistilBERT fine-tuning, model comparison, intent examples, fictional knowledge base, prompting and output validation, complaint routing, OCR intake, Streamlit integration and modular API orchestration.

**AI assistance disclosure:** ChatGPT assisted with code suggestions, troubleshooting, prompt design, integration and documentation. Reported numerical model results are taken from the project notebook outputs or explicitly marked calculations; proposed tests are not presented as completed experiments. Team members should verify the code and results and explain their own contributions during the discussion.

## Technology stack

Python · PyTorch · TensorFlow/Keras · Hugging Face Transformers · Sentence Transformers · scikit-learn · Pandas · NumPy · DuckDB · NLTK · OpenCV · Tesseract · Streamlit · Groq · LangChain · python-dotenv
