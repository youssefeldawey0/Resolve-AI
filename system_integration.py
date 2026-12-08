# Smart AI-Based Customer Complaint Classification and Routing System
# Runtime integration module; notebook tests and installation cells removed.
import os

os.environ["USE_TF"] = "0"
os.environ["USE_TORCH"] = "1"

import json
import pandas as pd
import torch
import pytesseract

from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification,
    AutoModelForQuestionAnswering,
    AutoModelForCausalLM,
    pipeline
)

from sentence_transformers import SentenceTransformer, util

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_DIR = os.path.join(BASE_DIR, "saved_models")

device = "cuda" if torch.cuda.is_available() else "cpu"

def load_json(filename):
    with open(os.path.join(MODEL_DIR, filename), "r", encoding="utf-8") as f:
        return json.load(f)


# Classification Configurations
bert_label_config = load_json("bert_label_config.json")
routing_config = load_json("routing_config.json")

id2label = {
    int(k): v for k, v in bert_label_config["id2label"].items()
}

department_mapping = routing_config["department_mapping"]
confidence_threshold = routing_config["confidence_threshold"]

# LLM Configurations
knowledge_base = load_json("knowledge_base.json")
intent_examples = load_json("intent_examples.json")
llm_config = load_json("llm_config.json")

# Qwen System Prompt
with open(os.path.join(MODEL_DIR, "qwen_system_prompt.txt"),
          "r", encoding="utf-8") as f:
    QWEN_system_prompt = f.read()

# OCR Configuration
ocr_config = load_json("ocr_config.json")

if os.path.isfile(ocr_config["tesseract_path"]):
    pytesseract.pytesseract.tesseract_cmd = ocr_config["tesseract_path"]

bert_model_path = os.path.join(MODEL_DIR, "bert_complaint_model")

# Load tokenizer
bert_tokenizer = AutoTokenizer.from_pretrained(
    bert_model_path,
    local_files_only=True
)

# Load classification model
bert_model = AutoModelForSequenceClassification.from_pretrained(
    bert_model_path,
    local_files_only=True
).to(device)

bert_model.eval()

assert bert_model.config.num_labels == len(id2label)

intent_model_path = os.path.join(MODEL_DIR, "intent_model")

# Load Sentence Transformer
intent_model = SentenceTransformer(
    intent_model_path,
    device=device,
    local_files_only=True
)

# Generate intent embeddings
intent_embeddings = {}

for intent, examples in intent_examples.items():

    intent_embeddings[intent] = intent_model.encode(
        examples,
        convert_to_tensor=True,
        normalize_embeddings=True
    )

# Generate knowledge base embeddings
kb_topics = list(knowledge_base.keys())
kb_contexts = list(knowledge_base.values())

kb_embeddings = intent_model.encode(
    kb_contexts,
    convert_to_tensor=True,
    normalize_embeddings=True
)

qa_model_path = os.path.join(MODEL_DIR, "qa_model")

# Load QA tokenizer
qa_tokenizer = AutoTokenizer.from_pretrained(
    qa_model_path,
    local_files_only=True
)

# Load QA model
qa_model = AutoModelForQuestionAnswering.from_pretrained(
    qa_model_path,
    local_files_only=True
).to(device)

qa_model.eval()

# Create QA pipeline
qa_pipe = pipeline(
    "question-answering",
    model=qa_model,
    tokenizer=qa_tokenizer,
    device=0 if device == "cuda" else -1
)

qwen_model_path = os.path.join(MODEL_DIR, "qwen_model")

# Load Qwen tokenizer
qwen_tokenizer = AutoTokenizer.from_pretrained(
    qwen_model_path,
    local_files_only=True
)

# Load Qwen model
qwen_model = AutoModelForCausalLM.from_pretrained(
    qwen_model_path,
    torch_dtype=torch.bfloat16,
    low_cpu_mem_usage=True,
    local_files_only=True
).to(device)

qwen_model.eval()

# Create text generation pipeline
llmpipe = pipeline(
    "text-generation",
    model=qwen_model,
    tokenizer=qwen_tokenizer,
    device=0 if device == "cuda" else -1
)

import sys

# Import saved OCR function
sys.path.insert(0, os.path.abspath(MODEL_DIR))

from ocr_functions import extract_text_from_image

def predict_bert(text):

    inputs = bert_tokenizer(
        text,
        padding="max_length",
        truncation=True,
        max_length=128,
        return_tensors="pt",
        return_token_type_ids=False
    ).to(device)

    with torch.no_grad():
        outputs = bert_model(**inputs)
        probabilities = torch.softmax(outputs.logits, dim=1)

    confidence, predicted_class = torch.max(probabilities, dim=1)

    return {
        "Category": id2label[predicted_class.item()],
        "Confidence": round(confidence.item() * 100, 2)
    }

def route_complaint(category, confidence):

    if confidence < confidence_threshold:
        return "Manual Review"

    return department_mapping.get(category, "Manual Review")


def predict_complaint(text):

    result = predict_bert(text)

    department = route_complaint(
        result["Category"],
        result["Confidence"]
    )

    result["Department"] = department

    if department == "Manual Review":
        result["Status"] = "Requires Manual Review"
    else:
        result["Status"] = "Automatically Routed"

    return result

def detect_intent(text):

    text_embedding = intent_model.encode(
        text,
        convert_to_tensor=True,
        normalize_embeddings=True
    )

    intent_scores = {}

    for intent, embeddings in intent_embeddings.items():

        similarities = util.cos_sim(
            text_embedding,
            embeddings
        )

        intent_scores[intent] = similarities.max().item()

    predicted_intent = max(intent_scores, key=intent_scores.get)

    similarity_score = intent_scores[predicted_intent]

    return {
        "Intent": predicted_intent,
        "Similarity": round(similarity_score * 100, 2)
    }

def retrieve_context(question):

    question_embedding = intent_model.encode(
        question,
        convert_to_tensor=True,
        normalize_embeddings=True
    )

    similarities = util.cos_sim(
        question_embedding,
        kb_embeddings
    )[0]

    best_index = similarities.argmax().item()

    return {
        "Topic": kb_topics[best_index],
        "Context": kb_contexts[best_index],
        "Similarity": round(similarities[best_index].item() * 100, 2)
    }


# In[23]:


def answer_question(question):

    retrieved = retrieve_context(question)

    if retrieved["Similarity"] < llm_config["retrieval_threshold"]:

        return {
            "Question": question,
            "Answer": "This information is not available in our knowledge base."
        }

    result = qa_pipe(
        question=question,
        context=retrieved["Context"]
    )

    qa_score = round(result["score"] * 100, 2)

    if qa_score < llm_config["qa_threshold"]:
        answer = "This information is not available in our knowledge base."
    else:
        answer = result["answer"]

    return {
        "Question": question,
        "Topic": retrieved["Topic"],
        "Answer": answer,
        "Retrieval_Similarity": retrieved["Similarity"],
        "QA_Score": qa_score
    }

def validate_qwen_output(output):

    try:

        result = json.loads(output.strip())

        if not isinstance(result, dict):
            return None

        required_keys = {
            "response",
            "status",
            "complaint_summary"
        }

        valid_statuses = [
            "NEED_MORE_INFO",
            "COMPLAINT_READY",
            "OUT_OF_SCOPE"
        ]

        if set(result.keys()) != required_keys:
            return None

        if not all(isinstance(value, str) for value in result.values()):
            return None

        if not result["response"].strip():
            return None

        if result["status"] not in valid_statuses:
            return None

        if result["status"] == "COMPLAINT_READY":

            if not result["complaint_summary"].strip():
                return None

        else:

            if result["complaint_summary"].strip():
                return None

        return result

    except (json.JSONDecodeError, TypeError, AttributeError):

        return None



# In[26]:


def generate_qwen_response(user_message, temperature=0.3):

    messages = [
        {
            "role": "system",
            "content": QWEN_system_prompt
        },
        {
            "role": "user",
            "content": user_message
        }
    ]

    for attempt in range(llm_config["max_attempts"]):

        output = llmpipe(
            messages,
            max_new_tokens=llm_config["max_new_tokens"],
            do_sample=True,
            temperature=temperature,
            return_full_text=False
        )

        generated_text = output[0]["generated_text"]

        result = validate_qwen_output(generated_text)

        if result is not None:
            return result

        messages = [
            {
                "role": "system",
                "content": QWEN_system_prompt +
                "\nIMPORTANT: Return only a valid JSON object."
            },
            {
                "role": "user",
                "content": user_message
            }
        ]

    return {
        "response": "I'm unable to process your request right now. Could you please rephrase your complaint?",
        "status": "NEED_MORE_INFO",
        "complaint_summary": ""
    }

def chatbot(user_message):

    if not user_message.strip():

        return {
            "Response": "Please enter a message."
        }

    intent_result = detect_intent(user_message)

    intent = intent_result["Intent"]
    similarity = intent_result["Similarity"]

    # Reject low similarity messages
    if similarity < 40:

        return {
            "Intent": "OUT_OF_SCOPE",
            "Similarity": similarity,
            "Response": "I can only assist with banking inquiries and complaints."
        }

    # FAQ
    if intent == "FAQ":

        result = answer_question(user_message)

        return {
            "Intent": intent,
            "Similarity": similarity,
            "Response": result["Answer"]
        }

    # Complaint
    elif intent == "COMPLAINT":

        result = generate_qwen_response(
            user_message,
            temperature=llm_config["temperature"]
        )

        chatbot_result = {
            "Intent": intent,
            "Similarity": similarity,
            "Response": result["response"],
            "Status": result["status"],
            "Complaint_Summary": result["complaint_summary"]
        }

        # Classify and route completed complaints
        if result["status"] == "COMPLAINT_READY":

            prediction = predict_complaint(
                result["complaint_summary"]
            )

            chatbot_result["Category"] = prediction["Category"]
            chatbot_result["Confidence"] = prediction["Confidence"]
            chatbot_result["Department"] = prediction["Department"]
            chatbot_result["Routing_Status"] = prediction["Status"]

        return chatbot_result

    # Greeting
    elif intent == "GREETING":

        return {
            "Intent": intent,
            "Similarity": similarity,
            "Response": "Hello! How can I help you with your banking needs today?"
        }

    # Out of scope
    else:

        return {
            "Intent": intent,
            "Similarity": similarity,
            "Response": "I can only assist with banking inquiries and complaints."
        }

def process_image_complaint(image_path):

    extracted_text = extract_text_from_image(image_path)

    if not extracted_text.strip():

        return {
            "Status": "OCR_FAILED",
            "Response": "No readable text was found in the image."
        }

    return {
        "Status": "REVIEW_REQUIRED",
        "Extracted_Text": extracted_text
    }

from datetime import datetime
import uuid

DATA_DIR = os.path.join(BASE_DIR, "data")
CSV_PATH = os.path.join(DATA_DIR, "complaints.csv")

# Create data folder
os.makedirs(DATA_DIR, exist_ok=True)

# Define CSV columns
complaint_columns = [
    "complaint_id",
    "complaint_text",
    "complaint_summary",
    "category",
    "confidence",
    "department",
    "routing_status",
    "complaint_status",
    "input_source",
    "created_at",
    "updated_at"
]


def init_storage():

    if not os.path.exists(CSV_PATH):

        df_complaints = pd.DataFrame(
            columns=complaint_columns
        )

        df_complaints.to_csv(
            CSV_PATH,
            index=False,
            encoding="utf-8"
        )

        print("Complaint storage created successfully!")

    else:

        print("Complaint storage already exists.")

    print("Storage Path:", os.path.abspath(CSV_PATH))

init_storage()

def add_complaint(complaint_text, result, input_source="Text"):

    if result.get("Status") != "COMPLAINT_READY":
        return None

    # Generate unique complaint ID
    complaint_id = "CMP-" + uuid.uuid4().hex.upper()

    current_time = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    new_complaint = {
        "complaint_id": complaint_id,
        "complaint_text": complaint_text,
        "complaint_summary": result["Complaint_Summary"],
        "category": result["Category"],
        "confidence": result["Confidence"],
        "department": result["Department"],
        "routing_status": result["Routing_Status"],
        "complaint_status": "Pending",
        "input_source": input_source,
        "created_at": current_time,
        "updated_at": current_time
    }

    # Convert complaint to DataFrame
    new_row = pd.DataFrame(
        [new_complaint],
        columns=complaint_columns
    )

    # Append complaint to CSV
    new_row.to_csv(
        CSV_PATH,
        mode="a",
        header=False,
        index=False,
        encoding="utf-8"
    )

    return complaint_id
