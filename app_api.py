import os
import base64
import io
from PIL import Image
import hmac
import tempfile
import threading
from pathlib import Path
from datetime import datetime
import pandas as pd
import streamlit as st

AVATAR_B64 = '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'
AVATAR = Image.open(io.BytesIO(base64.b64decode(AVATAR_B64)))

st.set_page_config(page_title='Resolve AI | Banking Support', page_icon='✦', layout='wide')
st.markdown('''<style>
:root {color-scheme:dark;}
.stApp, [data-testid="stAppViewContainer"] {background:radial-gradient(ellipse at 85% 0%,#182646 0%,#0a1020 48%);color:#e6edf9;}
[data-testid="stHeader"] {background:transparent;}
[data-testid="stSidebar"] {background:#0d1528;border-right:1px solid #25334d;}
[data-testid="stSidebar"] * {color:#cbd9ef !important;}
.block-container {max-width:1250px;padding-top:2.8rem;padding-bottom:3rem;}
.stApp h1,.stApp h2,.stApp h3,.stApp p,.stApp label {color:#e6edf9;}
.hero {display:flex;align-items:center;justify-content:space-between;gap:24px;background:linear-gradient(120deg,#17243f,#192b50 70%,#123e49);border:1px solid #35496c;color:white;padding:34px;border-radius:24px;margin-bottom:24px;box-shadow:0 18px 50px #0003;}
.hero h1 {color:#f5f8ff;margin:12px 0;font-size:2.45rem;letter-spacing:-1.2px;}
.hero p {color:#b9cbe5;margin:0;max-width:650px;line-height:1.65;}
.hero img {width:126px;height:126px;border-radius:50%;box-shadow:0 0 36px #58e6d433;}
.eyebrow {font-size:11px;letter-spacing:2px;font-weight:700;color:#73e9d4;}
[data-testid="stMetric"] {background:#121d32;border:1px solid #2b3b57;border-radius:17px;padding:19px;}
[data-testid="stMetricValue"] {color:#8de9df;}
[data-testid="stChatMessage"] {background:#121d32;border:1px solid #263651;border-radius:18px;padding:16px;margin-bottom:10px;}
[data-testid="stChatMessage"] img {border-radius:50%;}
[data-testid="stExpander"], [data-testid="stForm"], [data-testid="stVerticalBlockBorderWrapper"] {border-color:#30415e;}
.stButton button,.stFormSubmitButton button {background:#1a2944;color:#e5efff;border:1px solid #3b5275;border-radius:12px;font-weight:600;min-height:42px;}
.stButton button:hover,.stFormSubmitButton button:hover {border-color:#6ce6d5;color:#6ce6d5;}
button[kind="primary"] {background:#65dfce!important;color:#09242b!important;border:0!important;}
[data-baseweb="input"], [data-baseweb="textarea"], [data-baseweb="select"] > div, [data-testid="stFileUploaderDropzone"], [data-testid="stChatInput"] {background:#142038!important;color:#e6edf9!important;border-color:#344762!important;}
input,textarea {color:#e6edf9!important;}
[data-testid="stCaptionContainer"] p {color:#9aafcd;}
@media(max-width:650px){.hero{padding:20px;gap:12px}.hero h1{font-size:1.65rem}.hero img{width:72px;height:72px}}
</style>''', unsafe_allow_html=True)

def get_setting(name):
    # Read simple KEY=value settings from the project's local .env file.
    env_path = Path(__file__).resolve().parent / ".env"
    if env_path.is_file():
        for line in env_path.read_text(encoding="utf-8-sig").splitlines():
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            key, sep, value = line.partition("=")
            if sep and key.strip() == name:
                value = value.strip()
                if len(value) >= 2 and value[0] == value[-1] and value[0] in ("'", '"'):
                    value = value[1:-1]
                if value:
                    return value
    value = os.environ.get(name, "").strip()
    if value:
        return value
    try:
        return str(st.secrets.get(name, ""))
    except Exception:
        return ""

@st.cache_resource(show_spinner=False)
def backend():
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

            import urllib.request
            import urllib.error
            key = get_setting("GROQ_API_KEY")
            if not key:
                raise RuntimeError("Configure GROQ_API_KEY before sending complaints.")
            payload = {
                "model": get_setting("GROQ_MODEL") or "openai/gpt-oss-120b",
                "messages": messages,
                "temperature": temperature,
                "max_completion_tokens": max(1024, llm_config["max_new_tokens"]),
                "response_format": {"type": "json_object"}
            }
            request = urllib.request.Request(
                "https://api.groq.com/openai/v1/chat/completions",
                data=json.dumps(payload).encode("utf-8"),
                headers={"Authorization": "Bearer " + key, "Content-Type": "application/json", "Accept": "application/json", "User-Agent": "ResolveAI/1.0"},
                method="POST"
            )
            try:
                with urllib.request.urlopen(request, timeout=60) as response:
                    output = json.load(response)
                generated_text = output["choices"][0]["message"]["content"]
            except urllib.error.HTTPError as exc:
                raw = exc.read(8192).decode("utf-8", errors="replace")
                try:
                    error = json.loads(raw).get("error", {})
                    detail = str(error.get("message", "")) if isinstance(error, dict) else str(error)
                    code = str(error.get("code", "")) if isinstance(error, dict) else ""
                except (ValueError, AttributeError):
                    detail = "Non-JSON response from server or network intermediary."
                    code = ""
                detail = detail.replace(key, "[REDACTED]").replace(user_message, "[REDACTED]")
                import re
                detail = re.sub(r"gsk_[A-Za-z0-9_-]+", "[REDACTED]", detail)
                code = re.sub(r"[^a-zA-Z0-9_.-]", "", code)[:100]
                raise RuntimeError(f"Groq API HTTP {exc.code}; model={payload['model']}; code={code}; detail={detail[:500]}") from None
            except (urllib.error.URLError, TimeoutError):
                raise RuntimeError("Groq API connection failed or timed out.") from None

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
                    user_message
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
    CSV_PATH = os.path.join(DATA_DIR, "complaints_api.csv")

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

    from types import SimpleNamespace
    return SimpleNamespace(chatbot=chatbot, process_image_complaint=process_image_complaint, add_complaint=add_complaint), threading.RLock()

CSV = Path(__file__).resolve().parent / 'data' / 'complaints_api.csv'
STATUSES = ['Pending', 'In Progress', 'Resolved']

def hero(title, subtitle):
    st.markdown(f'<div class="hero"><div><div class="eyebrow">● RESOLVE AI &nbsp; / &nbsp; INTELLIGENT SUPPORT</div><h1>{title}</h1><p>{subtitle}</p></div><img alt="Resolve AI assistant" src="data:image/png;base64,{AVATAR_B64}"></div>', unsafe_allow_html=True)

def read_records():
    if not CSV.exists():
        return pd.DataFrame(columns=['complaint_id','category','department','complaint_status','created_at','updated_at'])
    return pd.read_csv(CSV, keep_default_na=False)

def load():
    with st.spinner('Loading AI models for the first time…'):
        return backend()

for key, value in {'messages': [], 'pending': None, 'ocr_text': '', 'admin_ok': False, 'last_id': ''}.items():
    if key not in st.session_state:
        st.session_state[key] = value

with st.sidebar:
    st.image(AVATAR, width=76)
    st.title('Resolve AI')
    st.caption('INTELLIGENT COMPLAINT MANAGEMENT')
    page = st.radio('WORKSPACE', ['AI Assistant', 'Track Complaint', 'Admin Dashboard', 'About System'])
    st.divider()
    st.caption('Academic prototype • English language')
    st.caption('Simulated banking policies and routing. Use fictional examples only.')

def send(text, source):
    if not text.strip():
        return
    if not st.session_state.get('fictional_input_ok', False):
        st.warning('Confirm fictional input before sending a message.')
        return
    if st.session_state.pending is not None:
        st.warning('Submit or discard the current complaint first.')
        return
    try:
        api, lock = load()
        with st.spinner('Analyzing your message…'):
            with lock:
                result = api.chatbot(text)
        st.session_state.messages.extend([('user', text), ('assistant', result.get('Response', 'No response available.'))])
        if result.get('Status') == 'COMPLAINT_READY':
            st.session_state.pending = (text, result, source)
        elif result.get('Status') == 'NEED_MORE_INFO':
            st.session_state.messages.append(('assistant', 'Please resend the full complaint with the additional details.'))
        st.rerun()
    except Exception as exc:
        st.error('Unable to process the message. Check the terminal, API settings and model setup.')
        print(type(exc).__name__, str(exc))

if page == 'AI Assistant':
    hero('How can we help you?', 'Ask a banking question or report an issue. AI will analyze and route your complaint.')
    st.info('Demo only. Complaint text is sent to Groq before submission. Use fictional data only; do not enter real names, account numbers, card details, passwords or personal documents.')
    st.checkbox('I will use fictional data only and understand complaints are sent to Groq.', key='fictional_input_ok')
    a,b,c = st.columns(3)
    a.metric('AI engine', 'Resolve', 'Demo assistant')
    b.metric('Categories', '9')
    c.metric('Input modes', 'Text + OCR')
    chat, side = st.columns([2,1], gap='large')
    with side:
        st.subheader('Quick actions')
        for label, example in [('Card charged twice','My credit card was charged twice for the same purchase.'), ('Card replacement fee','How much does card replacement cost?'), ('ATM issue','The ATM displayed a completion message but did not dispense cash.')]:
            if st.button(label, use_container_width=True):
                send(example, 'Text')
        with st.expander('Upload complaint image', expanded=True):
            upload = st.file_uploader('Fictional English screenshot', type=['png','jpg','jpeg'])
            if st.button('Extract text', disabled=upload is None):
                if upload.size > 5*1024*1024:
                    st.error('Please choose an image under 5 MB.')
                else:
                    path = None
                    try:
                        api, lock = load()
                        with tempfile.NamedTemporaryFile(delete=False, suffix=Path(upload.name).suffix) as f:
                            path = f.name
                            f.write(upload.getvalue())
                        with lock:
                            result = api.process_image_complaint(path)
                        st.session_state.ocr_text = result.get('Extracted_Text','')
                        if not st.session_state.ocr_text:
                            st.warning('No readable text found.')
                    except Exception as exc:
                        st.error('OCR failed. Check Tesseract installation and image.')
                        print(type(exc).__name__, str(exc))
                    finally:
                        if path and os.path.exists(path):
                            os.unlink(path)
            if st.session_state.ocr_text:
                reviewed = st.text_area('Review and remove sensitive information', key='ocr_text', height=150)
                if st.button('Send reviewed text'):
                    send(reviewed, 'Image')
    with chat:
        st.subheader('Support conversation')
        with st.chat_message('assistant', avatar=AVATAR):
            st.write('Welcome to Resolve AI. How can I assist you today?')
        for role, message in st.session_state.messages:
            with st.chat_message(role, avatar=AVATAR if role == 'assistant' else None):
                st.write(message)
        if st.session_state.last_id:
            st.success('Complaint registered: ' + st.session_state.last_id)
        if st.session_state.pending:
            text, result, source = st.session_state.pending
            with st.container(border=True):
                st.subheader('Review your complaint')
                st.write(result['Complaint_Summary'])
                x,y = st.columns(2)
                x.markdown('**Category**')
                x.write(result['Category'])
                y.metric('Model confidence', f"{result['Confidence']:.2f}%")
                st.write('Department:', result['Department'])
                st.write('Routing:', result['Routing_Status'])
                st.caption('Confidence is a model score, not a guarantee of correctness.')
                confirm = st.checkbox('I confirm this is fictional demo data and approve submission.')
                x,y = st.columns(2)
                if x.button('Submit complaint', type='primary', disabled=not confirm):
                    try:
                        api, lock = load()
                        with lock:
                            cid = api.add_complaint(text, result, source)
                        if cid:
                            st.session_state.last_id = cid
                            st.session_state.pending = None
                            st.rerun()
                        else:
                            st.error('Complaint was not saved.')
                    except Exception as exc:
                        st.error('Unable to save complaint.')
                        print(type(exc).__name__, str(exc))
                if y.button('Discard'):
                    st.session_state.pending = None
                    st.rerun()
        message = st.chat_input('Type your banking question or complaint…', disabled=st.session_state.pending is not None)
        if message:
            send(message, 'Text')
        if st.button('Clear conversation'):
            st.session_state.messages = []
            st.session_state.pending = None
            st.session_state.last_id = ''
            st.rerun()

elif page == 'Track Complaint':
    hero('Track your complaint', 'Follow the progress of your submitted request.')
    cid = st.text_input('Complaint ID', placeholder='CMP-…').strip().upper()
    if st.button('Find complaint', type='primary'):
        df = read_records()
        match = df[df['complaint_id'] == cid] if cid else df.iloc[:0]
        if match.empty:
            st.warning('No matching complaint found.')
        else:
            row = match.iloc[0]
            a,b,c = st.columns(3)
            a.metric('Status', row['complaint_status'])
            b.metric('Category', row['category'])
            c.metric('Department', row['department'])
            st.write('Submitted:', row['created_at'])
            st.write('Last updated:', row['updated_at'])
            if row['complaint_status'] in STATUSES:
                st.progress((STATUSES.index(row['complaint_status'])+1)/3)
            st.caption('Tracking shows simulated processing status, not actual bank activity.')

elif page == 'Admin Dashboard':
    hero('Operations dashboard', 'Monitor complaint volumes, routing and resolution progress.')
    password = get_setting('RESOLVE_ADMIN_PASSWORD')
    if not password:
        st.warning('Admin access is disabled until RESOLVE_ADMIN_PASSWORD is configured.')
    else:
        if not st.session_state.admin_ok:
            with st.form('admin_login'):
                entered = st.text_input('Admin password', type='password')
                if st.form_submit_button('Sign in'):
                    if hmac.compare_digest(entered.encode(), password.encode()):
                        st.session_state.admin_ok = True
                        st.rerun()
                    else:
                        st.error('Incorrect password.')
        else:
            if st.button('Sign out'):
                st.session_state.admin_ok = False
                st.rerun()
            df = read_records()
            a,b,c,d = st.columns(4)
            a.metric('Total complaints',len(df))
            for col,status in zip([b,c,d],STATUSES):
                col.metric(status,int((df['complaint_status']==status).sum()))
            if df.empty:
                st.info('No complaints registered yet.')
            else:
                a,b = st.columns(2)
                with a:
                    st.subheader('By category')
                    st.bar_chart(df['category'].value_counts())
                with b:
                    st.subheader('By department')
                    st.bar_chart(df['department'].value_counts())
                st.subheader('Complaint register')
                status_filter = st.selectbox('Filter by status',['All']+STATUSES)
                shown = df if status_filter=='All' else df[df['complaint_status']==status_filter]
                st.dataframe(shown[['complaint_id','category','department','complaint_status','created_at']], hide_index=True, use_container_width=True)
                with st.form('update_status'):
                    cid = st.selectbox('Complaint ID',df['complaint_id'].tolist())
                    status = st.selectbox('New status',STATUSES)
                    if st.form_submit_button('Update status', type='primary'):
                        try:
                            api, lock = load()
                            with lock:
                                current = read_records()
                                mask = current['complaint_id']==cid
                                current.loc[mask,'complaint_status'] = status
                                current.loc[mask,'updated_at'] = datetime.now().strftime('%Y-%m-%d %H:%M:%S')
                                temp = CSV.with_suffix('.tmp')
                                current.to_csv(temp,index=False,encoding='utf-8')
                                os.replace(temp,CSV)
                            st.rerun()
                        except Exception as exc:
                            st.error('Update failed.')
                            print(type(exc).__name__, str(exc))
else:
    hero('Intelligence behind Resolve AI', 'An academic NLP system for complaint understanding and department routing.')
    st.subheader('System architecture')
    st.code('Text / OCR → MiniLM intent detection\n  FAQ → Knowledge retrieval → Extractive QA\n  Complaint → Groq summary + original text → DistilBERT → Department\n  User confirmation → CSV → Tracking & dashboard',language=None)
    st.subheader('Classification test accuracy')
    st.bar_chart(pd.DataFrame({'Accuracy (%)':[57.24,78.20,84.74]},index=['RNN','BiLSTM','DistilBERT']))
    st.caption('Reported project test-set results. DistilBERT is the deployed classifier.')
    st.write('Models: MiniLM, DistilBERT classification, DistilBERT extractive QA, Groq-hosted LLM and Tesseract OCR.')
    st.info('Limitations: English only, no multi-turn model memory, fictional bank policies, simulated routing and local CSV storage. Complaint text is sent to Groq; API availability and limits apply.')
