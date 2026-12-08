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

    predicted_intent = max(
        intent_scores,
        key=intent_scores.get
    )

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


def answer_question(question):

    retrieved = retrieve_context(question)

    if retrieved["Similarity"] < 40:
        return {
            "Question": question,
            "Answer": "This information is not available in our knowledge base."
        }

    result = qa_pipe(
        question=question,
        context=retrieved["Context"]
    )

    qa_score = round(result["score"] * 100, 2)

    if qa_score < 15:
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


def generate_qwen_response(user_message, temperature=0.3):

    messages = [
        {"role": "system", "content": QWEN_system_prompt},
        {"role": "user", "content": user_message}
    ]

    # Maximum 2 attempts
    for attempt in range(2):

        output = llmpipe(
            messages,
            max_new_tokens=256,
            do_sample=True,
            temperature=temperature,
            return_full_text=False
        )

        generated_text = output[0]["generated_text"]

        result = validate_qwen_output(generated_text)

        if result is not None:
            return result

        # Retry with additional instructions
        messages = [
            {
                "role": "system",
                "content": QWEN_system_prompt +
                "\nIMPORTANT: Return only a valid JSON object."
            },
            {"role": "user", "content": user_message}
        ]

    # Fallback response
    result = {
        "response": "I'm unable to process your request right now. Could you please rephrase your complaint?",
        "status": "NEED_MORE_INFO",
        "complaint_summary": ""
    }

    return result


def chatbot(user_message):

    if not user_message.strip():
        return {
            "Response": "Please enter a message."
        }

    intent_result = detect_intent(user_message)
    intent = intent_result["Intent"]

    if intent == "FAQ":

        result = answer_question(user_message)

        return {
            "Intent": intent,
            "Response": result["Answer"]
        }

    elif intent == "COMPLAINT":

        result = generate_qwen_response(user_message)

        return {
            "Intent": intent,
            "Response": result["response"],
            "Status": result["status"],
            "Complaint_Summary": result["complaint_summary"]
        }

    elif intent == "GREETING":

        return {
            "Intent": intent,
            "Response": "Hello! How can I help you with your banking needs today?"
        }

    else:

        return {
            "Intent": intent,
            "Response": "I can only assist with banking inquiries and complaints."
        }


