import json
import os
from pathlib import Path

from dotenv import dotenv_values
from langchain_groq import ChatGroq
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser

BASE_DIR = Path(__file__).resolve().parent


def create_chain(api_key, model_name, temperature=0.3, max_tokens=1024):
    prompt = ChatPromptTemplate.from_messages([
        ("system", "{system_prompt}"),
        ("human", "{user_message}")
    ])

    llm = ChatGroq(
        model=model_name,
        api_key=api_key,
        temperature=temperature,
        timeout=60,
        max_retries=2,
        default_headers={"User-Agent": "ResolveAI/1.0"}
    ).bind(
        response_format={"type": "json_object"},
        max_completion_tokens=max_tokens
    )

    return prompt | llm | StrOutputParser()


def generate_groq_response(user_message, temperature=0.3):
    settings = dotenv_values(BASE_DIR / ".env")
    api_key = settings.get("GROQ_API_KEY") or os.getenv("GROQ_API_KEY")
    model_name = settings.get("GROQ_MODEL") or os.getenv("GROQ_MODEL") or "openai/gpt-oss-120b"

    if not api_key or api_key == "your_api_key_here":
        raise RuntimeError("Configure GROQ_API_KEY in your private .env file.")

    model_dir = BASE_DIR / "saved_models"
    system_prompt = (model_dir / "qwen_system_prompt.txt").read_text(encoding="utf-8")
    config = json.loads((model_dir / "llm_config.json").read_text(encoding="utf-8"))

    chain = create_chain(
        api_key, model_name, temperature,
        max_tokens=max(1024, config["max_new_tokens"])
    )

    output = chain.invoke({
        "system_prompt": system_prompt,
        "user_message": user_message
    })

    return json.loads(output)