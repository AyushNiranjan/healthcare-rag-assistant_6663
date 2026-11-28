
import os

from dotenv import load_dotenv
from langchain_groq import ChatGroq


load_dotenv(override=True)


def get_llm():

    api_key = os.getenv("GROQ_API_KEY")
    model_name = os.getenv("GROQ_MODEL")

    if not api_key:
        raise ValueError("GROQ_API_KEY is missing.")

    if not model_name:
        raise ValueError("GROQ_MODEL is missing.")

    llm = ChatGroq(
        model=model_name,
        api_key=api_key,
        temperature=0,
        max_tokens=1024,
        timeout=30,
        max_retries=2
    )

    return llm
