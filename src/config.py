import os
from dotenv import load_dotenv
from langchain_google_genai import ChatGoogleGenerativeAI, GoogleGenerativeAIEmbeddings
from langchain_postgres import PGVector

load_dotenv()

def required(name):
    value = os.getenv(name, "").strip()
    if not value:
        raise ValueError(f"Configure {name} no arquivo .env.")
    return value

def embeddings():
    required("GOOGLE_API_KEY")
    return GoogleGenerativeAIEmbeddings(model=required("GOOGLE_EMBEDDING_MODEL"))

def vector_store():
    return PGVector(
        embeddings=embeddings(),
        collection_name=required("PG_VECTOR_COLLECTION_NAME"),
        connection=required("DATABASE_URL"),
        use_jsonb=True,
    )

def chat_model():
    required("GOOGLE_API_KEY")
    return ChatGoogleGenerativeAI(model=required("GOOGLE_LLM_MODEL"), temperature=0)