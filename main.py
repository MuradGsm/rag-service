import os
import sys
from enum import StrEnum
from pathlib import Path

import psycopg
from dotenv import load_dotenv
from openai import OpenAI
from pgvector.psycopg import register_vector
from langchain_openai import ChatOpenAI
from langchain_core.tools import tool
from langchain.agents import create_agent
load_dotenv()

BASE_DIR = Path(__file__).resolve().parent

DATABASE_URL = os.environ["DATABASE_URL"]
EMBEDDING_MODEL = "nvidia/nemotron-3.5-embed-8b"
CHAT_MODEL = "nvidia/nemotron-3-ultra-550b-a55b"
DIMENSIONS = 768
BATCH_SIZE = 32
CHUNK_SIZE = 1500    
CHUNK_OVERLAP = 200

SYSTEM_PROMT = (BASE_DIR / "data" / "promt.md").read_text(encoding="utf-8")

client = OpenAI(
    api_key=os.environ["EMBED_MODEL_KEY"],
    base_url="https://integrate.api.nvidia.com/v1",
)


class EmbeddingTaskType(StrEnum):
    RETRIEVAL_DOCUMENT = "passage"
    RETRIEVAL_QUERY = "query"


def embed(texts: list[str], task_type: EmbeddingTaskType) -> list[list[float]]:
    vectors: list[list[float]] = []
    for i in range(0, len(texts), BATCH_SIZE):
        batch = texts[i : i + BATCH_SIZE]
        response = client.embeddings.create(
            model=EMBEDDING_MODEL,
            input=batch,
            dimensions=DIMENSIONS,
            extra_body={"input_type": task_type.value, "truncate": "END"},
        )
        vectors.extend(item.embedding for item in response.data)
    return vectors


def split_text(text: str) -> list[str]:
    step = CHUNK_SIZE - CHUNK_OVERLAP
    return [c for i in range(0, len(text), step) if (c := text[i : i + CHUNK_SIZE].strip())]


def index_documents() -> None:
    paths = sorted((BASE_DIR / "data" / "docs").glob("*.md"))
    chunks = [
        chunk
        for path in paths
        for chunk in split_text(path.read_text(encoding="utf-8"))
    ]
    vectors = embed(chunks, EmbeddingTaskType.RETRIEVAL_DOCUMENT)

    with psycopg.connect(DATABASE_URL) as conn:
        conn.execute("CREATE EXTENSION IF NOT EXISTS vector")
        register_vector(conn)
        conn.execute(f"""
            CREATE TABLE IF NOT EXISTS chunks (
                id SERIAL PRIMARY KEY,
                content TEXT NOT NULL,
                embedding vector({DIMENSIONS}) NOT NULL
            )
        """)
        conn.execute("TRUNCATE chunks")   

        with conn.cursor() as cur:
            cur.executemany(
                "INSERT INTO chunks (content, embedding) VALUES (%s, %s)",
                list(zip(chunks, vectors)),
            )

def search(question: str, top_k: int = 3) -> list[tuple[int, str, float]]:
    question_vector = embed([question], EmbeddingTaskType.RETRIEVAL_QUERY)[0]

    with psycopg.connect(DATABASE_URL) as conn:
        register_vector(conn)
        return conn.execute(
            """
            SELECT id, content, embedding <=> %s::vector AS distance
            FROM chunks
            ORDER BY distance
            LIMIT %s
            """,
            (question_vector, top_k),
        ).fetchall()

def get_context(question: str) -> str:
    results = search(question)
    return "\n\n---\n\n".join(content for _, content, _ in results)

def answer(question: str, llm: ChatOpenAI) -> str:
    context = get_context(question)
    response = llm.invoke([
        ("system", SYSTEM_PROMT),
        ("human", f"<context>\n{context}\n</context>\n\nВопрос: {question}"),
    ])
    return response.content

@tool
def search_base(question: str):
    """Ищет дополнителный контекст от проекта исходя из вопроса."""
    return get_context(question)

def main() -> None:
    if "index" in sys.argv:
        index_documents()
        print("Documents indexed")
        return

    llm = ChatOpenAI(
        model=CHAT_MODEL,
        api_key=os.environ["LLM_API_KEY"],
        base_url = "https://integrate.api.nvidia.com/v1",
    )

    if "agent" in sys.argv:
        agent = create_agent(
            model=llm,
            tools=[search_base],
            system_prompt= SYSTEM_PROMT + \
                "Перед ответом ползавотелю о проекте найти доплнителный ифoрмацию через search_base"
        )

    while True:
            try:
                question = input("Введите вопрос (пустая строка для выхода): ").strip()
            except (EOFError, KeyboardInterrupt):
                print()
                break
    
            if not question:
                break
    
            if "search" in sys.argv:
                for id_, content, distance in search(question):
                    print(f"ID: {id_} | Distance: {distance:.4f}")
                    print(content)
                    print("-----------------------------")
            if "agent" in sys.argv:
                result  = agent.invoke({"messages":[
                    {"role": "user", "content": question }
                ]})

                print(result)
                print(result["messages"][-1].text)
            else:
                print(answer(question, llm))


if __name__ == "__main__":
    main()