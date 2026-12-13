import re
from langchain_text_splitters import RecursiveCharacterTextSplitter
from sqlalchemy import delete

from app.ai.embedding import EmbeddingTaskType, embed
from app.config import BASE_DIR
from app.db.models import Chunk
from app.db.session import SessionLocal
from app.repositories.chunks import add_chunks


MAX_CHARS = 1500 


def index_documents() -> None:
    paths = sorted((BASE_DIR / "data" / "docs").rglob("*.md"))
    texts = [path.read_text(encoding="utf-8") for path in paths]

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=100

    )

    chunks = []

    for text in texts:
        chunks.extend(splitter.split_text(text))
    vectors = embed(chunks, EmbeddingTaskType.RETRIEVAL_DOCUMENT)

    with SessionLocal() as db:
        db.execute(delete(Chunk))  
        add_chunks(db, chunks, vectors) 

    print(f"Проиндексировано файлов: {len(paths)}, чанков: {len(chunks)}")


if __name__ == "__main__":
    index_documents()