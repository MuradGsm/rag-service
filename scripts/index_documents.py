import re

from sqlalchemy import delete

from app.ai.embedding import EmbeddingTaskType, embed
from app.config import BASE_DIR
from app.db.models import Chunk
from app.db.session import SessionLocal
from app.repositories.chunks import add_chunks

MAX_CHARS = 1500 


def split_markdown(text: str) -> list[str]:
    """Режет markdown по заголовкам, длинные разделы делит по абзацам."""
    chunks: list[str] = []
    for section in re.split(r"(?m)^(?=#{1,3} )", text):
        section = section.strip()
        if not section:
            continue
        current = ""
        for paragraph in section.split("\n\n"):
            if current and len(current) + len(paragraph) + 2 > MAX_CHARS:
                chunks.append(current)
                current = paragraph
            else:
                current = f"{current}\n\n{paragraph}" if current else paragraph
        if current:
            chunks.append(current)
    return chunks


def index_documents() -> None:
    paths = sorted((BASE_DIR / "data" / "docs").rglob("*.md"))
    texts: list[str] = []
    for path in paths:
        texts.extend(split_markdown(path.read_text(encoding="utf-8")))

    if not texts:
        print("Нет документов для индексации в data/docs")
        return

    vectors = embed(texts, EmbeddingTaskType.RETRIEVAL_DOCUMENT)

    with SessionLocal() as db:
        db.execute(delete(Chunk))  
        add_chunks(db, texts, vectors) 

    print(f"Проиндексировано файлов: {len(paths)}, чанков: {len(texts)}")


if __name__ == "__main__":
    index_documents()