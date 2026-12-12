from enum import StrEnum

from openai import OpenAI

from app.config import settings


BATCH_SIZE = 32

client = OpenAI(
    api_key=settings.embed_model_key,
    base_url=settings.embedding_model_url,
)


class EmbeddingTaskType(StrEnum):
    RETRIEVAL_DOCUMENT = "passage"  
    RETRIEVAL_QUERY = "query" 


def embed(texts: list[str], task_type: EmbeddingTaskType) -> list[list[float]]:
    if not texts:
        return []

    dimensions = getattr(settings, "embbeding_demension", None)

    vectors: list[list[float]] = []
    for i in range(0, len(texts), BATCH_SIZE):
        batch = texts[i : i + BATCH_SIZE]
        kwargs = {}
        if dimensions:
            # не все модели NVIDIA NIM поддерживают dimensions
            kwargs["dimensions"] = dimensions
        response = client.embeddings.create(
            model=settings.embedding_model,
            input=batch,
            extra_body={"input_type": task_type.value, "truncate": "END"},
            **kwargs,
        )
        vectors.extend(item.embedding for item in response.data)
    return vectors