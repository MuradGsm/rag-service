import json
import re
from collections.abc import Iterator
from dataclasses import dataclass

import openai
from langchain_core.exceptions import OutputParserException
from langchain_core.language_models import BaseChatModel
from sqlalchemy.orm import Session

from app.ai.prompt import SYSTEM_PROMPT
from app.schemas.ask import ChatResponse
from app.services.knowledge import get_context

NOT_FOUND = (
    "В документации я не нашёл ответа на этот вопрос. "
    "Попробуйте уточнить вопрос или обратитесь в службу поддержки."
)

ID_PATTERN = re.compile(r"\[id=(\d+)\]\n?")


def not_found() -> ChatResponse:
    return ChatResponse(
        answer=NOT_FOUND,
        found=False,
        source_ids=[],
        needs_human_support=True,
    )


def answer(db: Session, question: str, llm: BaseChatModel) -> ChatResponse:
    """Обычный (не потоковый) ответ со структурным выводом."""
    context = get_context(db, question)
    if not context.strip():
        return not_found()

    structured_llm = llm.with_structured_output(ChatResponse)
    try:
        result = structured_llm.invoke([
            ("system", SYSTEM_PROMPT),
            ("human", f"<context>\n{context}\n</context>\n\nВопрос: {question}"),
        ])
    except OutputParserException:
        return not_found()

    if result is None:
        return not_found()

    valid_ids = {int(i) for i in ID_PATTERN.findall(context)}
    result.source_ids = [i for i in result.source_ids if i in valid_ids]
    return result

@dataclass
class Prepared:
    question: str
    context: str  # без меток [id=...]
    source_ids: list[int]


def prepare(db: Session, question: str) -> Prepared:
    """Поиск в БД. Вызывать ДО начала стрима, пока сессия БД открыта."""
    raw = get_context(db, question)
    source_ids = [int(i) for i in ID_PATTERN.findall(raw)]
    return Prepared(question, ID_PATTERN.sub("", raw), source_ids)


def sse(event: dict) -> str:
    return f"data: {json.dumps(event, ensure_ascii=False)}\n\n"


def stream_answer(prepared: Prepared, llm: BaseChatModel) -> Iterator[str]:
    """Генератор SSE-событий: token..., затем done (или error)."""
    if not prepared.context.strip():
        yield sse({"type": "token", "text": NOT_FOUND})
        yield sse({
            "type": "done",
            "found": False,
            "source_ids": [],
            "needs_human_support": True,
        })
        return

    messages = [
        ("system", SYSTEM_PROMPT),
        (
            "human",
            f"<context>\n{prepared.context}\n</context>\n\n"
            f"Вопрос: {prepared.question}",
        ),
    ]
    try:
        for chunk in llm.stream(messages):
            if isinstance(chunk.content, str) and chunk.content:
                yield sse({"type": "token", "text": chunk.content})
    except openai.OpenAIError:
        yield sse({"type": "error", "message": "Не удалось получить ответ, попробуйте позже"})
        return

    yield sse({
        "type": "done",
        "found": True,
        "source_ids": prepared.source_ids,
        "needs_human_support": False,
    })