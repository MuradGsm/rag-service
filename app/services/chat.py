import re
from langchain_openai import ChatOpenAI
from sqlalchemy.orm import Session
from langchain_core.language_models import BaseChatModel
from langchain_core.exceptions import OutputParserException

from app.ai.prompt import SYSTEM_PROMPT
from app.schemas.ask import ChatResponse
from app.services.knowledge import get_context

NOT_FOUND = (
    "В документации я не нашёл ответа на этот вопрос. "
    "Попробуйте уточнить вопрос или обратитесь в службу поддержки."
)

def not_found() -> ChatResponse:
    return ChatResponse(
        answer=NOT_FOUND,   
        found=False,
        source_ids=[],
        needs_human_support=True,
    )

def answer(db: Session, question: str, llm: BaseChatModel) -> ChatResponse:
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

    # оставляем только id, которые реально были в контексте
    valid_ids = {int(i) for i in re.findall(r"\[id=(\d+)\]", context)}
    result.source_ids = [i for i in result.source_ids if i in valid_ids]
    return result