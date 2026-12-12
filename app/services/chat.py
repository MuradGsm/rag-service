from langchain_openai import ChatOpenAI
from sqlalchemy.orm import Session
from langchain_core.language_models import BaseChatModel

from app.ai.prompt import SYSTEM_PROMPT
from app.services.knowledge import get_context

NOT_FOUND = (
    "В документации я не нашёл ответа на этот вопрос. "
    "Попробуйте уточнить вопрос или обратитесь в службу поддержки."
)


def answer(db: Session, question: str, llm: BaseChatModel) -> str:
    context = get_context(db, question)
    if not context.strip():
        return NOT_FOUND

    response = llm.invoke([
        ("system", SYSTEM_PROMPT),
        ("human", f"<context>\n{context}\n</context>\n\nВопрос: {question}"),
    ])
    content = response.content
    return content if isinstance(content, str) else str(content)