from langchain.chat_models import BaseChatModel
from langchain.tools import tool
from langchain.agents import create_agent
from langgraph.checkpoint.memory import InMemorySaver

from app.db.session import SessionLocal
from app.services.chat import  get_context
from app.ai.prompt import SYSTEM_PROMPT

memory_saver = InMemorySaver()


@tool
def search_base(question: str):
    """Ишет документы векторным поиском по запросу ползователю"""
    with SessionLocal() as db:
        return get_context(db, question)


def build_agent(llm: BaseChatModel):
    return create_agent(
        model=llm,
        tools=[search_base],
        system_prompt=SYSTEM_PROMPT,
        checkpointer=memory_saver
    )