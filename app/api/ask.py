from typing import Annotated
from fastapi import APIRouter, Depends
from langchain_openai import ChatOpenAI
from langchain_core.language_models import BaseChatModel
from sqlalchemy.orm import Session

from app.ai.agent import build_agent
from app.ai.llm import get_llm
from app.db.session import get_db
from app.schemas.ask import ChatRequest, ChatResponse, AgentRequest
from app.services.chat import answer

router = APIRouter()


@router.post("/ask", response_model=ChatResponse)
def ask(
    payload: ChatRequest,
    llm: Annotated[BaseChatModel, Depends(get_llm)],
    db: Annotated[Session, Depends(get_db)]
):
    response=answer(db=db, question=payload.question, llm=llm)

    if response.needs_human_support:
        print("Зовем поддержку!")

    return response


@router.post("/agent")
def ask_agent(
    payload: AgentRequest,
    llm: Annotated[BaseChatModel, Depends(get_llm)],
):
    agent = build_agent(llm)

    results = agent.invoke(
        {"messages": [("human", payload.question)]},
        config={
            "configurable" : {
                "thread_id": payload.thread_id
            }
        }
    )

    for message in results["messages"]:
        message.pretty_print()
    return results["structured_response"]