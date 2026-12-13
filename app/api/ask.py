from typing import Annotated
from fastapi import APIRouter, Depends
from fastapi.responses import StreamingResponse
from langchain_openai import ChatOpenAI
from langchain_core.language_models import BaseChatModel
from sqlalchemy.orm import Session

from app.ai.agent import build_agent
from app.ai.llm import get_llm
from app.ai.workflow import build_workflow
from app.db.session import get_db
from app.schemas.ask import ChatRequest, ChatResponse, AgentRequest, WorkflowResponse
from app.services.chat import answer, prepare, stream_answer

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

@router.post("/ask/stream")
def ask_stream(
    payload: ChatRequest,
    llm: Annotated[BaseChatModel, Depends(get_llm)],
    db: Annotated[Session, Depends(get_db)],
):
    prepared = prepare(db, payload.question)
    return StreamingResponse(
        stream_answer(prepared, llm),
        media_type="text/event-stream",
    )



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


@router.post("/workflow")
def ask_agent_graph(
    payload: AgentRequest,
    llm: Annotated[BaseChatModel, Depends(get_llm)],
    db: Annotated[Session, Depends(get_db)]
):
    workflow = build_workflow(db, llm)
    print(workflow.get_graph().draw_mermaid())
    result = workflow.invoke({"question": payload.question})
    return WorkflowResponse(answer=result["answer"], category=result["category"])