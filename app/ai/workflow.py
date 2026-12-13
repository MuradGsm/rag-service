import json
from typing import Literal, NotRequired, TypedDict

from langchain_core.exceptions import OutputParserException
from langchain_core.language_models import BaseChatModel
from langgraph.graph import END, START, StateGraph
from langgraph.graph.state import CompiledStateGraph
from pydantic import BaseModel, Field
from sqlalchemy.orm import Session

from app.ai.prompt import ANSWER_AGENT_PROMPT, CLASSIFY_PROMPT, NO_ANSWER
from app.services.billing import read_payment_history, read_subscription
from app.services.knowledge import get_context

Category = Literal["knowledge", "billing"]


class WorkflowState(TypedDict):
    question: str
    category: NotRequired[Category]
    context: NotRequired[str | dict]
    answer: NotRequired[str]


class RequestCategory(BaseModel):
    category: Category = Field(
        description="knowledge — вопрос о функциях сервиса; "
        "billing — вопрос о тарифе, подписке или платежах"
    )


def build_workflow(db: Session, llm: BaseChatModel) -> CompiledStateGraph:
    classifier_llm = llm.with_structured_output(RequestCategory)

    def classifier(state: WorkflowState) -> dict:
        try:
            result = classifier_llm.invoke([
                ("system", CLASSIFY_PROMPT),
                ("human", state["question"]),
            ])
        except OutputParserException:
            result = None
        # если классификация не удалась, идём в базу знаний
        return {"category": result.category if result else "knowledge"}

    def search_knowledge(state: WorkflowState) -> dict:
        return {"context": get_context(db, state["question"])}

    def get_billing_info(state: WorkflowState) -> dict:
        subscription = read_subscription()
        billing_id = subscription.pop("billing_id")
        payments = read_payment_history(billing_id)
        return {"context": {"subscription": subscription, "payments": payments}}

    def generate_answer(state: WorkflowState) -> dict:
        context = state.get("context")
        if not context:
            return {"answer": NO_ANSWER}

        context_text = (
            context
            if isinstance(context, str)
            else json.dumps(context, ensure_ascii=False)
        )
        question = state["question"]
        result = llm.invoke([
            ("system", ANSWER_AGENT_PROMPT),
            ("human", f"<context>\n{context_text}\n</context>\n\nВопрос: {question}"),
        ])
        content = result.content
        return {"answer": content if isinstance(content, str) else str(content)}

    graph = StateGraph(WorkflowState)
    graph.add_node("classifier", classifier)
    graph.add_node("search_knowledge", search_knowledge)
    graph.add_node("get_billing_info", get_billing_info)
    graph.add_node("generate_answer", generate_answer)

    graph.add_edge(START, "classifier")
    graph.add_conditional_edges(
        "classifier",
        lambda state: state["category"],
        {"knowledge": "search_knowledge", "billing": "get_billing_info"},
    )
    graph.add_edge("search_knowledge", "generate_answer")
    graph.add_edge("get_billing_info", "generate_answer")
    graph.add_edge("generate_answer", END)
    return graph.compile()


# Использование:
# answer = build_workflow(db, llm).invoke({"question": q})["answer"]