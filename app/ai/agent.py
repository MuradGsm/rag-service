from langchain.agents import create_agent
from langchain.agents.structured_output import ToolStrategy
from langchain.tools import ToolRuntime, tool
from langchain_core.language_models import BaseChatModel
from langgraph.checkpoint.memory import InMemorySaver

from app.ai.prompt import AGENT_SYSTEM_PROMPT
from app.db.session import SessionLocal
from app.repositories.support_tickets import save_ticket
from app.schemas.ask import AgentResponse
from app.services.knowledge import get_context

memory_saver = InMemorySaver()

BILLING_ID = "demo-billing-1"


@tool
def get_subscription() -> dict:
    """Возвращает текущую подписку пользователя: тариф, статус и billing_id.

    Вызывай, когда вопрос касается тарифа, статуса подписки или оплаты.
    """
    return {"plan": "Pro", "status": "active", "billing_id": BILLING_ID}


@tool
def get_payment_history(billing_id: str) -> list[dict] | str:
    """Возвращает историю платежей по billing_id.

    Args:
        billing_id: идентификатор биллинга из get_subscription.
    """
    if billing_id != BILLING_ID:
        return "Аккаунт не найден"
    return [
        {"date": "2026-11-15", "amount": 1490, "currency": "RUB", "status": "paid"},
        {"date": "2026-10-16", "amount": 1590, "currency": "RUB", "status": "paid"},
    ]


@tool
def search_base(question: str) -> str:
    """Ищет фрагменты документации сервиса по смыслу запроса.

    Используй для вопросов о функциях, настройках, ролях, API-ключах
    и интеграциях.

    Args:
        question: вопрос пользователя своими словами.
    """
    with SessionLocal() as db:
        context = get_context(db, question)
    return context or "В документации ничего не найдено"


@tool
def create_support_ticket(description: str, runtime: ToolRuntime) -> dict:
    """Создаёт обращение в службу поддержки.

    Используй, только если ответа нет в документации или пользователь
    сообщает о проблеме, которую документация не покрывает.

    Args:
        description: краткое описание проблемы пользователя.
    """
    thread_id = runtime.config["configurable"]["thread_id"]

    with SessionLocal.begin() as db:
        ticket_id = save_ticket(db, thread_id, description)

    return {"ticket_id": ticket_id}


def build_agent(llm: BaseChatModel):
    return create_agent(
        model=llm,
        tools=[search_base, get_payment_history, get_subscription, create_support_ticket],
        system_prompt=AGENT_SYSTEM_PROMPT,
        checkpointer=memory_saver,
        response_format=ToolStrategy(AgentResponse),
    )