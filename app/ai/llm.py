from functools import cache

from langchain.chat_models import init_chat_model
from langchain_core.language_models import BaseChatModel

from app.config import settings



@cache
def get_llm() -> BaseChatModel:
    return init_chat_model(
        model=settings.chat_model,
        model_provider=settings.chat_model_provider,
        api_key=settings.llm_api_key,
        base_url=settings.chat_model_url,
        timeout=30,
        max_retries=2,
    )