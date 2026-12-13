from pydantic import BaseModel, Field


class ChatRequest(BaseModel):
    question: str


class AgentRequest(BaseModel):
    question: str
    thread_id: int

class ChatResponse(BaseModel):
    answer: str
    source_ids: list[int] = Field(
        default_factory=list, description="ID исползованных документов"
    )
    needs_human_support: bool = Field(
        default=False, description="Требуется ли помощь поддержки"
    )