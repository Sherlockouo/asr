from pydantic import BaseModel, ConfigDict, Field
from enum import Enum


class ContextType(str, Enum):
    email = "email"
    chat = "chat"
    doc = "doc"
    code_comment = "code_comment"
    general = "general"


class PolishRequest(BaseModel):
    text: str = Field(..., min_length=1, max_length=10000)
    context: ContextType = ContextType.general
    language: str = Field(default="auto", pattern="^(zh|en|auto)$")
    polish: bool = Field(default=True, description="Whether to apply AI polish. False = return text as-is.")


class PolishResponse(BaseModel):
    polished_text: str
    raw_text: str
    latency_ms: int


class TranscribeResponse(BaseModel):
    raw_text: str
    polished_text: str
    language: str
    stt_latency_ms: int
    polish_latency_ms: int
    total_latency_ms: int


class LearningExampleRequest(BaseModel):
    model_config = ConfigDict(protected_namespaces=())

    raw_text: str = Field(..., min_length=1, max_length=10000)
    model_text: str = Field(..., min_length=1, max_length=10000)
    final_text: str = Field(..., min_length=1, max_length=10000)
    context: ContextType = ContextType.general
    focus_app: str = Field(default="", max_length=200)
