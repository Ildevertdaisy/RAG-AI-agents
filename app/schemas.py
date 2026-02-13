from typing import Literal
from pydantic import BaseModel, Field


class CreateKnowledgeBaseRequest(BaseModel):
    name: str = Field(..., min_length=3, max_length=64)
    vector_size: int = 1536


class ChatRequest(BaseModel):
    question: str = Field(..., min_length=2)
    top_k: int | None = Field(default=None, ge=1, le=20)


class QuizRequest(BaseModel):
    topic: str | None = None
    difficulty: Literal["easy", "medium", "hard"] = "medium"
    questions_count: int = Field(default=5, ge=1, le=20)


class QuizResponse(BaseModel):
    knowledge_base: str
    quiz: dict


class ChatResponse(BaseModel):
    knowledge_base: str
    answer: str
    sources: list[str]
