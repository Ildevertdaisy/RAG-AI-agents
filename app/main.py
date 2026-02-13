from fastapi import FastAPI, File, HTTPException, Query, UploadFile
from fastapi.responses import JSONResponse, Response

from app.config import settings
from app.schemas import (
    ChatRequest,
    ChatResponse,
    CreateKnowledgeBaseRequest,
    QuizRequest,
    QuizResponse,
)
from app.services import KnowledgeBaseService

app = FastAPI(title="RAG Knowledge API", version="1.0.0")
service = KnowledgeBaseService()


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@app.post("/knowledge-bases")
def create_knowledge_base(payload: CreateKnowledgeBaseRequest) -> dict[str, str]:
    service.create_collection(payload.name, payload.vector_size)
    return {"message": f"Knowledge base '{payload.name}' created."}


@app.delete("/knowledge-bases/{name}")
def delete_knowledge_base(name: str) -> dict[str, str]:
    service.delete_collection(name)
    return {"message": f"Knowledge base '{name}' deleted."}


@app.post("/knowledge-bases/{name}/documents")
async def index_documents(name: str, files: list[UploadFile] = File(...)) -> JSONResponse:
    indexed: list[dict[str, int | str]] = []
    for file in files:
        data = await file.read()
        try:
            chunks = service.index_document(name, file.filename or "unknown", data)
            indexed.append({"file": file.filename or "unknown", "chunks_indexed": chunks})
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
    return JSONResponse(content={"knowledge_base": name, "indexed": indexed})


@app.post("/knowledge-bases/{name}/chat", response_model=ChatResponse)
async def chat_with_knowledge_base(name: str, payload: ChatRequest) -> ChatResponse:
    top_k = payload.top_k or settings.default_top_k
    answer, sources = await service.answer_question(name, payload.question, top_k)
    return ChatResponse(knowledge_base=name, answer=answer, sources=sources)


@app.post("/knowledge-bases/{name}/quiz", response_model=QuizResponse)
async def generate_quiz(name: str, payload: QuizRequest) -> QuizResponse:
    quiz = await service.generate_quiz(name, payload.topic, payload.difficulty, payload.questions_count)
    return QuizResponse(knowledge_base=name, quiz=quiz)


@app.get("/voice/introduction")
def voice_introduction(text: str | None = Query(default=None)) -> Response:
    audio_bytes = service.generate_introduction_audio(text)
    return Response(content=audio_bytes, media_type="audio/mpeg")
