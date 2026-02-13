import base64
import io
import json
import uuid
from pathlib import Path

from agents import Agent, Runner
from docx import Document
from openai import OpenAI
from pypdf import PdfReader
from pptx import Presentation
from qdrant_client import QdrantClient
from qdrant_client.models import Distance, PointStruct, VectorParams

from app.config import settings


def chunk_text(text: str, chunk_size: int, overlap: int) -> list[str]:
    cleaned = " ".join(text.split())
    if not cleaned:
        return []

    chunks: list[str] = []
    start = 0
    while start < len(cleaned):
        end = min(start + chunk_size, len(cleaned))
        chunks.append(cleaned[start:end])
        if end == len(cleaned):
            break
        start = max(0, end - overlap)
    return chunks


class KnowledgeBaseService:
    def __init__(self) -> None:
        self.openai_client = OpenAI(api_key=settings.openai_api_key)
        self.qdrant = QdrantClient(url=settings.qdrant_url)

    def create_collection(self, name: str, vector_size: int = 1536) -> None:
        self.qdrant.recreate_collection(
            collection_name=name,
            vectors_config=VectorParams(size=vector_size, distance=Distance.COSINE),
        )

    def delete_collection(self, name: str) -> None:
        self.qdrant.delete_collection(name)

    def _extract_text_from_pdf(self, file_bytes: bytes) -> str:
        reader = PdfReader(io.BytesIO(file_bytes))
        return "\n".join(page.extract_text() or "" for page in reader.pages)

    def _extract_text_from_pptx(self, file_bytes: bytes) -> str:
        prs = Presentation(io.BytesIO(file_bytes))
        slides: list[str] = []
        for slide in prs.slides:
            for shape in slide.shapes:
                if hasattr(shape, "text"):
                    slides.append(shape.text)
        return "\n".join(slides)

    def _extract_text_from_docx(self, file_bytes: bytes) -> str:
        document = Document(io.BytesIO(file_bytes))
        return "\n".join(paragraph.text for paragraph in document.paragraphs)

    def _extract_text_from_png(self, file_bytes: bytes) -> str:
        encoded = base64.b64encode(file_bytes).decode("utf-8")
        response = self.openai_client.responses.create(
            model=settings.openai_chat_model,
            input=[
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "input_text",
                            "text": "Extract all readable text from this image. Return only plain text.",
                        },
                        {
                            "type": "input_image",
                            "image_url": f"data:image/png;base64,{encoded}",
                        },
                    ],
                }
            ],
        )
        return response.output_text

    def _extract_text(self, filename: str, file_bytes: bytes) -> str:
        extension = Path(filename).suffix.lower()
        if extension == ".pdf":
            return self._extract_text_from_pdf(file_bytes)
        if extension == ".pptx":
            return self._extract_text_from_pptx(file_bytes)
        if extension == ".docx":
            return self._extract_text_from_docx(file_bytes)
        if extension == ".txt":
            return file_bytes.decode("utf-8", errors="ignore")
        if extension == ".png":
            return self._extract_text_from_png(file_bytes)
        raise ValueError(f"Unsupported file format: {extension}")

    def _embed_texts(self, texts: list[str]) -> list[list[float]]:
        response = self.openai_client.embeddings.create(
            model=settings.openai_embedding_model,
            input=texts,
        )
        return [item.embedding for item in response.data]

    def index_document(self, collection_name: str, filename: str, file_bytes: bytes) -> int:
        text = self._extract_text(filename, file_bytes)
        chunks = chunk_text(text, settings.chunk_size, settings.chunk_overlap)
        if not chunks:
            return 0

        vectors = self._embed_texts(chunks)
        points = [
            PointStruct(
                id=str(uuid.uuid4()),
                vector=vectors[idx],
                payload={"text": chunk, "source": filename},
            )
            for idx, chunk in enumerate(chunks)
        ]
        self.qdrant.upsert(collection_name=collection_name, points=points, wait=True)
        return len(points)

    def _search_context(self, collection_name: str, question: str, top_k: int) -> tuple[str, list[str]]:
        embedded_question = self._embed_texts([question])[0]
        hits = self.qdrant.search(
            collection_name=collection_name,
            query_vector=embedded_question,
            limit=top_k,
        )
        contexts = [hit.payload.get("text", "") for hit in hits]
        sources = sorted({hit.payload.get("source", "unknown") for hit in hits})
        return "\n\n".join(contexts), sources

    async def answer_question(self, collection_name: str, question: str, top_k: int) -> tuple[str, list[str]]:
        context, sources = self._search_context(collection_name, question, top_k)
        agent = Agent(
            name="RAG Assistant",
            instructions=(
                "You answer questions based only on the provided context. "
                "If information is missing, explicitly say it."
            ),
            model=settings.openai_chat_model,
        )
        prompt = (
            f"Context:\n{context}\n\n"
            f"Question: {question}\n"
            "Answer in French."
        )
        result = await Runner.run(agent, prompt)
        return str(result.final_output), sources

    async def generate_quiz(self, collection_name: str, topic: str | None, difficulty: str, count: int) -> dict:
        query = topic or f"Key concepts for {collection_name}"
        context, _ = self._search_context(collection_name, query, top_k=12)
        agent = Agent(
            name="Quiz Generator",
            instructions=(
                "Generate a JSON quiz with this exact schema: "
                "{title:string, questions:[{question:string, options:[string], answer:string, explanation:string}]}. "
                "All questions must be based on context only."
            ),
            model=settings.openai_chat_model,
        )
        prompt = (
            f"Create {count} {difficulty} quiz questions in French.\n"
            f"Topic: {topic or 'general'}\n"
            f"Context:\n{context}"
        )
        result = await Runner.run(agent, prompt)
        text_output = str(result.final_output)
        try:
            return json.loads(text_output)
        except json.JSONDecodeError:
            return {"title": "Quiz", "questions": [], "raw_output": text_output}

    def generate_introduction_audio(self, intro_text: str | None) -> bytes:
        text = intro_text or (
            "Bonjour ! Je suis votre assistant IA, prêt à répondre à vos questions "
            "à partir de votre base de connaissances."
        )
        speech = self.openai_client.audio.speech.create(
            model="gpt-4o-mini-tts",
            voice="alloy",
            input=text,
        )
        return speech.read()
