# API RAG avec FastAPI + OpenAI + Qdrant

Cette application expose une API pour :

- créer/supprimer une base de connaissances (collection Qdrant),
- indexer des documents (`.pdf`, `.pptx`, `.txt`, `.png`, `.docx`) dans une base vectorielle,
- chatter avec la base des connaissances,
- générer un quiz JSON à partir de la base,
- générer une présentation vocale dynamique avec l'API Text-to-Speech OpenAI.

## Stack utilisée

- **FastAPI**
- **OpenAI Python SDK**
- **OpenAI Agents SDK**
- **Qdrant** (lancé via Docker)

## Prérequis

- Python 3.11+
- Docker + Docker Compose
- Une clé API OpenAI

## Installation

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Créez un fichier `.env` :

```env
OPENAI_API_KEY=sk-...
QDRANT_URL=http://localhost:6333
OPENAI_EMBEDDING_MODEL=text-embedding-3-small
OPENAI_CHAT_MODEL=gpt-4.1-mini
DEFAULT_TOP_K=5
CHUNK_SIZE=1000
CHUNK_OVERLAP=150
```

## Lancer Qdrant

```bash
docker compose up -d
```

## Lancer l'API

```bash
uvicorn app.main:app --reload --host 0.0.0.0 --port 8000
```

## Endpoints

### 1) Créer une base de connaissances

`POST /knowledge-bases`

```json
{
  "name": "cours_ai",
  "vector_size": 1536
}
```

### 2) Supprimer une base de connaissances

`DELETE /knowledge-bases/{name}`

### 3) Indexer des documents

`POST /knowledge-bases/{name}/documents`

- `multipart/form-data`
- champ `files` (fichiers multiples supportés)

### 4) Chat avec la base

`POST /knowledge-bases/{name}/chat`

```json
{
  "question": "Explique le concept de RAG",
  "top_k": 5
}
```

### 5) Générer un quiz

`POST /knowledge-bases/{name}/quiz`

```json
{
  "topic": "RAG",
  "difficulty": "medium",
  "questions_count": 5
}
```

Format attendu côté réponse :

```json
{
  "knowledge_base": "cours_ai",
  "quiz": {
    "title": "...",
    "questions": [
      {
        "question": "...",
        "options": ["A", "B", "C", "D"],
        "answer": "...",
        "explanation": "..."
      }
    ]
  }
}
```

### 6) Présentation vocale (TTS)

`GET /voice/introduction?text=Bonjour...`

- Retourne un flux `audio/mpeg` généré dynamiquement par OpenAI TTS.

## Notes

- Pour `.png`, le texte est extrait via un appel vision OpenAI.
- Le chat et le quiz utilisent le **SDK Agents** (`Agent` + `Runner`) avec un contexte récupéré depuis Qdrant.
