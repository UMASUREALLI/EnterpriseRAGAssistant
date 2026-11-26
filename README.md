# Enterprise RAG Assistant

A deployable Retrieval-Augmented Generation application for uploading PDF,
TXT, and DOCX documents and asking grounded questions about them. The stack is
FastAPI, ChromaDB, Sentence Transformers, Groq, React, Nginx, and Docker
Compose.

## Deploy with Docker Compose

Requirements: Docker Engine/Desktop with Docker Compose and a Groq API key.

1. Create the environment file:

   ```powershell
   Copy-Item .env.example .env
   ```

2. Replace `replace_with_your_groq_api_key` in `.env` with your key.

3. Build and start the deployment:

   ```powershell
   docker compose up --build -d
   ```

4. Verify it:

   ```powershell
   docker compose ps
   docker compose logs --tail=100 backend
   ```

Open the application at <http://localhost:8080>. The API health endpoint is
<http://localhost:8000/health>, and interactive API documentation is at
<http://localhost:8000/docs>.

The first image build downloads and caches the embedding and reranking models,
so it takes longer than subsequent builds. Uploaded files and the Chroma index
persist in the local `data` directory.

When a user asks a question, the most relevant document excerpts are sent to
the configured Groq model to generate the answer. Do not upload material that
your organization has not approved for processing by that service.

To stop the services without deleting persisted data:

```powershell
docker compose down
```

## Configuration

| Variable | Required | Default | Purpose |
| --- | --- | --- | --- |
| `GROQ_API_KEY` | Yes | None | Authenticates answer-generation requests |
| `GROQ_MODEL` | No | `openai/gpt-oss-20b` | Groq model used for answers |
| `APP_PORT` | No | `8080` | Frontend host port |
| `API_PORT` | No | `8000` | Backend host port |

For an internet-facing server, place TLS in front of the frontend, restrict or
remove public access to the backend port, protect document uploads with
authentication, and back up the `data` directory.

## Local development

Backend:

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements-dev.txt
uvicorn app.api.main:app --reload
```

Frontend (in a second terminal):

```powershell
Set-Location frontend
npm ci
npm run dev
```

Vite proxies `/api` requests to the backend during development. Run checks with:

```powershell
python -m pytest -q
Set-Location frontend
npm run lint
npm run build
```
