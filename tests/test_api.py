from types import SimpleNamespace

from fastapi.testclient import TestClient

from app.api import main as api_main


class FakeCollection:
    def count(self):
        return 0


class FakeIndexer:
    def __init__(self):
        self.model = object()
        self.collection = FakeCollection()

    def index_document(self, file_path, original_filename, document_id):
        assert file_path.exists()
        return {
            "filename": original_filename,
            "chunks_indexed": 1,
            "total_chunks": 1,
            "message": "Document indexed successfully.",
            "duplicate": False,
        }


class FakeRAGService:
    def __init__(self, embedding_model, collection):
        self.collection = collection
        self.llm = SimpleNamespace(client=object())

    def ask(self, question):
        return {"question": question, "answer": "Test answer", "sources": []}


def make_client(monkeypatch, tmp_path):
    monkeypatch.setattr(api_main, "UPLOAD_DIR", tmp_path)
    monkeypatch.setattr(api_main, "DocumentIndexer", FakeIndexer)
    monkeypatch.setattr(api_main, "RAGService", FakeRAGService)
    return TestClient(api_main.app)


def test_health_and_ask(monkeypatch, tmp_path):
    with make_client(monkeypatch, tmp_path) as client:
        health = client.get("/health")
        answer = client.post("/ask", json={"question": "A question"})

    assert health.status_code == 200
    assert health.json()["llm_configured"] is True
    assert answer.status_code == 200
    assert answer.json()["answer"] == "Test answer"


def test_upload_indexes_supported_document(monkeypatch, tmp_path):
    with make_client(monkeypatch, tmp_path) as client:
        response = client.post(
            "/upload",
            files={"file": ("policy.txt", b"Policy content", "text/plain")},
        )

    assert response.status_code == 200
    assert response.json()["chunks_indexed"] == 1


def test_upload_rejects_unsupported_document(monkeypatch, tmp_path):
    with make_client(monkeypatch, tmp_path) as client:
        response = client.post(
            "/upload",
            files={"file": ("malware.exe", b"not allowed", "application/octet-stream")},
        )

    assert response.status_code == 415
