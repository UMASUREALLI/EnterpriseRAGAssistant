from app.rag_service import RAGService


class EmptyCollection:
    def count(self):
        return 0


def test_empty_knowledge_base_returns_upload_guidance():
    service = RAGService.__new__(RAGService)
    service.collection = EmptyCollection()

    result = service.ask("What is the leave policy?")

    assert result["sources"] == []
    assert "Upload" in result["answer"]
