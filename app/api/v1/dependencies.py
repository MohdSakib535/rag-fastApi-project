"""API dependencies for dependency injection"""

from functools import lru_cache
from app.services.document_loader import DocumentLoader
from app.services.vector_store import VectorStoreService
from app.services.rag_service import RAGService


@lru_cache()
def get_document_loader() -> DocumentLoader:
    """Get document loader instance"""
    return DocumentLoader()


@lru_cache()
def get_vector_store() -> VectorStoreService:
    """Get vector store service instance"""
    return VectorStoreService()


@lru_cache()
def get_rag_service() -> RAGService:
    """Get RAG service instance"""
    vector_store = get_vector_store()
    return RAGService(vector_store)

