"""Query endpoints"""

from typing import Optional
from fastapi import APIRouter, HTTPException, Depends
from app.models.schemas import QueryRequest, QueryResponse
from app.services.rag_service import RAGService
from app.services.vector_store import VectorStoreService
from app.core.logger import app_logger
from app.api.v1.dependencies import get_rag_service

router = APIRouter()


@router.post("/", response_model=QueryResponse)
async def query_documents(
    query_request: QueryRequest,
    rag_service: RAGService = Depends(get_rag_service)
):
    """
    Query documents using RAG
    
    Args:
        query_request: Query request with question and top_k
        rag_service: RAG service
        
    Returns:
        Query response with answer and sources
    """
    try:
        if not query_request.question:
            raise HTTPException(
                status_code=400,
                detail="Question cannot be empty"
            )
        
        try:
            response = rag_service.query(
                question=query_request.question,
                top_k=query_request.top_k,
                retrieval_method=query_request.retrieval_method,
            )
        except ValueError as e:
            raise HTTPException(status_code=400, detail=str(e)) from e
        
        app_logger.info(f"Query processed: {query_request.question[:50]}...")
        
        return response
    except Exception as e:
        app_logger.error(f"Error processing query: {str(e)}")
        raise HTTPException(status_code=500, detail=str(e))


@router.post("/search")
async def search_documents(
    query: str,
    top_k: int = 3,
    retrieval_method: Optional[str] = None,
    rag_service: RAGService = Depends(get_rag_service)
):
    """
    Search documents without generating answer (retrieval only)
    
    Args:
        query: Search query
        top_k: Number of documents to retrieve
        rag_service: RAG service
        
    Returns:
        List of relevant documents
    """
    try:
        if not query:
            raise HTTPException(
                status_code=400,
                detail="Query cannot be empty"
            )
        
        try:
            documents = rag_service.retrieve_documents(
                query, k=top_k, retrieval_method=retrieval_method
            )
        except ValueError as e:
            raise HTTPException(status_code=400, detail=str(e)) from e
        
        results = []
        for doc in documents:
            results.append({
                "content": doc.page_content,
                "metadata": doc.metadata,
                "source": doc.metadata.get("source", "Unknown")
            })
        
        return {
            "query": query,
            "results": results,
            "count": len(results)
        }
    except Exception as e:
        app_logger.error(f"Error searching documents: {str(e)}")
        raise HTTPException(status_code=500, detail=str(e))
