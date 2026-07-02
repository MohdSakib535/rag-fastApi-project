"""Document management endpoints"""

from fastapi import APIRouter, UploadFile, File, HTTPException, Depends, Query
from fastapi.responses import JSONResponse
from typing import List
from app.services.document_loader import DocumentLoader
from app.services.vector_store import VectorStoreService
from app.core.logger import app_logger
from app.models.schemas import DocumentMetadata
from app.api.v1.dependencies import get_document_loader, get_vector_store

router = APIRouter()


@router.post("/upload")
async def upload_document(
    file: UploadFile = File(...),
    document_loader: DocumentLoader = Depends(get_document_loader),
    vector_store: VectorStoreService = Depends(get_vector_store)
):
    """
    Upload and process a document
    
    Args:
        file: Uploaded file
        document_loader: Document loader service
        vector_store: Vector store service
        
    Returns:
        Processing result with document count
    """
    try:
        # Read file content
        file_content = await file.read()
        
        # Load document
        documents = document_loader.load_document(file_content, file.filename)
        
        if not documents:
            raise HTTPException(
                status_code=400,
                detail=f"Failed to load document: {file.filename}"
            )
        
        # Split documents
        chunks = document_loader.split_documents(documents)
        
        # Add to vector store
        ids = vector_store.add_documents(chunks)
        
        app_logger.info(
            f"Successfully processed {file.filename}: "
            f"{len(documents)} pages -> {len(chunks)} chunks"
        )
        
        return {
            "message": "Document processed successfully",
            "filename": file.filename,
            "pages": len(documents),
            "chunks": len(chunks),
            "document_ids": ids
        }
    except Exception as e:
        app_logger.error(f"Error processing document: {str(e)}")
        raise HTTPException(status_code=500, detail=str(e))


@router.post("/upload/youtube")
async def upload_youtube_transcript(
    video_url: str = Query(..., description="YouTube video URL"),
    document_loader: DocumentLoader = Depends(get_document_loader),
    vector_store: VectorStoreService = Depends(get_vector_store)
):
    """
    Upload and process a YouTube video transcript
    
    Args:
        video_url: YouTube video URL (query parameter)
        document_loader: Document loader service
        vector_store: Vector store service
        
    Returns:
        Processing result
    """
    try:
        if not video_url:
            raise HTTPException(status_code=400, detail="video_url is required")

        # Load YouTube transcript
        try:
            documents = document_loader.load_youtube_transcript(video_url)
        except ValueError as e:
            # YouTube blocked the request (IP ban / rate limit) — actionable message
            raise HTTPException(status_code=502, detail=str(e)) from e
        
        if not documents:
            raise HTTPException(
                status_code=400,
                detail=f"No transcript available for video: {video_url}"
            )
        
        # Split documents
        chunks = document_loader.split_documents(documents)
        
        # Add to vector store
        ids = vector_store.add_documents(chunks)
        
        app_logger.info(
            f"Successfully processed YouTube video {video_url}: "
            f"{len(chunks)} chunks"
        )
        
        return {
            "message": "YouTube transcript processed successfully",
            "video_url": video_url,
            "chunks": len(chunks),
            "document_ids": ids
        }
    except Exception as e:
        app_logger.error(f"Error processing YouTube transcript: {str(e)}")
        raise HTTPException(status_code=500, detail=str(e))


@router.get("/list")
async def list_documents(
    vector_store: VectorStoreService = Depends(get_vector_store)
):
    """
    Get list of documents in the vector store
    
    Args:
        vector_store: Vector store service
        
    Returns:
        Document count and metadata
    """
    try:
        collection_size = vector_store.get_collection_size()
        
        return {
            "total_documents": collection_size,
            "message": "Document list retrieved successfully"
        }
    except Exception as e:
        app_logger.error(f"Error listing documents: {str(e)}")
        raise HTTPException(status_code=500, detail=str(e))


@router.delete("/clear")
async def clear_documents(
    vector_store: VectorStoreService = Depends(get_vector_store)
):
    """
    Clear all documents from the vector store
    
    Args:
        vector_store: Vector store service
        
    Returns:
        Confirmation message with number of documents cleared
    """
    try:
        # Get count before clearing
        count_before = vector_store.get_collection_size()
        
        # Clear all documents
        success = vector_store.clear_all_documents()
        
        if not success:
            raise HTTPException(
                status_code=500,
                detail="Failed to clear documents from vector store"
            )
        
        app_logger.info(f"Cleared {count_before} documents from vector store")
        
        return {
            "message": "All documents cleared successfully from vector store",
            "documents_cleared": count_before,
            "status": "success"
        }
    except Exception as e:
        app_logger.error(f"Error clearing documents: {str(e)}")
        raise HTTPException(status_code=500, detail=str(e))

