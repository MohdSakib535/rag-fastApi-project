"""Health check endpoints"""

from fastapi import APIRouter
from app.services.vector_store import VectorStoreService

router = APIRouter()


@router.get("/")
async def health_check():
    """Health check endpoint"""
    return {
        "status": "healthy",
        "service": "rag-api"
    }


@router.get("/detailed")
async def detailed_health_check():
    """Detailed health check with service status"""
    try:
        vector_store = VectorStoreService()
        collection_size = vector_store.get_collection_size()
        
        return {
            "status": "healthy",
            "services": {
                "vector_store": {
                    "status": "operational",
                    "documents_count": collection_size
                },
                "api": {
                    "status": "operational"
                }
            }
        }
    except Exception as e:
        return {
            "status": "degraded",
            "error": str(e)
        }

