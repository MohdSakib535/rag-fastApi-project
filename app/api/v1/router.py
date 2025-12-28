"""API v1 router"""

from fastapi import APIRouter
from app.api.v1.endpoints import documents, queries, health

api_router = APIRouter()

# Include endpoint routers
api_router.include_router(documents.router, prefix="/documents", tags=["documents"])
api_router.include_router(queries.router, prefix="/queries", tags=["queries"])
api_router.include_router(health.router, prefix="/health", tags=["health"])

