"""Vector store management service"""

from typing import List, Optional, Tuple
from langchain_community.vectorstores import Chroma
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_openai import OpenAIEmbeddings
from langchain.schema import Document
from app.core.logger import app_logger
from app.core.config import settings


class VectorStoreService:
    """Service for managing vector store"""
    
    def __init__(self):
        self.embeddings = self._initialize_embeddings()
        self.vector_store: Optional[Chroma] = None
        self._initialize_vector_store()
    
    def _initialize_embeddings(self):
        """Initialize embedding model"""
        try:
            use_openai = (
                bool(settings.openai_api_key)
                and settings.embedding_model.startswith("text-embedding-")
            )
            if use_openai:
                app_logger.info("Using OpenAI embeddings")
                return OpenAIEmbeddings(
                    openai_api_key=settings.openai_api_key,
                    model=settings.embedding_model,
                )

            app_logger.info("Using HuggingFace embeddings")
            return HuggingFaceEmbeddings(model_name=settings.embedding_model)
        except Exception as e:
            app_logger.error(f"Error initializing embeddings: {str(e)}")
            raise
    
    def _initialize_vector_store(self):
        """Initialize or load existing vector store"""
        try:
            if settings.vector_store_type == "chroma":
                self.vector_store = Chroma(
                    persist_directory=settings.chroma_persist_directory,
                    embedding_function=self.embeddings,
                )
                app_logger.info("Vector store initialized")
            else:
                raise ValueError(f"Unsupported vector store type: {settings.vector_store_type}")
        except Exception as e:
            app_logger.error(f"Error initializing vector store: {str(e)}")
            # Create new vector store if it doesn't exist
            self.vector_store = Chroma(
                persist_directory=settings.chroma_persist_directory,
                embedding_function=self.embeddings,
            )
    
    def add_documents(self, documents: List[Document]) -> List[str]:
        """
        Add documents to vector store
        
        Args:
            documents: List of Document objects
            
        Returns:
            List of document IDs
        """
        try:
            if not self.vector_store:
                self._initialize_vector_store()
            
            ids = self.vector_store.add_documents(documents)
            self.vector_store.persist()
            app_logger.info(f"Added {len(documents)} documents to vector store")
            return ids
        except Exception as e:
            app_logger.error(f"Error adding documents: {str(e)}")
            raise
    
    def similarity_search(self, query: str, k: int = 3) -> List[Document]:
        """
        Search for similar documents
        
        Args:
            query: Search query
            k: Number of documents to retrieve
            
        Returns:
            List of similar Document objects
        """
        try:
            if not self.vector_store:
                self._initialize_vector_store()

            if self.get_collection_size() == 0:
                app_logger.info("Vector store is empty; skipping similarity search")
                return []
            
            results = self.vector_store.similarity_search(query, k=k)
            app_logger.info(f"Retrieved {len(results)} documents for query")
            return results
        except Exception as e:
            app_logger.error(f"Error searching vector store: {str(e)}")
            raise
    
    def similarity_search_with_score(self, query: str, k: int = 3) -> List[tuple]:
        """
        Search for similar documents with scores
        
        Args:
            query: Search query
            k: Number of documents to retrieve
            
        Returns:
            List of tuples (Document, score)
        """
        try:
            if not self.vector_store:
                self._initialize_vector_store()

            if self.get_collection_size() == 0:
                app_logger.info("Vector store is empty; skipping similarity search with score")
                return []
            
            results = self.vector_store.similarity_search_with_score(query, k=k)
            app_logger.info(f"Retrieved {len(results)} documents with scores for query")
            return results
        except Exception as e:
            app_logger.error(f"Error searching vector store: {str(e)}")
            raise

    def search_documents(
        self, query: str, k: int = 3, method: str = "similarity_with_score"
    ) -> Tuple[List[Document], Optional[List[float]]]:
        """
        Search documents using the specified method.

        Returns (documents, scores). Scores may be None if the method doesn't provide them.
        """
        if not self.vector_store:
            self._initialize_vector_store()

        if self.get_collection_size() == 0:
            app_logger.info("Vector store is empty; skipping search")
            return [], None

        if method == "similarity_with_score":
            results = self.similarity_search_with_score(query, k=k)
            documents = [doc for doc, _score in results]
            scores = [score for _doc, score in results]
            return documents, scores
        if method == "similarity":
            documents = self.similarity_search(query, k=k)
            return documents, None

        raise ValueError(f"Unsupported retrieval method: {method}")
    
    def get_collection_size(self) -> int:
        """Get the number of documents in the vector store"""
        try:
            if not self.vector_store:
                return 0
            return self.vector_store._collection.count()
        except Exception as e:
            app_logger.error(f"Error getting collection size: {str(e)}")
            return 0
    
    def clear_all_documents(self) -> bool:
        """
        Clear all documents from the vector store
        
        Returns:
            True if successful, False otherwise
        """
        try:
            if not self.vector_store:
                app_logger.warning("Vector store not initialized, nothing to clear")
                return False
            
            # Get all document IDs
            collection = self.vector_store._collection
            all_ids = collection.get()["ids"]
            
            if not all_ids:
                app_logger.info("No documents to clear")
                return True
            
            # Delete all documents
            collection.delete(ids=all_ids)
            
            # Persist the changes
            self.vector_store.persist()
            
            app_logger.info(f"Cleared {len(all_ids)} documents from vector store")
            return True
        except Exception as e:
            app_logger.error(f"Error clearing documents: {str(e)}")
            return False
