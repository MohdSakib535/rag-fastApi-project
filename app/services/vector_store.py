"""Vector store management service"""

import re
from typing import Callable, List, Optional, Tuple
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
            try:
                return HuggingFaceEmbeddings(model_name=settings.embedding_model)
            except ImportError as exc:
                raise ImportError(
                    "HuggingFace embeddings require optional dependencies. "
                    "Install requirements-local-embeddings.txt or set "
                    "EMBEDDING_MODEL to an OpenAI text-embedding-* model."
                ) from exc
        except Exception as e:
            app_logger.error(f"Error initializing embeddings: {str(e)}")
            raise
    
    def _initialize_vector_store(self):
        """Initialize or load existing vector store"""
        try:
            if settings.vector_store_type == "chroma":
                self.vector_store = self._create_chroma_store()
                app_logger.info("Vector store initialized")
            else:
                raise ValueError(f"Unsupported vector store type: {settings.vector_store_type}")
        except Exception as e:
            app_logger.error(f"Error initializing vector store: {str(e)}")
            # Create new vector store if it doesn't exist
            self.vector_store = self._create_chroma_store()

    def _create_chroma_store(self, collection_name: Optional[str] = None) -> Chroma:
        kwargs = {
            "persist_directory": settings.chroma_persist_directory,
            "embedding_function": self.embeddings,
        }
        if collection_name:
            kwargs["collection_name"] = collection_name
        return Chroma(**kwargs)

    def _is_dimension_mismatch_error(self, error: Exception) -> bool:
        message = str(error)
        return (
            "Embedding dimension" in message
            and "collection dimensionality" in message
        )

    def _get_collection_name(self) -> str:
        if not self.vector_store:
            self._initialize_vector_store()
        return self.vector_store._collection.name

    def _reset_collection(self, collection_name: Optional[str] = None) -> None:
        if not self.vector_store:
            self._initialize_vector_store()

        current_collection = collection_name or self._get_collection_name()
        self.vector_store._client.delete_collection(name=current_collection)
        self.vector_store = self._create_chroma_store(collection_name=current_collection)
        self.vector_store.persist()

    def _rebuild_collection_for_current_embeddings(self) -> None:
        if not self.vector_store:
            self._initialize_vector_store()

        collection_name = self._get_collection_name()
        stored_items = self.vector_store._collection.get(include=["documents", "metadatas"])
        ids = stored_items.get("ids", [])
        documents = stored_items.get("documents", [])
        metadatas = stored_items.get("metadatas", [])
        normalized_metadatas = [metadata or {} for metadata in metadatas] if metadatas else None

        app_logger.warning(
            f"Rebuilding collection '{collection_name}' for embedding model "
            f"'{settings.embedding_model}' ({len(ids)} stored chunks)"
        )

        self._reset_collection(collection_name=collection_name)

        if documents:
            self.vector_store.add_texts(
                texts=documents,
                metadatas=normalized_metadatas,
                ids=ids,
            )
            self.vector_store.persist()

        app_logger.info(
            f"Collection '{collection_name}' rebuilt successfully with current embeddings"
        )

    def _run_with_dimension_recovery(
        self,
        operation: Callable[[], object],
        action_name: str,
    ):
        try:
            return operation()
        except Exception as error:
            if not self._is_dimension_mismatch_error(error):
                raise

            mismatch = re.search(
                r"Embedding dimension (\d+) does not match collection dimensionality (\d+)",
                str(error),
            )
            if mismatch:
                active_dimension, stored_dimension = mismatch.groups()
                app_logger.warning(
                    f"Detected embedding dimension mismatch during {action_name}: "
                    f"active={active_dimension} stored={stored_dimension}"
                )
            else:
                app_logger.warning(
                    f"Detected embedding dimension mismatch during {action_name}. "
                    "Rebuilding collection."
                )

            self._rebuild_collection_for_current_embeddings()
            return operation()
    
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

            ids = self._run_with_dimension_recovery(
                lambda: self.vector_store.add_documents(documents),
                action_name="document upload",
            )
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

            results = self._run_with_dimension_recovery(
                lambda: self.vector_store.similarity_search(query, k=k),
                action_name="similarity search",
            )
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

            results = self._run_with_dimension_recovery(
                lambda: self.vector_store.similarity_search_with_score(query, k=k),
                action_name="similarity search with score",
            )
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

            collection_name = self._get_collection_name()
            cleared_count = self.get_collection_size()
            self._reset_collection(collection_name=collection_name)

            app_logger.info(
                f"Cleared {cleared_count} documents from vector store by recreating "
                f"collection '{collection_name}'"
            )
            return True
        except Exception as e:
            app_logger.error(f"Error clearing documents: {str(e)}")
            return False
