"""RAG (Retrieval-Augmented Generation) service"""

from typing import List, Optional, Tuple
from langchain_openai import ChatOpenAI
from langchain_core.runnables import RunnableParallel, RunnablePassthrough, RunnableLambda
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain.schema import Document
from app.core.logger import app_logger
from app.core.config import settings
from app.services.vector_store import VectorStoreService
from app.models.schemas import QueryResponse


SYSTEM_PROMPT = """You are a helpful assistant answering questions about the user's uploaded documents.
The context below contains excerpts retrieved from those documents. Base your answer on these excerpts.

- If the user asks you to summarize, summarize the key points that are present in the excerpts.
- Do not invent facts that are not supported by the excerpts.
- If the excerpts don't fully cover the question, answer what you can from them and note that the rest isn't covered by the retrieved content.

Context:
{context}"""


def format_docs(retrieved_docs):
    """Format retrieved documents into context text"""
    context_text = "\n\n".join(doc.page_content for doc in retrieved_docs)
    return context_text


class RAGService:
    """Service for RAG pipeline using RunnableParallel pattern"""
    
    def __init__(self, vector_store_service: VectorStoreService):
        self.vector_store_service = vector_store_service
        self.llm = self._initialize_llm()
        self.retriever = self._create_retriever()
        self.chain = self._create_rag_chain()
    
    def _initialize_llm(self):
        """Initialize LLM"""
        try:
            if settings.openai_api_key:
                return ChatOpenAI(
                    model_name=settings.llm_model,
                    temperature=settings.llm_temperature,
                    max_tokens=settings.llm_max_tokens,
                    openai_api_key=settings.openai_api_key,
                )
            else:
                raise ValueError("OpenAI API key is required for LLM")
        except Exception as e:
            app_logger.error(f"Error initializing LLM: {str(e)}")
            raise
    
    def _create_retriever(self):
        """Create retriever from vector store"""
        try:
            if not self.vector_store_service.vector_store:
                return None
            return self.vector_store_service.vector_store.as_retriever(
                search_kwargs={"k": 3}
            )
        except Exception as e:
            app_logger.error(f"Error creating retriever: {str(e)}")
            return None

    def _normalize_retrieval_method(self, retrieval_method: Optional[str]) -> str:
        method = (retrieval_method or settings.retrieval_search_method or "").strip().lower()
        aliases = {
            "multi_query": "multiquery",
            "multi-query": "multiquery",
            "contextual-compression": "contextual_compression",
            "contextual compression": "contextual_compression",
        }
        return aliases.get(method, method)

    def _retrieve_documents(
        self,
        question: str,
        top_k: int,
        retrieval_method: Optional[str] = None,
    ) -> Tuple[List[Document], Optional[List[float]], dict]:
        method = self._normalize_retrieval_method(retrieval_method)

        if method in {"similarity", "similarity_with_score"}:
            documents, scores = self.vector_store_service.search_documents(
                question, k=top_k, method=method
            )
            return documents, scores, {"retrieval_type": "vector_store", "retrieval_method": method}

        if not self.vector_store_service.vector_store:
            return [], None, {"retrieval_type": "vector_store", "retrieval_method": method}

        if method == "mmr":
            retriever = self.vector_store_service.vector_store.as_retriever(
                search_type="mmr",
                search_kwargs={
                    "k": top_k,
                    "fetch_k": settings.retrieval_mmr_fetch_k,
                    "lambda_mult": settings.retrieval_mmr_lambda_mult,
                },
            )
            documents = retriever.invoke(question)
            return documents, None, {"retrieval_type": "retriever", "retrieval_method": method}

        if method == "multiquery":
            if not self.llm:
                raise ValueError("LLM is required for multiquery retriever.")
            try:
                from langchain.retrievers.multi_query import MultiQueryRetriever
            except ImportError as e:
                raise ValueError("MultiQueryRetriever is not available in this LangChain version.") from e

            base_retriever = self.vector_store_service.vector_store.as_retriever(
                search_kwargs={"k": top_k}
            )
            retriever = MultiQueryRetriever.from_llm(retriever=base_retriever, llm=self.llm)
            documents = retriever.invoke(question)
            return documents[:top_k], None, {"retrieval_type": "retriever", "retrieval_method": method}

        if method == "contextual_compression":
            if not self.llm:
                raise ValueError("LLM is required for contextual compression retriever.")
            try:
                from langchain.retrievers.contextual_compression import ContextualCompressionRetriever
                from langchain.retrievers.document_compressors import LLMChainExtractor
            except ImportError as e:
                raise ValueError(
                    "ContextualCompressionRetriever is not available in this LangChain version."
                ) from e

            base_retriever = self.vector_store_service.vector_store.as_retriever(
                search_kwargs={"k": top_k}
            )
            compressor = LLMChainExtractor.from_llm(self.llm)
            retriever = ContextualCompressionRetriever(
                base_retriever=base_retriever,
                base_compressor=compressor,
            )
            documents = retriever.invoke(question)
            return documents, None, {"retrieval_type": "retriever", "retrieval_method": method}

        raise ValueError(f"Unsupported retrieval method: {method}")
    
    def _create_rag_chain(self):
        """Create RAG chain using RunnableParallel pattern"""
        try:
            if not self.retriever or not self.llm:
                return None
            
            # Create prompt template
            prompt_template = ChatPromptTemplate.from_messages([
                ("system", SYSTEM_PROMPT),
                ("human", "{question}")
            ])

            # Create parallel chain for retrieval
            parallel_chain = RunnableParallel({
                'context': self.retriever | RunnableLambda(format_docs),
                'question': RunnablePassthrough()
            })
            
            # Create output parser
            parser = StrOutputParser()
            
            # Create main chain: parallel_chain -> prompt -> llm -> parser
            main_chain = parallel_chain | prompt_template | self.llm | parser
            
            app_logger.info("RAG chain created successfully using RunnableParallel pattern")
            return main_chain
        except Exception as e:
            app_logger.error(f"Error creating RAG chain: {str(e)}")
            return None
    
    def query(
        self,
        question: str,
        top_k: int = 3,
        retrieval_method: Optional[str] = None,
    ) -> QueryResponse:
        """
        Query the RAG system using the RunnableParallel chain
        
        Args:
            question: User question
            top_k: Number of documents to retrieve
            
        Returns:
            QueryResponse with answer and sources
        """
        try:
            method = self._normalize_retrieval_method(retrieval_method)
            if self.vector_store_service.get_collection_size() == 0:
                return QueryResponse(
                    answer="No documents available. Please upload documents first.",
                    sources=[],
                    metadata={
                        "method": "retrieval_only",
                        "num_sources": 0,
                        "retrieval_method": method,
                        "retrieval_type": "vector_store",
                        "search_method": method,
                    }
                )

            documents, scores, retrieval_meta = self._retrieve_documents(
                question, top_k, method
            )

            threshold = settings.retrieval_score_threshold
            if scores is not None and threshold is not None:
                filtered_docs = [
                    doc for doc, score in zip(documents, scores) if score <= threshold
                ]
            else:
                filtered_docs = documents

            sources = [doc.metadata.get("source", "Unknown") for doc in filtered_docs]

            if not filtered_docs:
                return QueryResponse(
                    answer="I don't know based on the provided documents.",
                    sources=[],
                    metadata={
                        "method": "retrieval_only",
                        "num_sources": 0,
                        "retrieval_method": retrieval_meta.get("retrieval_method"),
                        "retrieval_type": retrieval_meta.get("retrieval_type"),
                        "score_threshold": threshold if scores is not None else None,
                        "search_method": retrieval_meta.get("retrieval_method"),
                    }
                )

            if not self.llm:
                return QueryResponse(
                    answer="Please configure OpenAI API key to enable full RAG functionality.",
                    sources=sources,
                    metadata={
                        "method": "retrieval_only",
                        "num_sources": len(sources),
                        "retrieval_method": retrieval_meta.get("retrieval_method"),
                        "retrieval_type": retrieval_meta.get("retrieval_type"),
                        "score_threshold": threshold if scores is not None else None,
                        "search_method": retrieval_meta.get("retrieval_method"),
                    }
                )

            context = format_docs(filtered_docs)
            prompt_template = ChatPromptTemplate.from_messages([
                ("system", SYSTEM_PROMPT),
                ("human", "{question}")
            ])
            parser = StrOutputParser()
            answer = (prompt_template | self.llm | parser).invoke(
                {"context": context, "question": question}
            )

            app_logger.info(f"Generated answer for question: {question[:50]}...")

            return QueryResponse(
                answer=answer,
                sources=sources,
                metadata={
                    "method": "rag_context_only",
                    "num_sources": len(sources),
                    "retrieval_method": retrieval_meta.get("retrieval_method"),
                    "retrieval_type": retrieval_meta.get("retrieval_type"),
                    "score_threshold": threshold if scores is not None else None,
                    "search_method": retrieval_meta.get("retrieval_method"),
                }
            )
        except Exception as e:
            app_logger.error(f"Error querying RAG system: {str(e)}")
            raise
    
    def retrieve_documents(
        self,
        query: str,
        k: int = 3,
        retrieval_method: Optional[str] = None,
    ) -> List[Document]:
        """
        Retrieve relevant documents without generating answer
        
        Args:
            query: Search query
            k: Number of documents to retrieve
            retrieval_method: Retrieval strategy to use
        Returns:
            List of relevant Document objects
        """
        documents, scores, _retrieval_meta = self._retrieve_documents(
            query, k, retrieval_method
        )
        threshold = settings.retrieval_score_threshold
        if scores is not None and threshold is not None:
            filtered_docs = [
                doc for doc, score in zip(documents, scores) if score <= threshold
            ]
            return filtered_docs
        return documents
