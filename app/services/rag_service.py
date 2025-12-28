"""RAG (Retrieval-Augmented Generation) service"""

from typing import List, Optional
from langchain_openai import ChatOpenAI
from langchain_core.runnables import RunnableParallel, RunnablePassthrough, RunnableLambda
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain.schema import Document
from app.core.logger import app_logger
from app.core.config import settings
from app.services.vector_store import VectorStoreService
from app.models.schemas import QueryResponse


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
    
    def _create_rag_chain(self):
        """Create RAG chain using RunnableParallel pattern"""
        try:
            if not self.retriever or not self.llm:
                return None
            
            # Create prompt template
            prompt_template = ChatPromptTemplate.from_messages([
                ("system", """You are a helpful assistant. Use the following context to answer the question.
If you don't know the answer based on the context, just say that you don't know, don't try to make up an answer.

Context: {context}"""),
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
    
    def query(self, question: str, top_k: int = 3) -> QueryResponse:
        """
        Query the RAG system using the RunnableParallel chain
        
        Args:
            question: User question
            top_k: Number of documents to retrieve
            
        Returns:
            QueryResponse with answer and sources
        """
        try:
            # Update retriever k if different - recreate retriever with new k
            if self.vector_store_service.vector_store:
                self.retriever = self.vector_store_service.vector_store.as_retriever(
                    search_kwargs={"k": top_k}
                )
                # Recreate chain with updated retriever
                self.chain = self._create_rag_chain()
            
            if not self.chain:
                # Fallback to simple retrieval if chain not available
                documents = self.vector_store_service.similarity_search(question, k=top_k)
                sources = [doc.metadata.get("source", "Unknown") for doc in documents]
                answer = "Please configure OpenAI API key to enable full RAG functionality."
                
                return QueryResponse(
                    answer=answer,
                    sources=sources,
                    metadata={"method": "retrieval_only"}
                )
            
            # Invoke the chain
            answer = self.chain.invoke(question)
            
            # Get source documents for metadata
            documents = self.vector_store_service.similarity_search(question, k=top_k)
            sources = [doc.metadata.get("source", "Unknown") for doc in documents]
            
            app_logger.info(f"Generated answer for question: {question[:50]}...")
            
            return QueryResponse(
                answer=answer,
                sources=sources,
                metadata={
                    "method": "rag_runnable_parallel",
                    "num_sources": len(sources),
                    "retrieval_method": "vector_store"
                }
            )
        except Exception as e:
            app_logger.error(f"Error querying RAG system: {str(e)}")
            raise
    
    def retrieve_documents(self, query: str, k: int = 3) -> List[Document]:
        """
        Retrieve relevant documents without generating answer
        
        Args:
            query: Search query
            k: Number of documents to retrieve
            
        Returns:
            List of relevant Document objects
        """
        return self.vector_store_service.similarity_search(query, k=k)
