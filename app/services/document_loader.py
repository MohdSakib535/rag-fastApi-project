"""Document loading and processing service"""

import io
from typing import List
from pathlib import Path
from langchain_community.document_loaders import PyPDFLoader, TextLoader, Docx2txtLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain.schema import Document
from app.core.logger import app_logger
from app.core.config import settings
from youtube_transcript_api import YouTubeTranscriptApi, TranscriptsDisabled

class DocumentLoader:
    """Service for loading and processing documents"""
    
    def __init__(self):
        self.text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=settings.document_chunk_size,
            chunk_overlap=settings.document_chunk_overlap,
            length_function=len,
        )
    
    def load_document(self, file_content: bytes, filename: str) -> List[Document]:
        """
        Load document from bytes based on file type
        
        Args:
            file_content: File content as bytes
            filename: Name of the file
            
        Returns:
            List of Document objects
        """
        file_ext = Path(filename).suffix.lower()
        
        try:
            if file_ext == ".pdf":
                return self._load_pdf(file_content, filename)
            elif file_ext == ".txt":
                return self._load_text(file_content, filename)
            elif file_ext in [".docx", ".doc"]:
                return self._load_docx(file_content, filename)
            else:
                app_logger.warning(f"Unsupported file type: {file_ext}")
                return []
        except Exception as e:
            app_logger.error(f"Error loading document {filename}: {str(e)}")
            raise
    
    def _load_pdf(self, content: bytes, filename: str) -> List[Document]:
        """Load PDF document"""
        # Save to temporary file for PyPDFLoader
        import tempfile
        with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp_file:
            tmp_file.write(content)
            tmp_path = tmp_file.name
        
        try:
            loader = PyPDFLoader(tmp_path)
            documents = loader.load()
            # Add metadata
            for doc in documents:
                doc.metadata["source"] = filename
                doc.metadata["file_type"] = "pdf"
            return documents
        finally:
            Path(tmp_path).unlink()
    
    def _load_text(self, content: bytes, filename: str) -> List[Document]:
        """Load text document"""
        text_content = content.decode("utf-8")
        # Save to temporary file for TextLoader
        import tempfile
        with tempfile.NamedTemporaryFile(mode="w", delete=False, suffix=".txt", encoding="utf-8") as tmp_file:
            tmp_file.write(text_content)
            tmp_path = tmp_file.name
        
        try:
            loader = TextLoader(tmp_path, encoding="utf-8")
            documents = loader.load()
            # Add metadata
            for doc in documents:
                doc.metadata["source"] = filename
                doc.metadata["file_type"] = "text"
            return documents
        finally:
            Path(tmp_path).unlink()
    
    def _load_docx(self, content: bytes, filename: str) -> List[Document]:
        """Load DOCX document"""
        # Save to temporary file for Docx2txtLoader
        import tempfile
        with tempfile.NamedTemporaryFile(delete=False, suffix=".docx") as tmp_file:
            tmp_file.write(content)
            tmp_path = tmp_file.name
        
        try:
            loader = Docx2txtLoader(tmp_path)
            documents = loader.load()
            # Add metadata
            for doc in documents:
                doc.metadata["source"] = filename
                doc.metadata["file_type"] = "docx"
            return documents
        finally:
            Path(tmp_path).unlink()
    
    def split_documents(self, documents: List[Document]) -> List[Document]:
        """
        Split documents into chunks
        
        Args:
            documents: List of Document objects
            
        Returns:
            List of chunked Document objects
        """
        try:
            chunks = self.text_splitter.split_documents(documents)
            print(f"Split {len(documents)} documents into {len(chunks)} chunks")
            print("######################################")
            print(chunks[0])
            print("######################################")
            print(chunks[1])
            app_logger.info(f"Split {len(documents)} documents into {len(chunks)} chunks")
            return chunks
        except Exception as e:
            app_logger.error(f"Error splitting documents: {str(e)}")
            raise



    def load_youtube_transcript(self, video_url: str) -> List[Document]:
        """
        Load YouTube video transcript
        
        Args:
            video_url: URL of the YouTube video
            
        Returns:
            List of Document objects containing the transcript
        """
        try:
            from urllib.parse import urlparse, parse_qs

            parsed = urlparse(video_url)
            video_id = video_url
            if parsed.netloc:
                if "youtu.be" in parsed.netloc:
                    video_id = parsed.path.lstrip("/")
                else:
                    query = parse_qs(parsed.query)
                    video_id = query.get("v", [video_url])[0]

            ytt = YouTubeTranscriptApi()
            transcript_list = ytt.fetch(video_id, languages=["en"])
            transcript = " ".join(chunk.text for chunk in transcript_list)

            doc = Document(
                page_content=transcript,
                metadata={
                    "source": video_url,
                    "file_type": "youtube_transcript",
                    "video_id": video_id,
                },
            )
            app_logger.info(f"Loaded transcript for video: {video_url}")
            return [doc]
        except TranscriptsDisabled:
            app_logger.warning(f"No captions available for video: {video_url}")
            return []
        except Exception as e:
            app_logger.error(f"Error loading YouTube transcript: {str(e)}")
            raise
