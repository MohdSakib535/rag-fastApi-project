"""Streamlit frontend that consumes the backend API"""

import streamlit as st
import requests
from typing import Optional, Dict, Any
from frontend.ui.components import (
    render_header,
    render_sidebar,
    render_document_upload,
    render_youtube_upload,
    render_youtube_query,
    render_query_section,
    render_query_response,
    render_status_message
)
from frontend.config import API_BASE_URL

# Configure Streamlit page with enhanced settings
st.set_page_config(
    page_title="RAG Application",
    page_icon="🤖",
    layout="wide",
    initial_sidebar_state="expanded",
    menu_items={
        'Get Help': None,
        'Report a bug': None,
        'About': "# RAG Application\nRetrieval-Augmented Generation with LangChain"
    }
)


def check_api_health() -> bool:
    """Check if backend API is available"""
    try:
        response = requests.get(f"{API_BASE_URL}/health", timeout=5)
        return response.status_code == 200
    except Exception:
        return False


def upload_document_api(file_content: bytes, filename: str) -> Dict[str, Any]:
    """Upload document via API"""
    files = {"file": (filename, file_content)}
    response = requests.post(
        f"{API_BASE_URL}/api/v1/documents/upload",
        files=files,
        timeout=60
    )
    response.raise_for_status()
    return response.json()


def upload_youtube_api(video_url: str) -> Dict[str, Any]:
    """Upload YouTube transcript via API"""
    response = requests.post(
        f"{API_BASE_URL}/api/v1/documents/upload/youtube",
        params={"video_url": video_url},
        timeout=60
    )
    response.raise_for_status()
    return response.json()


def query_api(question: str, top_k: int = 3) -> Dict[str, Any]:
    """Query documents via API"""
    payload = {
        "question": question,
        "top_k": top_k
    }
    response = requests.post(
        f"{API_BASE_URL}/api/v1/queries/",
        json=payload,
        timeout=60
    )
    response.raise_for_status()
    return response.json()


def get_document_count() -> int:
    """Get document count from API"""
    try:
        response = requests.get(
            f"{API_BASE_URL}/api/v1/documents/list",
            timeout=5
        )
        response.raise_for_status()
        data = response.json()
        return data.get("total_documents", 0)
    except Exception:
        return 0


def clear_documents_api() -> Dict[str, Any]:
    """Clear all documents from vector store via API"""
    response = requests.delete(
        f"{API_BASE_URL}/api/v1/documents/clear",
        timeout=30
    )
    response.raise_for_status()
    return response.json()


def main():
    """Main application function"""
    # Render UI
    render_header()
    
    # Check API health
    if not check_api_health():
        st.error(
            f"⚠️ Backend API is not available at {API_BASE_URL}. "
            "Please ensure the backend server is running."
        )
        st.stop()
    
    # Get document count
    if "collection_size" not in st.session_state:
        st.session_state.collection_size = get_document_count()
    
    # Render sidebar
    render_sidebar(clear_callback=clear_documents_api)
    
    # Main content area with separate tabs
    tab1, tab2 = st.tabs(["📄 Documents", "🎥 YouTube"])
    
    # Documents Tab
    with tab1:
        st.header("Document Management")
        
        # Document upload section
        uploaded_files = render_document_upload()
        
        if uploaded_files:
            col1, col2 = st.columns([3, 1])
            with col1:
                process_btn = st.button(
                    "📤 Process Documents", 
                    type="primary", 
                    key="process_docs_btn",
                    use_container_width=True
                )
            with col2:
                if st.button("📊 View Status", use_container_width=True):
                    st.info(f"📁 {len(uploaded_files)} file(s) ready to process")
            
            if process_btn:
                progress_bar = st.progress(0)
                status_text = st.empty()
                
                try:
                    total_chunks = 0
                    total_files = len(uploaded_files)
                    
                    for idx, uploaded_file in enumerate(uploaded_files):
                        status_text.text(f"Processing {uploaded_file.name}... ({idx + 1}/{total_files})")
                        progress_bar.progress((idx + 1) / total_files)
                        
                        file_content = uploaded_file.read()
                        result = upload_document_api(file_content, uploaded_file.name)
                        total_chunks += result.get("chunks", 0)
                    
                    # Update collection size
                    st.session_state.collection_size = get_document_count()
                    
                    progress_bar.progress(1.0)
                    status_text.empty()
                    
                    render_status_message(
                        f"✅ Successfully processed {len(uploaded_files)} file(s) "
                        f"into {total_chunks} chunks and stored in ChromaDB vector database!",
                        "success"
                    )
                    
                    # Show summary
                    col1, col2, col3 = st.columns(3)
                    with col1:
                        st.metric("Files Processed", len(uploaded_files))
                    with col2:
                        st.metric("Total Chunks", total_chunks)
                    with col3:
                        st.metric("Total in DB", st.session_state.collection_size)
                    
                    st.balloons()
                    st.rerun()
                except requests.exceptions.RequestException as e:
                    progress_bar.empty()
                    status_text.empty()
                    render_status_message(
                        f"❌ Error processing documents: {str(e)}",
                        "error"
                    )
        
        st.divider()
        
        # Define clear callback for documents
        def clear_documents_callback():
            """Clear all documents from vector store"""
            try:
                with st.spinner("🗑️ Clearing all documents from vector store..."):
                    result = clear_documents_api()
                    st.session_state.collection_size = 0
                    render_status_message(
                        f"✅ {result.get('message', 'Documents cleared')}. "
                        f"Removed {result.get('documents_cleared', 0)} documents from ChromaDB.",
                        "success"
                    )
            except requests.exceptions.RequestException as e:
                render_status_message(
                    f"❌ Error clearing documents: {str(e)}",
                    "error"
                )
        
        # Query section for documents
        query, submit_button = render_query_section(clear_callback=clear_documents_callback)
        
        if submit_button and query:
            if st.session_state.collection_size == 0:
                render_status_message(
                    "⚠️ No documents in the vector store. Please upload documents first.",
                    "warning"
                )
            else:
                with st.spinner("🔍 Retrieving from vector store and generating answer..."):
                    try:
                        top_k = st.session_state.get("top_k", 3)
                        response_data = query_api(query, top_k)
                        
                        # Convert to QueryResponse-like object
                        from app.models.schemas import QueryResponse
                        from datetime import datetime
                        response = QueryResponse(
                            answer=response_data.get("answer", ""),
                            sources=response_data.get("sources", []),
                            metadata=response_data.get("metadata"),
                            timestamp=datetime.now()
                        )
                        render_query_response(response)
                    except requests.exceptions.RequestException as e:
                        render_status_message(
                            f"❌ Error querying: {str(e)}",
                            "error"
                        )
    
    # YouTube Tab
    with tab2:
        st.markdown("## 🎥 YouTube Video Management")
        st.markdown("Extract transcripts from YouTube videos and query them using AI")
        
        # YouTube upload section
        youtube_url = render_youtube_upload()
        
        if youtube_url:
            if st.button("📥 Process YouTube Video", type="primary", key="process_youtube_btn", use_container_width=True):
                progress_bar = st.progress(0)
                status_text = st.empty()
                
                try:
                    status_text.text("🔍 Extracting video transcript...")
                    progress_bar.progress(0.3)
                    
                    status_text.text("📝 Processing transcript...")
                    progress_bar.progress(0.6)
                    
                    result = upload_youtube_api(youtube_url)
                    chunks = result.get("chunks", 0)
                    
                    status_text.text("💾 Storing in vector database...")
                    progress_bar.progress(0.9)
                    
                    # Update collection size
                    st.session_state.collection_size = get_document_count()
                    
                    progress_bar.progress(1.0)
                    status_text.empty()
                    
                    render_status_message(
                        f"✅ Successfully processed YouTube video into {chunks} chunks and stored in ChromaDB vector database!",
                        "success"
                    )
                    
                    # Show summary
                    col1, col2 = st.columns(2)
                    with col1:
                        st.metric("Chunks Created", chunks)
                    with col2:
                        st.metric("Total in DB", st.session_state.collection_size)
                    
                    st.balloons()
                    st.rerun()
                except requests.exceptions.RequestException as e:
                    progress_bar.empty()
                    status_text.empty()
                    render_status_message(
                        f"❌ Error processing YouTube transcript: {str(e)}",
                        "error"
                    )
        
        st.divider()
        
        # Define clear callback for YouTube
        def clear_youtube_callback():
            """Clear all documents from vector store"""
            try:
                progress_bar = st.progress(0)
                status_text = st.empty()
                
                status_text.text("🗑️ Removing documents from ChromaDB...")
                progress_bar.progress(0.5)
                
                result = clear_documents_api()
                st.session_state.collection_size = 0
                
                progress_bar.progress(1.0)
                status_text.empty()
                
                render_status_message(
                    f"✅ {result.get('message', 'Documents cleared')}. "
                    f"Removed {result.get('documents_cleared', 0)} documents from ChromaDB.",
                    "success"
                )
            except requests.exceptions.RequestException as e:
                render_status_message(
                    f"❌ Error clearing documents: {str(e)}",
                    "error"
                )
        
        # YouTube query section
        query, submit_button = render_youtube_query(clear_callback=clear_youtube_callback)
        
        if submit_button and query:
            if st.session_state.collection_size == 0:
                render_status_message(
                    "⚠️ No content in the vector store. Please process a YouTube video first.",
                    "warning"
                )
            else:
                with st.spinner("🔍 Retrieving from vector store and generating answer..."):
                    try:
                        top_k = st.session_state.get("top_k", 3)
                        response_data = query_api(query, top_k)
                        
                        # Convert to QueryResponse-like object
                        from app.models.schemas import QueryResponse
                        from datetime import datetime
                        response = QueryResponse(
                            answer=response_data.get("answer", ""),
                            sources=response_data.get("sources", []),
                            metadata=response_data.get("metadata"),
                            timestamp=datetime.now()
                        )
                        render_query_response(response)
                    except requests.exceptions.RequestException as e:
                        render_status_message(
                            f"❌ Error querying: {str(e)}",
                            "error"
                        )


if __name__ == "__main__":
    main()
