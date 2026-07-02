"""Streamlit UI components for frontend"""

import streamlit as st
from typing import List, Optional
from app.models.schemas import QueryResponse


def render_header():
    """Render application header with enhanced styling"""
    # Custom CSS for better styling
    st.markdown("""
    <style>
        .main-header {
            background: linear-gradient(90deg, #667eea 0%, #764ba2 100%);
            padding: 2rem;
            border-radius: 10px;
            color: white;
            margin-bottom: 2rem;
        }
        .info-box {
            background-color: #5d729d;
            padding: 1rem;
            border-radius: 8px;
            border-left: 4px solid #667eea;
            margin: 1rem 0;
        }
        .metric-card {
            background: white;
            padding: 1.5rem;
            border-radius: 10px;
            box-shadow: 0 2px 4px rgba(0,0,0,0.1);
            margin: 0.5rem 0;
        }
        .stButton>button {
            width: 100%;
            border-radius: 8px;
            font-weight: 600;
            transition: all 0.3s;
        }
        .stButton>button:hover {
            transform: translateY(-2px);
            box-shadow: 0 4px 8px rgba(0,0,0,0.2);
        }
        .success-box {
            background-color: #d4edda;
            border: 1px solid #c3e6cb;
            border-radius: 8px;
            padding: 1rem;
            color: #155724;
        }
        .error-box {
            background-color: #f8d7da;
            border: 1px solid #f5c6cb;
            border-radius: 8px;
            padding: 1rem;
            color: #721c24;
        }
        .warning-box {
            background-color: #fff3cd;
            border: 1px solid #ffeaa7;
            border-radius: 8px;
            padding: 1rem;
            color: #856404;
        }
        .source-link {
            color: #1a73e8;
            text-decoration: underline;
            word-break: break-word;
        }
    </style>
    """, unsafe_allow_html=True)
    
    st.markdown("""
    <div class="main-header">
        <h1 style="margin: 0; font-size: 2.5rem;">🤖 RAG Application</h1>
        <p style="margin: 0.5rem 0 0 0; font-size: 1.1rem; opacity: 0.9;">
            Retrieval-Augmented Generation with LangChain and Streamlit
        </p>
    </div>
    """, unsafe_allow_html=True)
    
    st.markdown("""
    <div class="info-box">
        <strong>💾 Data Storage:</strong> All processed documents are stored in <strong>ChromaDB vector store</strong> 
        and retrieved using similarity search. The system uses embeddings to find the most relevant content.
    </div>
    """, unsafe_allow_html=True)
    
    st.divider()


def render_sidebar(clear_callback=None):
    """Render sidebar with enhanced configuration"""
    with st.sidebar:
        st.markdown("### ⚙️ Configuration")
        
        # Vector Store Status Card
        st.markdown("---")
        collection_size = st.session_state.get("collection_size", 0)
        
        col1, col2 = st.columns([2, 1])
        with col1:
            st.metric("Documents", collection_size)
        with col2:
            if collection_size > 0:
                st.markdown("✅")
            else:
                st.markdown("📭")
        
        st.caption("📊 Data stored in ChromaDB vector database")
        
        st.markdown("---")
        
        # Settings
        st.markdown("### 🔧 Settings")
        top_k = st.slider(
            "Documents to retrieve",
            min_value=1,
            max_value=10,
            value=3,
            key="top_k",
            help="Controls how many chunks are retrieved from ChromaDB per question. Higher values add more context but can add noise."
        )

        retrieval_labels = {
            "similarity_with_score": "Similarity + Score",
            "similarity": "Similarity",
            "mmr": "MMR (Diverse)",
            "multiquery": "Multi-Query",
            "contextual_compression": "Contextual Compression",
        }
        st.selectbox(
            "Retrieval method",
            options=list(retrieval_labels.keys()),
            format_func=lambda key: retrieval_labels.get(key, key),
            key="retrieval_method",
            help="Choose how documents are retrieved from the vector store.",
        )

        st.markdown("---")
        if st.button(
            "⬇️ Clear All Documents",
            use_container_width=True,
            key="sidebar_clear_btn",
            help="Remove all documents from ChromaDB"
        ):
            if clear_callback:
                clear_callback()
            st.session_state.collection_size = 0
            st.success("All documents removed from ChromaDB")
        
        st.markdown("---")
        
        # Information Section
        st.markdown("### 📚 How It Works")
        with st.expander("Learn more", expanded=False):
            st.markdown("""
            **1. Upload Documents**
            - Upload PDF, TXT, or DOCX files
            - Documents are split into chunks
            - Chunks are embedded and stored in ChromaDB
            
            **2. Process YouTube Videos**
            - Enter a YouTube video URL
            - Transcript is extracted automatically
            - Transcript is processed and stored
            
            **3. Query & Retrieve**
            - Ask questions about your content
            - System retrieves relevant chunks from vector store
            - LLM generates answers using retrieved context
            """)
        
        st.markdown("---")
        st.markdown("### 🚀 Features")
        st.markdown("""
        - ✅ Document processing
        - ✅ YouTube transcript extraction
        - ✅ Vector-based retrieval
        - ✅ AI-powered Q&A
        - ✅ Real-time updates
        """)


def render_document_upload():
    """Render document upload section with enhanced UI"""
    st.markdown("### 📄 Upload Documents")
    st.caption("Upload PDF, TXT, or DOCX files. They will be processed, chunked, and stored in the vector database.")
    
    # Upload area with better styling
    uploaded_files = st.file_uploader(
        "Choose files to upload",
        type=["pdf", "txt", "docx"],
        accept_multiple_files=True,
        help="Select one or more files to process",
        label_visibility="collapsed"
    )
    
    if uploaded_files:
        st.success(f"✅ {len(uploaded_files)} file(s) selected")
        with st.expander("📋 Selected Files", expanded=False):
            for file in uploaded_files:
                st.write(f"📎 {file.name} ({file.size:,} bytes)")
    
    return uploaded_files


def render_youtube_upload():
    """Render YouTube transcript upload section with enhanced UI"""
    st.markdown("### 📥 Process YouTube Video")
    st.caption("Enter a YouTube video URL. The transcript will be extracted automatically and stored in the vector database.")
    
    youtube_url = st.text_input(
        "YouTube Video URL",
        placeholder="https://www.youtube.com/watch?v=... or https://youtu.be/...",
        help="Paste the full YouTube video URL here",
        key="youtube_url_input"
    )
    
    if youtube_url:
        # Extract video ID for display
        if "youtube.com" in youtube_url or "youtu.be" in youtube_url:
            st.info(f"🔗 Video URL detected: {youtube_url[:50]}...")
        else:
            st.warning("⚠️ Please enter a valid YouTube URL")
    
    return youtube_url if youtube_url else None


def render_youtube_query(clear_callback=None):
    """Render YouTube query section with enhanced UI"""
    st.markdown("### 💬 Query YouTube Content")
    st.caption("Ask questions about the YouTube videos you've processed. Answers are generated from the vector store.")
    
    # Create buttons with better layout
    col1, col2 = st.columns([1, 5])
    with col1:
        submit_button = st.button(
            "🔍 Query", 
            type="primary", 
            use_container_width=True, 
            key="youtube_query_btn",
            help="Submit your question"
        )
    with col2:
        clear_button = st.button(
            "🗑️ Clear All Data", 
            use_container_width=True, 
            key="youtube_clear_btn",
            help="Clear input and remove all data from vector store"
        )
    
    # Handle clear button
    if clear_button:
        if "youtube_query_input" in st.session_state:
            del st.session_state["youtube_query_input"]
        if clear_callback:
            clear_callback()
        st.rerun()
        return "", submit_button
    
    # Query input with better styling
    query = st.text_area(
        "Enter your question",
        height=120,
        placeholder="Example: What is the main topic discussed in the video?\nWhat are the key points mentioned?\nCan you summarize the content?",
        key="youtube_query_input",
        help="Type your question about the YouTube video content"
    )
    
    return query, submit_button


def render_query_section(clear_callback=None):
    """Render query section for documents with enhanced UI"""
    st.markdown("### 💬 Query Documents")
    st.caption("Ask questions about your uploaded documents. Answers are retrieved from the vector store and generated using LLM.")
    
    # Query input
    query = st.text_area(
        "Enter your question",
        height=120,
        placeholder="Example: What is this document about?\nWhat are the main points?\nCan you explain the key concepts?",
        key="query_input",
        help="Type your question about the uploaded documents"
    )
    
    # Buttons with better layout
    col1, col2 = st.columns([1, 5])
    with col1:
        submit_button = st.button(
            "🔍 Search", 
            type="primary", 
            use_container_width=True, 
            key="query_submit_btn",
            help="Submit your question"
        )
    with col2:
        clear_button = st.button(
            "🗑️ Clear All Data", 
            use_container_width=True, 
            key="query_clear_btn",
            help="Clear input and remove all data from vector store"
        )
    
    if clear_button:
        if "query_input" in st.session_state:
            del st.session_state["query_input"]
        if clear_callback:
            clear_callback()
        st.rerun()
    
    return query, submit_button


def render_query_response(response: QueryResponse):
    """Render query response with enhanced UI"""
    st.markdown("---")
    
    # Answer section with better styling
    st.markdown("### 📝 Answer")
    st.markdown("""
    <div style="background-color: #f8f9fa; padding: 1.5rem; border-radius: 8px; border-left: 4px solid #667eea;">
    """, unsafe_allow_html=True)
    st.write(response.answer)
    st.markdown("</div>", unsafe_allow_html=True)
    
    # Sources section
    if response.sources:
        st.markdown("---")
        st.markdown("### 📚 Sources (Retrieved from Vector Store)")
        
        for i, source in enumerate(response.sources, 1):
            source_text = source
            link = None
            if source.startswith("http://") or source.startswith("https://"):
                link = source
            elif source.startswith("www."):
                link = f"https://{source}"

            if link:
                source_html = f'<a class="source-link" href="{link}" target="_blank">{source_text}</a>'
            else:
                source_html = f'<span class="source-link">{source_text}</span>'
            st.markdown(f"""
            <div style="background-color: white; padding: 0.75rem; border-radius: 6px; margin: 0.5rem 0; 
                        border-left: 3px solid #28a745;">
                <strong>{i}.</strong> {source_html}
            </div>
            """, unsafe_allow_html=True)
    
    # Metadata section
    if response.metadata:
        st.markdown("---")
        with st.expander("ℹ️ Retrieval Metadata", expanded=False):
            col1, col2 = st.columns(2)
            with col1:
                st.metric("Method", response.metadata.get("method", "N/A"))
            with col2:
                st.metric("Sources Used", response.metadata.get("num_sources", 0))
            
            if response.metadata.get("retrieval_method"):
                st.caption(f"🔍 Retrieval Method: {response.metadata.get('retrieval_method')}")
            
            # Show full metadata as JSON (not in nested expander)
            st.markdown("**Full Metadata:**")
            st.json(response.metadata)


def render_status_message(message: str, message_type: str = "info"):
    """Render status message with enhanced styling"""
    if message_type == "success":
        st.markdown(f"""
        <div class="success-box">
            <strong>✅ Success:</strong> {message}
        </div>
        """, unsafe_allow_html=True)
    elif message_type == "error":
        st.markdown(f"""
        <div class="error-box">
            <strong>❌ Error:</strong> {message}
        </div>
        """, unsafe_allow_html=True)
    elif message_type == "warning":
        st.markdown(f"""
        <div class="warning-box">
            <strong>⚠️ Warning:</strong> {message}
        </div>
        """, unsafe_allow_html=True)
    else:
        st.info(f"ℹ️ {message}")
