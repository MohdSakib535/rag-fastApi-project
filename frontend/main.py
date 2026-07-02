"""Streamlit frontend that consumes the backend API"""

import streamlit as st
import requests
from typing import Dict, Any, Optional
from frontend.ui.components import (
    render_header,
    render_sidebar,
    render_document_upload,
    render_youtube_upload,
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


def query_api(
    question: str,
    top_k: int = 3,
    retrieval_method: Optional[str] = None,
) -> Dict[str, Any]:
    """Query documents via API"""
    payload = {
        "question": question,
        "top_k": top_k
    }
    if retrieval_method:
        payload["retrieval_method"] = retrieval_method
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


def init_chat_state():
    """Initialize chat sessions for documents and YouTube."""
    if "doc_chats" not in st.session_state:
        st.session_state.doc_chats = [
            {"id": "doc-1", "title": "Documents Chat 1", "messages": []}
        ]
        st.session_state.doc_active_chat = "doc-1"
        st.session_state.doc_chat_counter = 1

    if "yt_chats" not in st.session_state:
        st.session_state.yt_chats = [
            {"id": "yt-1", "title": "YouTube Chat 1", "messages": []}
        ]
        st.session_state.yt_active_chat = "yt-1"
        st.session_state.yt_chat_counter = 1


def create_new_chat(chat_type: str):
    """Create a new chat session."""
    counter_key = f"{chat_type}_chat_counter"
    chats_key = f"{chat_type}_chats"
    active_key = f"{chat_type}_active_chat"
    prefix = "doc" if chat_type == "doc" else "yt"

    st.session_state[counter_key] += 1
    chat_id = f"{prefix}-{st.session_state[counter_key]}"
    title = "Documents Chat" if chat_type == "doc" else "YouTube Chat"

    st.session_state[chats_key].append(
        {"id": chat_id, "title": f"{title} {st.session_state[counter_key]}", "messages": []}
    )
    st.session_state[active_key] = chat_id
    st.session_state[f"{chat_type}_chat_selector"] = chat_id


def get_active_chat(chat_type: str):
    """Return active chat dict and list of chats."""
    chats_key = f"{chat_type}_chats"
    active_key = f"{chat_type}_active_chat"
    chats = st.session_state.get(chats_key, [])
    active_id = st.session_state.get(active_key)
    active_chat = next((c for c in chats if c["id"] == active_id), None)
    return chats, active_chat


def _group_messages_by_turn(messages):
    turns = []
    current_turn = []
    for message in messages:
        if message.get("role") == "user" and current_turn:
            turns.append(current_turn)
            current_turn = []
        current_turn.append(message)
    if current_turn:
        turns.append(current_turn)
    return turns


def render_chat_messages(messages, newest_first: bool = False):
    """Render chat history with optional sources/metadata."""
    if newest_first:
        ordered_messages = []
        for turn in reversed(_group_messages_by_turn(messages)):
            ordered_messages.extend(turn)
    else:
        ordered_messages = messages

    for message in ordered_messages:
        role = message.get("role", "assistant")
        with st.chat_message(role):
            st.markdown(message.get("content", ""))
            if role == "assistant":
                sources = message.get("sources")
                metadata = message.get("metadata")
                if sources:
                    with st.expander("Sources", expanded=False):
                        for source in sources:
                            st.markdown(f"- {source}")
                if metadata:
                    with st.expander("Metadata", expanded=False):
                        st.json(metadata)


def main():
    """Main application function"""
    # Render UI
    render_header()

    st.markdown(
        """
        <style>
        .chat-input-sticky {
            position: sticky;
            top: 0;
            z-index: 10;
            background: rgba(255, 255, 255, 0.95);
            padding: 0.5rem 0 0.75rem 0;
            border-bottom: 1px solid rgba(0, 0, 0, 0.05);
        }
        </style>
        """,
        unsafe_allow_html=True,
    )
    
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

    # Initialize chat state
    init_chat_state()
    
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

        st.subheader("Document Chats")
        doc_chats, doc_active_chat = get_active_chat("doc")
        doc_chat_ids = [chat["id"] for chat in doc_chats]
        doc_title_map = {chat["id"]: chat["title"] for chat in doc_chats}

        left_col, right_col = st.columns([1, 3], gap="large")
        with left_col:
            selected_doc_chat = st.selectbox(
                "Select chat",
                options=doc_chat_ids,
                format_func=lambda chat_id: doc_title_map.get(chat_id, chat_id),
                key="doc_chat_selector",
                label_visibility="collapsed"
            )
            if st.button("➕ New Chat", use_container_width=True, key="doc_new_chat_btn"):
                create_new_chat("doc")
                st.rerun()
            if st.button("🧹 Clear Chat", use_container_width=True, key="doc_clear_chat_btn"):
                if doc_active_chat:
                    doc_active_chat["messages"] = []
                st.rerun()

        if st.session_state.doc_active_chat != selected_doc_chat:
            st.session_state.doc_active_chat = selected_doc_chat
            st.rerun()

        doc_chats, doc_active_chat = get_active_chat("doc")
        with right_col:
            st.markdown("<div class='chat-input-sticky'>", unsafe_allow_html=True)
            with st.form("doc_chat_form", clear_on_submit=True):
                doc_question = st.text_input(
                    "Ask about your documents",
                    key="doc_chat_input",
                    label_visibility="collapsed",
                )
                submitted = st.form_submit_button("Send")
            st.markdown("</div>", unsafe_allow_html=True)

            if submitted and doc_question:
                if not doc_active_chat:
                    render_status_message("⚠️ No active chat found.", "warning")
                else:
                    doc_active_chat["messages"].append({"role": "user", "content": doc_question})

                    if st.session_state.collection_size == 0:
                        warning_text = "⚠️ No documents in the vector store. Please upload documents first."
                        doc_active_chat["messages"].append(
                            {"role": "assistant", "content": warning_text}
                        )
                    else:
                        with st.spinner("🔍 Retrieving from vector store and generating answer..."):
                            try:
                                top_k = st.session_state.get("top_k", 3)
                                retrieval_method = st.session_state.get("retrieval_method")
                                response_data = query_api(doc_question, top_k, retrieval_method)
                                assistant_message = {
                                    "role": "assistant",
                                    "content": response_data.get("answer", ""),
                                    "sources": response_data.get("sources", []),
                                    "metadata": response_data.get("metadata"),
                                }
                                doc_active_chat["messages"].append(assistant_message)
                            except requests.exceptions.RequestException as e:
                                error_text = f"❌ Error querying: {str(e)}"
                                doc_active_chat["messages"].append(
                                    {"role": "assistant", "content": error_text}
                                )

            if doc_active_chat:
                render_chat_messages(doc_active_chat["messages"], newest_first=True)
    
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

        st.subheader("YouTube Chats")
        yt_chats, yt_active_chat = get_active_chat("yt")
        yt_chat_ids = [chat["id"] for chat in yt_chats]
        yt_title_map = {chat["id"]: chat["title"] for chat in yt_chats}

        left_col, right_col = st.columns([1, 3], gap="large")
        with left_col:
            selected_yt_chat = st.selectbox(
                "Select chat",
                options=yt_chat_ids,
                format_func=lambda chat_id: yt_title_map.get(chat_id, chat_id),
                key="yt_chat_selector",
                label_visibility="collapsed"
            )
            if st.button("➕ New Chat", use_container_width=True, key="yt_new_chat_btn"):
                create_new_chat("yt")
                st.rerun()
            if st.button("🧹 Clear Chat", use_container_width=True, key="yt_clear_chat_btn"):
                if yt_active_chat:
                    yt_active_chat["messages"] = []
                st.rerun()

        if st.session_state.yt_active_chat != selected_yt_chat:
            st.session_state.yt_active_chat = selected_yt_chat
            st.rerun()

        yt_chats, yt_active_chat = get_active_chat("yt")
        with right_col:
            st.markdown("<div class='chat-input-sticky'>", unsafe_allow_html=True)
            with st.form("yt_chat_form", clear_on_submit=True):
                yt_question = st.text_input(
                    "Ask about your YouTube videos",
                    key="yt_chat_input",
                    label_visibility="collapsed",
                )
                submitted = st.form_submit_button("Send")
            st.markdown("</div>", unsafe_allow_html=True)

            if submitted and yt_question:
                if not yt_active_chat:
                    render_status_message("⚠️ No active chat found.", "warning")
                else:
                    yt_active_chat["messages"].append({"role": "user", "content": yt_question})

                    if st.session_state.collection_size == 0:
                        warning_text = "⚠️ No content in the vector store. Please process a YouTube video first."
                        yt_active_chat["messages"].append(
                            {"role": "assistant", "content": warning_text}
                        )
                    else:
                        with st.spinner("🔍 Retrieving from vector store and generating answer..."):
                            try:
                                top_k = st.session_state.get("top_k", 3)
                                retrieval_method = st.session_state.get("retrieval_method")
                                response_data = query_api(yt_question, top_k, retrieval_method)
                                assistant_message = {
                                    "role": "assistant",
                                    "content": response_data.get("answer", ""),
                                    "sources": response_data.get("sources", []),
                                    "metadata": response_data.get("metadata"),
                                }
                                yt_active_chat["messages"].append(assistant_message)
                            except requests.exceptions.RequestException as e:
                                error_text = f"❌ Error querying: {str(e)}"
                                yt_active_chat["messages"].append(
                                    {"role": "assistant", "content": error_text}
                                )

            if yt_active_chat:
                render_chat_messages(yt_active_chat["messages"], newest_first=True)


if __name__ == "__main__":
    main()
