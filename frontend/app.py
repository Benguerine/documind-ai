"""DocuMind AI - Streamlit frontend entrypoint (Chat + Upload, single page)."""

from __future__ import annotations

import os
import uuid

import requests
import streamlit as st

API_BASE_URL = os.environ.get("API_BASE_URL", "http://localhost:8000")

st.set_page_config(page_title="DocuMind AI", page_icon="🧠", layout="wide")


def _init_session_state() -> None:
    if "session_id" not in st.session_state:
        st.session_state.session_id = str(uuid.uuid4())
    if "messages" not in st.session_state:
        st.session_state.messages = []
    if "uploaded_filenames" not in st.session_state:
        st.session_state.uploaded_filenames = set()


def _ask(question: str) -> dict:
    response = requests.post(
        f"{API_BASE_URL}/chat",
        json={"question": question, "session_id": st.session_state.session_id},
        timeout=180,
    )
    response.raise_for_status()
    return response.json()


def _send_feedback(message_id: str, question: str, answer: str, value: str) -> None:
    try:
        requests.post(
            f"{API_BASE_URL}/feedback",
            json={
                "message_id": message_id,
                "question": question,
                "answer": answer,
                "feedback": value,
            },
            timeout=10,
        )
        st.toast("Thanks for your feedback!")
    except requests.RequestException as exc:
        st.error(f"Could not submit feedback: {exc}")


def _upload_file(uploaded_file) -> dict:
    files = {"file": (uploaded_file.name, uploaded_file.getvalue())}
    response = requests.post(f"{API_BASE_URL}/upload", files=files, timeout=600)
    response.raise_for_status()
    return response.json()


def render_sources(sources: list[dict]) -> None:
    if not sources:
        return
    with st.expander(f"📎 Sources ({len(sources)})"):
        for src in sources:
            page = f" — Page {src['page_number']}" if src.get("page_number") else ""
            st.markdown(f"**{src['document_name']}**{page}")
            st.caption(f"“{src['text_snippet']}”")
            st.divider()


def render_sidebar() -> None:
    with st.sidebar:
        st.header("📄 Documents")
        uploaded_files = st.file_uploader(
            "Upload PDF, DOCX, TXT, or Markdown",
            type=["pdf", "docx", "txt", "md"],
            accept_multiple_files=True,
            label_visibility="collapsed",
        )

        if uploaded_files:
            new_files = [
                f for f in uploaded_files if f.name not in st.session_state.uploaded_filenames
            ]
            for uploaded_file in new_files:
                with st.spinner(f"Indexing {uploaded_file.name}..."):
                    try:
                        data = _upload_file(uploaded_file)
                        st.session_state.uploaded_filenames.add(uploaded_file.name)
                        st.success(f"✅ {data['filename']} → {data['num_chunks']} chunks")
                    except requests.RequestException as exc:
                        detail = ""
                        if exc.response is not None:
                            detail = exc.response.json().get("detail", "")
                        st.error(f"❌ {uploaded_file.name}: {detail or exc}")

        try:
            docs = requests.get(f"{API_BASE_URL}/upload", timeout=10).json()
            if docs:
                st.caption(f"{len(docs)} document(s) indexed:")
                for d in docs:
                    icon = "✅" if d["status"] == "indexed" else "⏳"
                    st.caption(f"{icon} {d['filename']} ({d['num_chunks']} chunks)")
        except requests.RequestException:
            pass

        st.divider()
        try:
            health = requests.get(f"{API_BASE_URL}/health", timeout=5).json()
            status_icon = "🟢" if health.get("ollama_reachable") else "🟡"
            st.write(f"{status_icon} Backend: **{health.get('status')}**")
            st.write(f"Ollama reachable: **{health.get('ollama_reachable')}**")
            st.write(f"Vectors indexed: **{health.get('vector_count')}**")
        except requests.RequestException:
            st.error("Backend unreachable.")

        st.divider()
        if st.button("🗑️ Clear chat"):
            st.session_state.messages = []
            st.session_state.session_id = str(uuid.uuid4())
            st.rerun()


def main() -> None:
    _init_session_state()

    st.title("🧠 DocuMind AI")
    st.caption("Chat with your own documents, powered by a local LLM.")

    render_sidebar()

    for msg in st.session_state.messages:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])
            if msg["role"] == "assistant":
                render_sources(msg.get("sources", []))
                col1, col2 = st.columns([1, 1])
                with col1:
                    if st.button("👍 Helpful", key=f"up_{msg['id']}"):
                        _send_feedback(msg["id"], msg["question"], msg["content"], "helpful")
                with col2:
                    if st.button("👎 Not Helpful", key=f"down_{msg['id']}"):
                        _send_feedback(msg["id"], msg["question"], msg["content"], "not_helpful")

    if question := st.chat_input("Ask something about your documents..."):
        st.session_state.messages.append({"role": "user", "content": question})
        with st.chat_message("user"):
            st.markdown(question)

        with st.chat_message("assistant"):
            with st.spinner("Thinking..."):
                try:
                    result = _ask(question)
                    st.markdown(result["answer"])
                    render_sources(result["sources"])
                    st.session_state.messages.append(
                        {
                            "role": "assistant",
                            "content": result["answer"],
                            "sources": result["sources"],
                            "id": result["message_id"],
                            "question": question,
                        }
                    )
                except requests.RequestException as exc:
                    st.error(f"Failed to get an answer: {exc}")


if __name__ == "__main__":
    main()