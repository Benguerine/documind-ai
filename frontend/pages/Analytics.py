"""DocuMind AI - Simple admin analytics page."""

from __future__ import annotations

import os

import requests
import streamlit as st

API_BASE_URL = os.environ.get("API_BASE_URL", "http://localhost:8000")

st.set_page_config(page_title="Analytics - DocuMind AI", page_icon="📊", layout="wide")

st.title("📊 Admin Analytics")

col1, col2 = st.columns(2)

with col1:
    st.subheader("Feedback Summary")
    try:
        summary = requests.get(f"{API_BASE_URL}/feedback/summary", timeout=10).json()
        st.metric("👍 Helpful", summary.get("helpful", 0))
        st.metric("👎 Not Helpful", summary.get("not_helpful", 0))
    except requests.RequestException:
        st.error("Could not reach the backend.")

with col2:
    st.subheader("System Health")
    try:
        health = requests.get(f"{API_BASE_URL}/health", timeout=10).json()
        st.metric("Vectors Indexed", health.get("vector_count", 0))
        st.write(f"Ollama reachable: **{health.get('ollama_reachable')}**")
    except requests.RequestException:
        st.error("Could not reach the backend.")

st.divider()
st.subheader("Documents")
try:
    docs = requests.get(f"{API_BASE_URL}/upload", timeout=10).json()
    st.dataframe(docs, use_container_width=True)
except requests.RequestException:
    st.error("Could not fetch documents.")