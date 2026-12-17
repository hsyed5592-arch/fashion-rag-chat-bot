import os

import streamlit as st
from streamlit.errors import StreamlitSecretNotFoundError

from ingest import ingest_pdfs
from rag import generate_answer, index_exists, retrieve


def configured_api_key() -> str:
    try:
        return st.secrets["OPENROUTER_API_KEY"]
    except (KeyError, StreamlitSecretNotFoundError):
        return os.environ.get("OPENROUTER_API_KEY", "")


st.set_page_config(page_title="Fashion PDF RAG Chat")
st.title("Fashion PDF Research Chat")
st.caption("Ask questions grounded in your fashion PDFs.")

with st.sidebar:
    st.subheader("Document index")
    if st.button("Build / refresh index", use_container_width=True):
        with st.spinner("Extracting PDFs and building the vector index..."):
            pdf_count, chunk_count = ingest_pdfs()
        st.success(f"Indexed {chunk_count} chunks from {pdf_count} PDF(s).")
    st.write("Index status:", "Ready" if index_exists() else "Not built")
    api_key = st.text_input(
        "OpenRouter API key",
        value=configured_api_key(),
        type="password",
        help="Alternatively, set OPENROUTER_API_KEY in .streamlit/secrets.toml or your environment.",
    )

if "messages" not in st.session_state:
    st.session_state.messages = []

for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])
        if message.get("sources"):
            with st.expander("Retrieved PDF passages"):
                for source in message["sources"]:
                    st.markdown(f"**{source['source']} — page {source['page']}**")
                    st.write(source["text"])

question = st.chat_input("Ask a question about the PDFs")
if question:
    st.session_state.messages.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)

    with st.chat_message("assistant"):
        if not api_key:
            answer = "Add your OpenRouter API key in the sidebar to ask questions."
            sources = []
        elif not index_exists():
            answer = "Build the PDF index from the sidebar before asking questions."
            sources = []
        else:
            with st.spinner("Searching the PDFs and preparing an answer..."):
                matches = retrieve(question)
                answer = generate_answer(question, matches, api_key)
            sources = matches
        st.markdown(answer)
        if sources:
            with st.expander("Retrieved PDF passages"):
                for source in sources:
                    st.markdown(f"**{source['source']} — page {source['page']}**")
                    st.write(source["text"])
    st.session_state.messages.append(
        {"role": "assistant", "content": answer, "sources": sources}
    )
