import streamlit as st
import rag

@st.cache_resource
def build_index():
    chunks = rag.load_chunks()
    vectors = rag.embed([c["text"] for c in chunks])
    return chunks, vectors

st.title("College Document Chatbot")
chunks, vectors = build_index()
question = st.text_input("Ask a question")

if question:
    found = rag.search(question, chunks, vectors)
    st.write(rag.answer(question, found))
    with st.expander("Sources"):
        for c in found:
            st.write(f"{c['file']}, page {c['page']}")