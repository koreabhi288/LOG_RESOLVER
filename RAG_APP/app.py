import streamlit as st

from rag import RAGPipeline
from vectorstore import VectorStore

st.set_page_config(page_title="Error Support RAG", page_icon="🔧", layout="wide")

st.title("Autodesk Installation Error Assistant")
st.caption("Ask about install errors — answers come from your knowledge base via semantic search + Ollama.")


@st.cache_resource
def get_pipeline() -> RAGPipeline:
    return RAGPipeline(VectorStore())


pipeline = get_pipeline()

with st.sidebar:
    st.header("Setup")
    doc_count = pipeline.vector_store.document_count
    st.metric("Indexed chunks", doc_count)

    if st.button("Rebuild knowledge base index"):
        with st.spinner("Indexing articles..."):
            try:
                count = pipeline.vector_store.build_index(reset=True)
                st.cache_resource.clear()
                st.success(f"Indexed {count} chunks.")
                st.rerun()
            except Exception as exc:
                st.error(
                    "Indexing failed. Make sure Ollama is running and both models are "
                    f"pulled (`qwen3:1.7b`, `nomic-embed-text`). Details: {exc}"
                )

    ok, status = pipeline.check_ollama()
    if ok:
        st.success(status)
    else:
        st.error(status)

    st.markdown("**Example questions**")
    st.markdown(
        "- What causes install error 1603?\n"
        "- How do I fix error 1619?\n"
        "- AutoCAD 2025 install error 1618"
    )

if doc_count == 0:
    st.warning("Knowledge base is empty. Click **Rebuild knowledge base index** in the sidebar.")
    st.stop()

if "messages" not in st.session_state:
    st.session_state.messages = []

for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])
        if message.get("sources"):
            with st.expander("Sources"):
                for source in message["sources"]:
                    title = source.get("title", "Unknown")
                    link = source.get("source", "")
                    if link:
                        st.markdown(f"- [{title}]({link})")
                    else:
                        st.markdown(f"- {title}")

if prompt := st.chat_input("Describe your installation error..."):
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    with st.chat_message("assistant"):
        with st.spinner("Searching knowledge base and generating answer..."):
            try:
                result = pipeline.ask(prompt)
                st.markdown(result.answer)
                if result.sources:
                    with st.expander("Sources"):
                        for source in result.sources:
                            title = source.get("title", "Unknown")
                            link = source.get("source", "")
                            if link:
                                st.markdown(f"- [{title}]({link})")
                            else:
                                st.markdown(f"- {title}")
                st.session_state.messages.append(
                    {
                        "role": "assistant",
                        "content": result.answer,
                        "sources": result.sources,
                    }
                )
            except Exception as exc:
                error_text = f"Failed to generate answer: {exc}"
                st.error(error_text)
                st.session_state.messages.append(
                    {"role": "assistant", "content": error_text}
                )
