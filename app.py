import streamlit as st

from rag import answer, check_ollama, collection, ingest, list_documents, delete_document, summarize_document

st.set_page_config(page_title="Private RAG Chatbot")
st.title("Chat with your documents")

try:
    client = check_ollama()
    store = collection()
except Exception as exc:
    st.error(str(exc))
    st.stop()

with st.sidebar:
    st.header("Documents")
    uploads = st.file_uploader(
        "Add files", type=["pdf", "txt", "md", "csv", "docx", "html"],
        accept_multiple_files=True,
    )
    if st.button("Index files", disabled=not uploads):
        for upload in uploads:
            try:
                count = ingest(upload.name, upload.getvalue(), client, store)
                st.session_state.pop("summary", None)
                st.success(f"{upload.name}: {count} chunks indexed")
            except Exception as exc:
                st.error(f"{upload.name}: {exc}")
    st.caption(f"{store.count()} chunks indexed")
    retrieval_strategy = st.selectbox("Search strategy", ["similarity", "mmr"])

    st.subheader("Indexed files")
    for document in list_documents(store):
        st.write(f"{document['filename']} — {document['chunks']} chunks")
        if st.button("Summarize", key=f"summarize-{document['id']}"):
            try:
                with st.status(f"Summarizing {document['filename']}...") as status:
                    summary = summarize_document(
                        document["id"], client, store,
                        progress=lambda message: status.update(label=message),
                    )
                    status.update(label="Summary ready", state="complete")
                st.session_state.summary = {
                    "document_id": document["id"],
                    "filename": document["filename"],
                    "text": summary,
                }
            except Exception as exc:
                status.update(label="Summary failed", state="error")
                st.error(str(exc))
        if st.session_state.get("summary", {}).get("document_id") == document["id"]:
            st.markdown("**Summary**")
            st.write(st.session_state.summary["text"])
        if st.button(
            f"Delete {document['filename']}",
            key=f"delete-{document['id']}",
        ):
            delete_document(document["id"], store)
            if st.session_state.get("summary", {}).get("document_id") == document["id"]:
                st.session_state.pop("summary", None)
            st.rerun()
    if st.button("Clear conversation"):
        st.session_state.messages = []
        st.rerun()

if "messages" not in st.session_state:
    st.session_state.messages = []

for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.write(message["content"])
        if message.get("sources"):
            with st.expander("Retrieved excerpts", expanded=False):
                for source in message["sources"]:
                    name, page = source[:2]
                    st.caption(f"{name}" + (f" — p. {page}" if page else ""))
                    if len(source) > 2:
                        st.text(source[2])

if question := st.chat_input("Ask about your documents"):
    history = [{"role": item["role"], "content": item["content"]} for item in st.session_state.messages]
    st.session_state.messages.append({"role": "user", "content": question})
    try:
        response, sources = answer(
            question, history, client, store, retrieval_strategy=retrieval_strategy
        )
    except Exception as exc:
        st.error(str(exc))
    else:
        st.session_state.messages.append({"role": "assistant", "content": response, "sources": sources})
        st.rerun()
