import streamlit as st

from rag import answer, check_ollama, collection, ingest, list_documents, delete_document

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
    uploads = st.file_uploader("Add files", type=["pdf", "txt", "md"], accept_multiple_files=True)
    if st.button("Index files", disabled=not uploads):
        for upload in uploads:
            try:
                count = ingest(upload.name, upload.getvalue(), client, store)
                st.success(f"{upload.name}: {count} chunks indexed")
            except Exception as exc:
                st.error(f"{upload.name}: {exc}")
    st.caption(f"{store.count()} chunks indexed")

    st.subheader("Indexed files")
    for document in list_documents(store):
        st.write(f"{document['filename']} — {document['chunks']} chunks")
        if st.button(
            f"Delete {document['filename']}",
            key=f"delete-{document['id']}",
        ):
            delete_document(document["id"], store)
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
            st.write("Retrieved excerpts:")
            for source in message["sources"]:
                name, page = source[:2]
                st.caption(f"{name}" + (f" — p. {page}" if page else ""))
                if len(source) > 2:
                    st.text(source[2])

if question := st.chat_input("Ask about your documents"):
    history = [{"role": item["role"], "content": item["content"]} for item in st.session_state.messages]
    st.session_state.messages.append({"role": "user", "content": question})
    try:
        response, sources = answer(question, history, client, store)
    except Exception as exc:
        st.error(str(exc))
    else:
        st.session_state.messages.append({"role": "assistant", "content": response, "sources": sources})
        st.rerun()
