from types import SimpleNamespace

from rag import NO_ANSWER, answer, chunks, extract, ingest, list_documents, delete_document, summarize_document


class FakeClient:
    def embed(self, model, input):
        values = input if isinstance(input, list) else [input]
        return SimpleNamespace(embeddings=[[1.0, 0.0] for _ in values])

    def chat(self, model, messages):
        return SimpleNamespace(message=SimpleNamespace(content="The policy allows remote work."))


class FakeStore:
    def __init__(self, distance=0.1):
        self.records = {}
        self.distance = distance

    def upsert(self, ids, documents, metadatas, embeddings):
        for chunk_id, text, metadata, embedding in zip(ids, documents, metadatas, embeddings):
            self.records[chunk_id] = {
                "document": text,
                "metadata": metadata,
                "embedding": embedding,
            }
    def get(self, where=None, include=None):
        matches = [
            (chunk_id, record)
            for chunk_id, record in self.records.items()
            if where is None
            or all(record["metadata"].get(key) == value for key, value in where.items())
        ]
        return {
            "ids": [chunk_id for chunk_id, _ in matches],
            "metadatas": [record["metadata"] for _, record in matches],
            "documents": [record["document"] for _, record in matches],
        }

    def delete(self, ids):
        for chunk_id in ids:
            self.records.pop(chunk_id, None)

    def count(self):
        return len(self.records)

    def query(self, **kwargs):
        records = list(self.records.values())
        return {
            "ids": [[chunk_id for chunk_id in self.records]],
            "documents": [[record["document"] for record in records]],
            "metadatas": [[record["metadata"] for record in records]],
            "distances": [[self.distance] * len(records)],
            "embeddings": [[record.get("embedding", [1.0, 0.0]) for record in records]],
        }

def test_extract_and_chunk():
    assert extract("notes.md", b"# Policy\nRemote work")[0][0].endswith("Remote work")
    assert extract("notes.txt", b"hello") == [("hello", None)]
    assert len(chunks("a" * 2000)) > 1


def test_ingest_and_answer():
    store = FakeStore()
    client = FakeClient()
    assert ingest("policy.txt", b"Remote work is allowed.", client, store) == 1
    documents = list_documents(store)
    assert len(documents) == 1
    assert documents[0]["filename"] == "policy.txt"
    assert documents[0]["chunks"] == 1
    response, sources = answer("What is the policy?", client=client, store=store)
    assert "remote work" in response.lower()
    assert sources == [("policy.txt", 0, "Remote work is allowed.")]


def test_no_documents():
    assert answer("Unrelated question", client=FakeClient(), store=FakeStore()) == (NO_ANSWER, [])

def test_reupload_replaces_old_chunks():
    store = FakeStore()
    client = FakeClient()

    ingest("notes.txt", b"First version. " * 200, client, store)
    first_count = store.count()
    assert first_count > 1

    ingest("notes.txt", b"Short revised version.", client, store)

    assert store.count() == 1
    assert len(list_documents(store)) == 1
    assert list(store.records.values())[0]["document"] == "Short revised version."


def test_delete_one_document():
    store = FakeStore()
    client = FakeClient()

    ingest("notes.txt", b"Notes content.", client, store)
    ingest("other.txt", b"Other content.", client, store)

    documents = list_documents(store)
    notes = next(item for item in documents if item["filename"] == "notes.txt")

    assert delete_document(notes["id"], store) == 1
    assert store.count() == 1
    assert [item["filename"] for item in list_documents(store)] == ["other.txt"]

def test_relevant_result_is_used():
    store = FakeStore(distance=0.84)
    client = FakeClient()
    ingest("notes.txt", b"Huber loss was most robust.", client, store)

    response, sources = answer("Which loss was most robust?", client=client, store=store)

    assert "remote work" in response.lower()
    assert sources == [("notes.txt", 0, "Huber loss was most robust.")]


def test_distant_result_is_rejected():
    store = FakeStore(distance=1.12)
    client = FakeClient()
    ingest("notes.txt", b"Huber loss was most robust.", client, store)

    response, sources = answer("What is the vacation policy?", client=client, store=store)

    assert response == NO_ANSWER
    assert sources == []


def test_mmr_answer_uses_retrieved_documents():
    store = FakeStore()
    client = FakeClient()
    ingest("notes.txt", b"Remote work is allowed.", client, store)

    response, sources = answer(
        "What is the policy?", client=client, store=store,
        retrieval_strategy="mmr",
    )

    assert "remote work" in response.lower()
    assert sources == [("notes.txt", 0, "Remote work is allowed.")]


def test_ingest_csv_through_document_pipeline():
    store = FakeStore()
    count = ingest("people.csv", b"Name,Role\nLinh,Manager\nMinh,Designer\n", FakeClient(), store)

    assert count == 2
    assert list_documents(store)[0]["filename"] == "people.csv"
    assert any("Name: Linh" in record["document"] for record in store.records.values())


def test_follow_up_question_uses_history_for_search():
    class RecordingClient(FakeClient):
        def __init__(self):
            self.embedded_inputs = []
            self.chat_messages = []

        def embed(self, model, input):
            self.embedded_inputs.append(input)
            return super().embed(model, input)

        def chat(self, model, messages):
            self.chat_messages.append(messages)
            if len(self.chat_messages) == 1:
                return SimpleNamespace(
                    message=SimpleNamespace(content="What is Project Atlas's deadline?")
                )
            return SimpleNamespace(
                message=SimpleNamespace(content="The deadline is 30 June 2027.")
            )

    store = FakeStore()
    client = RecordingClient()
    ingest("atlas.txt", b"Project Atlas deadline: 30 June 2027.", client, store)
    history = [
        {"role": "user", "content": "Who manages Project Atlas?"},
        {"role": "assistant", "content": "Linh Tran."},
    ]

    response, sources = answer("What about its deadline?", history, client, store)

    assert client.embedded_inputs[-1] == "What is Project Atlas's deadline?"
    assert client.chat_messages[-1][-1] == {
        "role": "user",
        "content": "What about its deadline?",
    }
    assert response == "The deadline is 30 June 2027."
    assert sources == [("atlas.txt", 0, "Project Atlas deadline: 30 June 2027.")]


def test_summarize_short_document():
    store = FakeStore()
    client = FakeClient()
    ingest("atlas.txt", b"Project Atlas deadline: 30 June 2027.", client, store)
    document_id = list_documents(store)[0]["id"]

    assert summarize_document(document_id, client, store) == "The policy allows remote work."


def test_summarize_preserves_full_final_response():
    class LongSummaryClient(FakeClient):
        def chat(self, model, messages):
            return SimpleNamespace(message=SimpleNamespace(content="Summary " * 200))

    store = FakeStore()
    client = LongSummaryClient()
    ingest("notes.txt", b"A short document.", client, store)
    document_id = list_documents(store)[0]["id"]

    assert summarize_document(document_id, client, store) == ("Summary " * 200).strip()


def test_summarize_missing_document():
    import pytest

    with pytest.raises(ValueError, match="Document not found"):
        summarize_document("missing", FakeClient(), FakeStore())


def test_summarize_multiple_chunks_in_order_without_other_documents():
    class RecordingClient(FakeClient):
        def __init__(self):
            self.prompts = []

        def chat(self, model, messages):
            self.prompts.append(messages[-1]["content"])
            return SimpleNamespace(message=SimpleNamespace(content="Brief summary."))

    store = FakeStore()
    for index in reversed(range(12)):
        store.records[f"target:{index}"] = {
            "document": f"Part {index} " + "x" * 790,
            "metadata": {"document_id": "target", "source": "target.txt", "page": 0},
        }
    store.records["other:0"] = {
        "document": "Other document content",
        "metadata": {"document_id": "other", "source": "other.txt", "page": 0},
    }
    client = RecordingClient()
    progress_messages = []

    assert summarize_document("target", client, store, progress_messages.append) == "Brief summary."
    assert len(client.prompts) > 1
    assert progress_messages
    assert client.prompts[0].index("Part 0") < client.prompts[0].index("Part 1")
    assert client.prompts[0].startswith("Document excerpts:")
    assert client.prompts[-1].startswith("Partial summaries:")
    assert all("Other document content" not in prompt for prompt in client.prompts)
