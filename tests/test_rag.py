from types import SimpleNamespace

from rag import NO_ANSWER, answer, chunks, extract, ingest


class FakeClient:
    def embed(self, model, input):
        values = input if isinstance(input, list) else [input]
        return SimpleNamespace(embeddings=[[1.0, 0.0] for _ in values])

    def chat(self, model, messages):
        return SimpleNamespace(message=SimpleNamespace(content="The policy allows remote work."))


class FakeStore:
    def __init__(self):
        self.documents = []
        self.metadatas = []

    def upsert(self, ids, documents, metadatas, embeddings):
        self.documents = documents
        self.metadatas = metadatas

    def count(self):
        return len(self.documents)

    def query(self, **kwargs):
        return {"documents": [self.documents], "metadatas": [self.metadatas], "distances": [[0.1] * len(self.documents)]}


def test_extract_and_chunk():
    assert extract("notes.md", b"# Policy\nRemote work")[0][0].endswith("Remote work")
    assert extract("notes.txt", b"hello") == [("hello", None)]
    assert len(chunks("a" * 2000)) > 1


def test_ingest_and_answer():
    store = FakeStore()
    client = FakeClient()
    assert ingest("policy.txt", b"Remote work is allowed.", client, store) == 1
    assert store.metadatas == [{"source": "policy.txt", "page": 0}]
    response, sources = answer("What is the policy?", client=client, store=store)
    assert "remote work" in response.lower()
    assert sources == [("policy.txt", 0)]


def test_no_documents():
    assert answer("Unrelated question", client=FakeClient(), store=FakeStore()) == (NO_ANSWER, [])
