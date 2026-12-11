"""Persisted cosine Chroma retrieval, BM25, RRF and cross-encoder ranking."""
import re
from functools import lru_cache
import numpy as np
from app.partd_common import ROOT, read_json, write_json

EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
RERANKER_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"
EMBEDDING_REVISION = "1110a243fdf4706b3f48f1d95db1a4f5529b4d41"
RERANKER_REVISION = "233902d25c440f23af6f7d6e94d2946bac0bee0a"
COLLECTION = "partd_policies"


def tokenize(text):
    return re.findall(r"[a-z0-9]+", text.lower())


def model_source(model, revision):
    """Use the exact cached snapshot when available, including its tokenizer files."""
    from huggingface_hub import snapshot_download
    from huggingface_hub.errors import LocalEntryNotFoundError

    try:
        snapshot = snapshot_download(model, revision=revision, local_files_only=True)
    except LocalEntryNotFoundError:
        return model, revision
    return snapshot, None


@lru_cache(maxsize=1)
def embedding_model():
    from sentence_transformers import SentenceTransformer
    source, revision = model_source(EMBEDDING_MODEL, EMBEDDING_REVISION)
    return SentenceTransformer(source, revision=revision, device="cpu")


@lru_cache(maxsize=1)
def cross_encoder():
    from sentence_transformers import CrossEncoder
    source, revision = model_source(RERANKER_MODEL, RERANKER_REVISION)
    return CrossEncoder(source, revision=revision, device="cpu")


def client():
    import chromadb
    from chromadb.config import Settings
    return chromadb.PersistentClient(path=str(ROOT / "chroma_store"), settings=Settings(anonymized_telemetry=False))


def build_index():
    from langchain_text_splitters import RecursiveCharacterTextSplitter
    policies = read_json("data/help_center.json")
    ids = [p["doc_id"] for p in policies]
    texts = [p["text"] for p in policies]
    strings = [f'{p["doc_id"]}: {p["text"]}' for p in policies]
    assert len(ids) == len(set(ids)) == 18
    splitter = RecursiveCharacterTextSplitter(chunk_size=300, chunk_overlap=0)
    assert all(splitter.split_text(text) == [text] for text in texts + strings)
    vectors = embedding_model().encode(strings, normalize_embeddings=True)
    assert vectors.shape == (18, 384)
    max_error = float(np.max(np.abs(np.linalg.norm(vectors, axis=1) - 1)))
    assert max_error <= 1e-6
    database = client()
    if COLLECTION in [c.name for c in database.list_collections()]:
        database.delete_collection(COLLECTION)
    collection = database.create_collection(COLLECTION, configuration={"hnsw": {"space": "cosine"}})
    collection.add(ids=ids, documents=strings, embeddings=vectors.tolist(),
                   metadatas=[{"category": value.split("-")[1]} for value in ids])
    assert collection.count() == 18
    query = embedding_model().encode(["When is a cancelled order refunded?"], normalize_embeddings=True)
    assert query.shape == (1, 384) and abs(np.linalg.norm(query[0]) - 1) <= 1e-6
    result = collection.query(query_embeddings=query.tolist(), n_results=3, where={"category": "RF"})
    assert all(m["category"] == "RF" for m in result["metadatas"][0])
    evidence = {"collection": COLLECTION, "count": collection.count(), "space": "cosine",
                "embedding_model": EMBEDDING_MODEL, "dimension": 384,
                "max_unit_norm_error": max_error, "max_text_length": max(map(len, texts)),
                "max_indexed_length": max(map(len, strings)), "chunk_size": 300,
                "text_chunks": sum(len(splitter.split_text(t)) for t in texts),
                "indexed_chunks": sum(len(splitter.split_text(t)) for t in strings),
                "filtered_query": "When is a cancelled order refunded?",
                "filtered_results": [{"doc_id": doc, "similarity": 1 - distance, "category": meta["category"]}
                                     for doc, distance, meta in zip(result["ids"][0], result["distances"][0], result["metadatas"][0])]}
    write_json("reports/partD_index.json", evidence)
    return evidence


class Retriever:
    def __init__(self):
        from rank_bm25 import BM25Okapi
        self.policies = read_json("data/help_center.json")
        self.ids = [p["doc_id"] for p in self.policies]
        self.strings = [f'{p["doc_id"]}: {p["text"]}' for p in self.policies]
        self.by_id = dict(zip(self.ids, self.strings))
        self.bm25 = BM25Okapi([tokenize(t) for t in self.strings])
        self.collection = client().get_collection(COLLECTION)
        assert self.collection.count() == len(self.ids)
        stored = self.collection.get(include=["documents"])
        assert dict(zip(stored["ids"], stored["documents"])) == self.by_id, "Rebuild stale index"

    def dense(self, question, category=None):
        vector = embedding_model().encode([question], normalize_embeddings=True)
        assert vector.shape == (1, 384) and abs(np.linalg.norm(vector[0]) - 1) <= 1e-6
        kwargs = {"where": {"category": category}} if category else {}
        result = self.collection.query(query_embeddings=vector.tolist(), n_results=18, **kwargs)
        scores = [(doc, float(1 - distance)) for doc, distance in zip(result["ids"][0], result["distances"][0])]
        return sorted(scores, key=lambda item: (-item[1], item[0]))[:10]

    def rankings(self, question):
        dense = self.dense(question)
        scores = self.bm25.get_scores(tokenize(question))
        bm25 = sorted([(doc, float(score)) for doc, score in zip(self.ids, scores) if score > 0],
                      key=lambda item: (-item[1], item[0]))[:10]
        fused = {}
        for ranking in (dense, bm25):
            for rank, (doc, _) in enumerate(ranking, 1):
                fused[doc] = fused.get(doc, 0) + 1 / (60 + rank)
        hybrid = sorted(fused.items(), key=lambda item: (-item[1], item[0]))[:10]
        rerank_scores = cross_encoder().predict([(question, self.by_id[doc]) for doc, _ in hybrid])
        reranked = sorted([(item[0], float(score)) for item, score in zip(hybrid, rerank_scores)],
                          key=lambda item: (-item[1], item[0]))
        return {"dense": dense, "bm25": bm25, "hybrid": hybrid, "reranked": reranked}


@lru_cache(maxsize=1)
def get_retriever():
    return Retriever()
