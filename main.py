"""Shop Support RAG.

Answers customer questions from company policy documents.

Pipeline:
  PDFs / text files -> token chunks -> MiniLM embeddings -> Pinecone
  question -> embedding -> top-k chunks -> Gemini answer with sources

The web demo in index.html runs the same idea over sample policies so the
project can be tried without API keys. This script is the real pipeline.
"""

from __future__ import annotations

import argparse
import hashlib
import os
import sys
import time
from pathlib import Path

KNOWLEDGE_DIR = Path(os.getenv("KNOWLEDGE_DIR", "knowledge"))
INDEX_NAME = os.getenv("PINECONE_INDEX_NAME", "shop-support")
NAMESPACE = os.getenv("PINECONE_NAMESPACE", "policies")
EMBEDDING_DIMENSIONS = 384  # all-MiniLM-L6-v2
CHAT_MODEL = os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite")
CHUNK_SIZE = 300
TOP_K = 4
PINECONE_CLOUD = os.getenv("PINECONE_CLOUD", "aws")
PINECONE_REGION = os.getenv("PINECONE_REGION", "us-east-1")
NO_ANSWER = "I don't have that information in the company documents."


def require_key(name: str) -> str:
    value = os.getenv(name)
    if not value:
        raise RuntimeError(f"Set {name} before running the program.")
    return value


# --- chunking (no heavy imports, unit-tested) -----------------------------

def split_into_chunks(text: str, chunk_size: int = CHUNK_SIZE) -> list[str]:
    """Split text into chunks of roughly chunk_size tokens.

    Uses tiktoken when installed, falls back to word chunks so the module
    stays importable and testable without the full dependency set.
    """
    try:
        import tiktoken

        tokens = tiktoken.get_encoding("cl100k_base").encode(text)
        decode = tiktoken.get_encoding("cl100k_base").decode
        pieces = [decode(tokens[i : i + chunk_size]) for i in range(0, len(tokens), chunk_size)]
    except ImportError:
        words = text.split()
        pieces = [" ".join(words[i : i + chunk_size]) for i in range(0, len(words), chunk_size)]
    return [piece.strip() for piece in pieces if piece.strip()]


def stable_id(source: str, chunk_number: int, text: str) -> str:
    raw = f"{source}:{chunk_number}:{text}"
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def read_knowledge_base(directory: Path = KNOWLEDGE_DIR) -> list[dict]:
    if not directory.is_dir():
        raise RuntimeError(f"Knowledge directory not found: {directory}")

    chunks: list[dict] = []
    for path in sorted(directory.iterdir()):
        if path.suffix.lower() == ".pdf":
            from pypdf import PdfReader

            text = "\n".join(page.extract_text() or "" for page in PdfReader(path).pages)
        elif path.suffix.lower() in {".txt", ".md"}:
            text = path.read_text(encoding="utf-8")
        else:
            continue
        for number, chunk_text in enumerate(split_into_chunks(text)):
            chunks.append({"text": chunk_text, "source": path.name, "chunk": number})
    return chunks


def build_prompt(question: str, context_parts: list[str]) -> str:
    context = "\n\n".join(context_parts)
    return (
        "You are a customer support assistant for an e-commerce company.\n"
        "Answer using ONLY the company information below.\n"
        f'If the answer is not there, say: "{NO_ANSWER}"\n\n'
        f"COMPANY INFORMATION\n{context}\n\n"
        f"QUESTION: {question}\n\nANSWER:"
    )


# --- Pinecone + embeddings -------------------------------------------------

class RagPipeline:
    def __init__(self) -> None:
        from pinecone import Pinecone
        from sentence_transformers import SentenceTransformer

        self.pinecone = Pinecone(api_key=require_key("PINECONE_API_KEY"))
        self.embedder = SentenceTransformer("all-MiniLM-L6-v2")
        self.index = self.pinecone.index(INDEX_NAME)

    def ensure_index(self) -> None:
        existing = {idx["name"] for idx in self.pinecone.list_indexes()}
        if INDEX_NAME not in existing:
            print(f"Creating Pinecone index '{INDEX_NAME}' ({EMBEDDING_DIMENSIONS}-dim)...")
            self.pinecone.indexes.create(
                name=INDEX_NAME,
                schema={
                    "fields": {
                        "vector": {
                            "type": "dense_vector",
                            "dimension": EMBEDDING_DIMENSIONS,
                            "metric": "cosine",
                        }
                    }
                },
                deployment={
                    "deployment_type": "managed",
                    "cloud": PINECONE_CLOUD,
                    "region": PINECONE_REGION,
                },
            )
        for _ in range(120):
            desc = self.pinecone.describe_index(INDEX_NAME)
            state = getattr(desc.status, "state", None)
            if not state and isinstance(desc.status, dict):
                state = desc.status.get("state")
            if state in ("Ready", "ready"):
                return
            time.sleep(5)
        raise RuntimeError(f"Index '{INDEX_NAME}' did not become ready in time.")

    def ingest(self) -> int:
        chunks = read_knowledge_base()
        if not chunks:
            print(f"No documents found in {KNOWLEDGE_DIR}")
            return 0
        batch_size = 100
        for start in range(0, len(chunks), batch_size):
            batch = chunks[start : start + batch_size]
            embeddings = self.embedder.encode(
                [c["text"] for c in batch], normalize_embeddings=True
            )
            documents = [
                {
                    "_id": stable_id(c["source"], c["chunk"], c["text"]),
                    "vector": embedding.tolist(),
                    "source": c["source"],
                    "chunk": c["chunk"],
                    "text": c["text"],
                }
                for c, embedding in zip(batch, embeddings)
            ]
            self.index.documents.upsert(namespace=NAMESPACE, documents=documents)
            print(f"Upserted {len(documents)} chunks...")
        return len(chunks)

    def answer(self, question: str, top_k: int = TOP_K) -> dict:
        query_embedding = self.embedder.encode(question, normalize_embeddings=True)
        # Document-schema indexes search through the documents API:
        # POST /namespaces/{namespace}/documents/search
        result = self.index.documents.search(
            namespace=NAMESPACE,
            score_by=[
                {
                    "type": "dense_vector",
                    "field": "vector",
                    "values": query_embedding.tolist(),
                }
            ],
            top_k=top_k,
            include_fields=["source", "chunk", "text"],
        )
        matches = getattr(result, "matches", None)
        if matches is None and isinstance(result, dict):
            matches = result.get("matches", [])

        sources, context_parts = [], []
        for match in matches or []:
            fields = match if isinstance(match, dict) else vars(match)
            text = fields.get("text")
            if text:
                context_parts.append(text)
                sources.append(
                    {"source": fields.get("source"), "chunk": fields.get("chunk")}
                )

        if not context_parts:
            return {"answer": NO_ANSWER, "sources": []}

        import google.genai as genai

        client = genai.Client(api_key=require_key("GOOGLE_API_KEY"))
        response = client.models.generate_content(
            model=CHAT_MODEL, contents=build_prompt(question, context_parts)
        )
        return {"answer": response.text or NO_ANSWER, "sources": sources}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Shop Support RAG")
    parser.add_argument("question", nargs="*", help="Customer question")
    parser.add_argument("--ingest", action="store_true", help="Load documents into Pinecone first")
    parser.add_argument("--top-k", type=int, default=TOP_K)
    args = parser.parse_args(argv)

    pipeline = RagPipeline()
    pipeline.ensure_index()
    if args.ingest:
        print(f"Loaded {pipeline.ingest()} knowledge chunks.")

    question = " ".join(args.question) or "What is the return policy?"
    result = pipeline.answer(question, top_k=args.top_k)
    print(result["answer"])
    for source in result["sources"]:
        print(f"  source: {source['source']} (chunk {source['chunk']})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
