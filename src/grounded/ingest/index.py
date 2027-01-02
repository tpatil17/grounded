"""
index.py: the whole ingestion pipeline. Parse, chunk, embed, store in Qdrant.

Each point holds one chunk with its dense vector and its BM25 sparse vector, so
a payload filter applies to both searches in the same way. It also holds the
groups that may read it, from data/acl.json. A document missing from that file
stops the run.

Run with `make ingest`. It rebuilds the collection from scratch every time, so
the index always matches the config. Embeddings are cached, so a rebuild with
the same chunks is free.

  python -m grounded.ingest.index                 print the cost, then stop
  python -m grounded.ingest.index --yes           do it
  python -m grounded.ingest.index --chunks-only   stop after writing the chunks file
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from dataclasses import asdict
from multiprocessing import Pool
from pathlib import Path

import tiktoken
from qdrant_client import QdrantClient, models

from grounded.config import settings
from grounded.generate.prompt import full_text
from grounded.ingest import chunk_structured, parse_naive, parse_notes, parse_structured
from grounded.ingest.chunk import Chunk, chunk_document
from grounded.llm.embeddings import embed, uncached
from grounded.retrieve.acl import GROUPS_FIELD, PUBLIC, document_groups
from grounded.retrieve.bm25 import chunk_vector, term_id, tokenize

UPSERT_BATCH = 256


def load_filings() -> list[dict]:
    """Every filing in both manifests, in a fixed order."""
    filings = [rec for path in settings.manifest_paths for rec in json.loads(path.read_text())]
    return sorted(filings, key=lambda rec: rec["doc_id"])


def load_notes() -> list[dict]:
    """The fictional internal notes, in a fixed order."""
    return sorted(json.loads(settings.internal_manifest_path.read_text()), key=lambda rec: rec["doc_id"])


def chunk_note(note: dict) -> list[Chunk]:
    """The same chunkers as the filings."""
    parsed = parse_notes.parse(note["doc_id"], Path(note["local_path"]))
    if settings.chunker == "structure":
        return chunk_structured.chunk_filing(parsed, note)
    return chunk_document(parse_structured.as_plain_doc(parsed), settings.chunk_tokens,
                          settings.chunk_overlap, settings.chunk_tokenizer)


def parse_and_chunk(filing: dict) -> list[Chunk]:
    logging.getLogger("pypdf").setLevel(logging.ERROR)   # silence font warnings
    doc_id, path = filing["doc_id"], Path(filing["local_path"])
    if settings.chunker == "structure":
        return chunk_structured.chunk_filing(parse_structured.parse(doc_id, path), filing)
    if settings.parser == "structured":
        doc = parse_structured.as_plain_doc(parse_structured.parse(doc_id, path))
    else:
        doc = parse_naive.parse(doc_id, path)
    return chunk_document(doc, settings.chunk_tokens, settings.chunk_overlap,
                          settings.chunk_tokenizer)


def build_chunks() -> list[Chunk]:
    filings = load_filings()
    with Pool(settings.parse_workers) as pool:
        per_filing = pool.map(parse_and_chunk, filings, chunksize=1)
    for filing, chunks in zip(filings, per_filing):
        if not chunks:
            raise RuntimeError(f"No text extracted from {filing['doc_id']}")
    return [chunk for chunks in per_filing for chunk in chunks]


def sparse_vectors(chunks: list[Chunk]) -> list[models.SparseVector]:
    tokenized = [tokenize(full_text(asdict(c))) for c in chunks]
    # Every stored weight depends on this average. Counting private chunks would let one
    # team's notes change another team's scores, so only public ones are counted.
    public = [len(t) for t, c in zip(tokenized, chunks) if PUBLIC in document_groups(c.doc_id)]
    average_length = sum(public) / len(public)
    words = {t for tokens in tokenized for t in tokens}
    collisions = len(words) - len({term_id(w) for w in words})
    print(f"BM25: {len(words):,} distinct tokens, {collisions} hash collisions, "
          f"{average_length:.1f} tokens per public chunk on average")
    weights = [chunk_vector(tokens, average_length) for tokens in tokenized]
    return [models.SparseVector(indices=list(w), values=list(w.values())) for w in weights]


def write_jsonl(path: Path, chunks: list[Chunk]) -> None:
    with path.open("w") as f:
        f.writelines(json.dumps(asdict(c)) + "\n" for c in chunks)


def store(chunks: list[Chunk], vectors, sparse: list[models.SparseVector], name: str) -> None:
    client = QdrantClient(url=settings.qdrant_url, timeout=60)
    if client.collection_exists(name):
        client.delete_collection(name)
    client.create_collection(
        name,
        vectors_config=models.VectorParams(size=settings.embedding_dim, distance=models.Distance.COSINE),
        sparse_vectors_config={
            settings.sparse_vector_name: models.SparseVectorParams(modifier=models.Modifier.IDF)},
    )
    client.create_payload_index(name, GROUPS_FIELD, models.PayloadSchemaType.KEYWORD, wait=True)
    for i in range(0, len(chunks), UPSERT_BATCH):
        client.upsert(name, wait=True, points=[
            models.PointStruct(id=i + j, vector={
                "": vectors[i + j].tolist(),                 # "" is the default, unnamed vector
                settings.sparse_vector_name: sparse[i + j],
            }, payload={**asdict(chunk), GROUPS_FIELD: document_groups(chunk.doc_id)})
            for j, chunk in enumerate(chunks[i:i + UPSERT_BATCH])
        ])
    stored = client.count(name, exact=True).count
    if stored != len(chunks):
        raise RuntimeError(f"Qdrant holds {stored} chunks, expected {len(chunks)}")


def main() -> int:
    ap = argparse.ArgumentParser(description="Parse, chunk, embed and index the filings.")
    ap.add_argument("--yes", action="store_true", help="approve the embedding cost")
    ap.add_argument("--chunks-only", action="store_true")
    args = ap.parse_args()

    for record in load_filings() + load_notes():
        document_groups(record["doc_id"])      # stop before the slow part if one is missing
    filings = build_chunks()
    notes = [chunk for note in load_notes() for chunk in chunk_note(note)]
    chunks = filings + notes                   # notes last, so the filings keep their point ids
    settings.processed_dir.mkdir(parents=True, exist_ok=True)
    for path, part in ((settings.chunks_path, filings), (settings.notes_path, notes)):
        write_jsonl(path, part)
        print(f"{len(part)} chunks from {len({c.doc_id for c in part})} documents -> {path}")
    if args.chunks_only:
        return 0

    enc = tiktoken.get_encoding(settings.chunk_tokenizer)
    texts = [full_text(asdict(c)) for c in chunks]
    missing = uncached(texts)
    tokens = sum(len(t) for t in enc.encode_batch(missing, disallowed_special=()))
    print(f"To embed: {len(missing)} chunks, {tokens:,} tokens, "
          f"about ${settings.cost(settings.embedding_model, tokens):.2f}")
    if missing and not args.yes:
        print("Nothing was sent. Run again with --yes to approve the cost.")
        return 1

    store(chunks, embed(texts), sparse_vectors(chunks), settings.index_name)
    print(f"Indexed {len(chunks)} chunks in Qdrant collection '{settings.index_name}'")
    return 0


if __name__ == "__main__":
    sys.exit(main())
