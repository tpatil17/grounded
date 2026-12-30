"""prompt.py: the text sent to the answer model."""

from __future__ import annotations

NOT_FOUND = "NOT FOUND IN THE DOCUMENTS"

SYSTEM = f"""You answer questions about companies' 10-K filings using only the passages provided.

Rules:
- Use only facts stated in the passages. Do not use outside knowledge.
- After each claim, cite the passage it came from by its ID in square brackets, for example [AAPL_2026:0042]. Cite one ID per pair of brackets.
- Check that the passage is about the company and fiscal year in the question. A passage ID starts with the company and year of its filing.
- Keep the answer short: one to three sentences, or a short list if the question asks for several points.
- If the passages do not contain the answer, reply with exactly this and nothing else: {NOT_FOUND}"""


def full_text(chunk: dict) -> str:
    """What every model reads: the context line, if the chunk has one, then the text."""
    return f"{chunk['context']}\n{chunk['text']}" if chunk.get("context") else chunk["text"]


def format_passages(chunks: list[dict]) -> str:
    return "\n\n".join(f"[{c['chunk_id']}]\n{full_text(c)}" for c in chunks)


def build_user_prompt(question: str, chunks: list[dict]) -> str:
    return f"Passages:\n\n{format_passages(chunks)}\n\nQuestion: {question}"
