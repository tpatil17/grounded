"""
bm25.py: turn text into BM25 sparse vectors.

BM25 scores a chunk by summing, over the question's words:

    IDF(word)  x  tf * (k1 + 1) / (tf + k1 * (1 - b + b * length / average length))

The right hand part depends only on the chunk, so it is computed at ingestion
and stored as the chunk's sparse vector. IDF depends on the whole collection, so
Qdrant multiplies it in at query time (Modifier.IDF). The question's vector is
just 1 per distinct word, which makes the dot product equal the BM25 score.
"""

from __future__ import annotations

import hashlib
import re
from collections import Counter
from functools import lru_cache

import snowballstemmer

from grounded.config import settings

STOPWORDS = frozenset(
    "a an and are as at be but by did do does for from had has have how if in into is it its of on "
    "or our such that the their then there these they this to was we were what which will with you your".split())

_COMMA_IN_NUMBER = re.compile(r"(?<=\d) ?,(?=\d{3}\b)")       # 331,839 and the PDF damage "331 ,839"
_POSSESSIVE = re.compile(r"'s\b")
_FISCAL_YEAR = re.compile(r"\bfy\s?'?(\d{4}|\d{2})\b")        # FY2022, FY22
_TOKEN = re.compile(r"\d+(?:\.\d+)+|[^\W_]+")                 # 4.5 stays whole; all else splits on punctuation
_stemmer = snowballstemmer.stemmer("english")


@lru_cache(maxsize=None)
def _stem(word: str) -> str:
    """Never touches a token with a digit in it, so 331839 and 3m stay exact."""
    return word if any(c.isdigit() for c in word) else _stemmer.stemWord(word)


def tokenize(text: str) -> list[str]:
    """The same rules for chunks and questions, otherwise they would not match."""
    text = text.lower().replace("\u2019", "'")
    text = _POSSESSIVE.sub("", text)
    text = _COMMA_IN_NUMBER.sub("", text)
    text = _FISCAL_YEAR.sub(lambda m: f"fiscal {m[1] if len(m[1]) == 4 else '20' + m[1]}", text)
    return [_stem(t) for t in _TOKEN.findall(text) if t not in STOPWORDS]


def term_id(token: str) -> int:
    """A fixed 32 bit number per token, so no vocabulary file has to be kept in sync."""
    return int.from_bytes(hashlib.blake2b(token.encode(), digest_size=4).digest(), "big")


def chunk_vector(tokens: list[str], average_length: float) -> dict[int, float]:
    k1, b = settings.bm25_k1, settings.bm25_b
    length_penalty = k1 * (1 - b + b * len(tokens) / average_length)
    return {term: tf * (k1 + 1) / (tf + length_penalty)
            for term, tf in Counter(map(term_id, tokens)).items()}


def question_vector(question: str) -> dict[int, float]:
    return {term_id(t): 1.0 for t in tokenize(question)}
