"""
acl.py: who may read what. Everything here fails closed.

data/acl.json holds the group names, which groups each user belongs to, and the
groups that may read each document. Ingestion stores a document's groups on every
chunk, and every search filters on them inside Qdrant.

  public   every valid principal can read it
  admin    reads every group; expanded to the full list, so an admin query still
           carries a filter and "no filter" never means "everything"
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from functools import lru_cache

from qdrant_client import models

from grounded.config import settings

PUBLIC, ADMIN = "public", "admin"
GROUPS_FIELD = "groups"                 # the payload field on every point


class AccessError(RuntimeError):
    """A chunk reached a stage where it should have been filtered out, or a filter is missing."""


@dataclass(frozen=True)
class Principal:
    user_id: str
    groups: frozenset[str]


@lru_cache(maxsize=1)
def load_acl() -> dict:
    """data/acl.json, checked: every user and document names at least one known group."""
    acl = json.loads(settings.acl_path.read_text())
    known = set(acl["groups"])
    if not {PUBLIC, ADMIN} <= known:
        raise ValueError(f"{settings.acl_path} must define the groups {PUBLIC} and {ADMIN}")
    for kind in ("principals", "documents"):
        for name, groups in acl[kind].items():
            if not isinstance(groups, list) or not groups or not all(g in known for g in groups):
                raise ValueError(f"{settings.acl_path}: {kind} '{name}' needs a list of known groups, got {groups}")
    return acl


def principal_named(user_id: str) -> Principal:
    """A user from the file, for the eval runner. Unknown names raise, so a typo cannot score 0 quietly."""
    users = load_acl()["principals"]
    if user_id not in users:
        raise ValueError(f"Unknown principal '{user_id}'. Known: {', '.join(users)}")
    return Principal(user_id, frozenset(users[user_id]))


def allowed_groups(principal: object) -> list[str]:
    """
    The groups this principal may search. Empty, meaning no access at all, if the
    principal is missing or malformed, if the user is unknown, or if it claims any
    group the file does not give that user.
    """
    if not isinstance(principal, Principal) or not isinstance(principal.user_id, str):
        return []
    claimed = principal.groups
    if not isinstance(claimed, (frozenset, set, list, tuple)) or not claimed:
        return []                       # a plain string would be read letter by letter
    if not all(isinstance(g, str) for g in claimed):
        return []
    acl = load_acl()
    if not set(claimed) <= set(acl["principals"].get(principal.user_id, [])):
        return []
    return sorted(acl["groups"]) if ADMIN in claimed else sorted({PUBLIC, *claimed})


def document_groups(doc_id: str) -> list[str]:
    """The groups that may read a document. Raises if it is not listed: there is no default."""
    documents = load_acl()["documents"]
    if doc_id not in documents:
        raise ValueError(f"{doc_id} is not in {settings.acl_path}. Add it before indexing.")
    return documents[doc_id]


def acl_filter(groups: list[str]) -> models.Filter:
    """Matches chunks that list at least one of these groups."""
    if not groups:
        raise AccessError("refusing to build a filter without groups")
    return models.Filter(must=[models.FieldCondition(key=GROUPS_FIELD, match=models.MatchAny(any=groups))])


def require_filter(allowed: object) -> models.Filter:
    """Qdrant reads None as "no filter", so the searches refuse anything that is not a real one."""
    if not isinstance(allowed, models.Filter) or not allowed.must:
        raise AccessError("a search needs an access filter")
    return allowed


def check_readable(chunks: list[dict], groups: list[str]) -> None:
    """A tripwire, not the filter. It stops the request instead of hiding the bug by dropping chunks."""
    for chunk in chunks:
        if not set(chunk.get(GROUPS_FIELD) or []) & set(groups):
            raise AccessError(f"chunk {chunk.get('chunk_id')} is outside the principal's groups")
