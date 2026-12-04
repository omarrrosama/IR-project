"""Unicode-aware tokenization for the positional index and query parser.

Design decisions: terms are lowercased through Unicode case-folding, stop
words are kept for phrase positions, positions are 1-based, and words are not
stemmed. Hyphens inside words remain part of the token.
"""

import unicodedata


def _normalize_token(raw: str) -> str:
    """Normalize a token and strip punctuation only from its edges."""
    token = unicodedata.normalize("NFKC", raw).casefold()
    # Ignore Arabic vowel marks and other non-spacing marks so diacritics do
    # not prevent a query from matching an unvowelled document (or vice versa).
    token = "".join(
        char for char in token if unicodedata.category(char) not in {"Mn", "Me"}
    )

    start = 0
    end = len(token)
    while start < end and unicodedata.category(token[start])[0] not in {"L", "N"}:
        start += 1
    while end > start and unicodedata.category(token[end - 1])[0] not in {"L", "N"}:
        end -= 1
    token = token[start:end]

    return token


def tokenize(text: str) -> list[tuple[str, int]]:
    """Return normalized (token, 1-based position) pairs from text."""
    if not text or not text.strip():
        return []

    tokens_with_positions = []
    for raw in text.split():
        token = _normalize_token(raw)
        if token:
            tokens_with_positions.append((token, len(tokens_with_positions) + 1))
    return tokens_with_positions


def tokenize_query(query_text: str) -> list[str]:
    """Tokenize a query with the same normalization used for documents."""
    return [token for token, _ in tokenize(query_text)]
