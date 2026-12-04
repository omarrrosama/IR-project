"""
retrieval.py
============
Document retrieval for all query types using the Positional Index.

Retrieval methods
-----------------
1. single_term_search   — find documents containing a term
2. phrase_search        — find documents where terms are consecutive (position-verified)
3. boolean_and          — intersection of two phrase/term result sets
4. boolean_and_not      — first set MINUS second set

Phrase search algorithm
-----------------------
Given phrase "machine learning" (terms: ["machine", "learning"]):

For each document d that contains "machine":
  For each start position p of "machine" in d:
    Check whether "learning" appears at position p+1 in d.
    If yes, record this as a phrase match starting at position p.

This guarantees that the phrase occurs consecutively and in the correct order.
Simple document intersection (without position checking) is NOT used.
"""

from tokenizer import tokenize_query


# ── Single-term search ────────────────────────────────────────────────────────

def single_term_search(term: str, index: dict) -> dict:
    """
    Find all documents that contain a single term.

    Parameters
    ----------
    term  : str   The search term (should be pre-lowercased).
    index : dict  Positional index.

    Returns
    -------
    dict  {doc_id: {"tf": int, "positions": [int, ...]}}
    or empty dict if term not found.
    """
    term = term.lower().strip()
    postings = index.get(term, {})
    result = {}
    for doc_id, positions in postings.items():
        result[doc_id] = {
            "tf": len(positions),
            "positions": positions,
        }
    return result


# ── Phrase search ─────────────────────────────────────────────────────────────

def phrase_search(phrase: str, index: dict) -> dict:
    """
    Find all documents that contain the given phrase (consecutive terms,
    correct order, verified using positional information).

    Parameters
    ----------
    phrase : str   E.g. "machine learning"
    index  : dict  Positional index.

    Returns
    -------
    dict  {doc_id: {"start_positions": [int, ...], "term_count": int}}
    """
    # Tokenize the phrase into individual terms
    terms = tokenize_query(phrase)

    if not terms:
        return {}

    # Single-word phrase → delegate to single-term search
    if len(terms) == 1:
        single_result = single_term_search(terms[0], index)
        return {
            doc_id: {
                "start_positions": info["positions"],
                "term_count": 1,
            }
            for doc_id, info in single_result.items()
        }

    # Multi-word phrase: use positional verification
    # Start with documents that contain the FIRST term
    first_term = terms[0]
    first_postings = index.get(first_term, {})

    if not first_postings:
        return {}

    result = {}

    for doc_id, start_positions in first_postings.items():
        phrase_starts = []

        for start_pos in start_positions:
            # Check whether all subsequent terms appear at consecutive positions
            phrase_found = True
            for offset, next_term in enumerate(terms[1:], start=1):
                expected_pos = start_pos + offset
                next_postings = index.get(next_term, {})
                positions_in_doc = next_postings.get(doc_id, [])

                if expected_pos not in positions_in_doc:
                    phrase_found = False
                    break

            if phrase_found:
                phrase_starts.append(start_pos)

        if phrase_starts:
            result[doc_id] = {
                "start_positions": phrase_starts,
                "term_count": len(terms),
            }

    return result


# ── Boolean AND ───────────────────────────────────────────────────────────────

def boolean_and(phrase1: str, phrase2: str, index: dict) -> dict:
    """
    Return documents that contain BOTH phrase1 AND phrase2.

    Parameters
    ----------
    phrase1 : str
    phrase2 : str
    index   : dict

    Returns
    -------
    dict  {doc_id: {"phrase1": info, "phrase2": info}}
    """
    results1 = phrase_search(phrase1, index)
    results2 = phrase_search(phrase2, index)

    # Intersection: documents present in both results
    common_docs = set(results1.keys()) & set(results2.keys())

    return {
        doc_id: {
            "phrase1": results1[doc_id],
            "phrase2": results2[doc_id],
        }
        for doc_id in common_docs
    }


# ── Boolean AND NOT ───────────────────────────────────────────────────────────

def boolean_and_not(phrase1: str, phrase2: str, index: dict) -> dict:
    """
    Return documents that contain phrase1 but NOT phrase2.

    Parameters
    ----------
    phrase1 : str   Positive clause (must be present)
    phrase2 : str   Negative clause (must NOT be present)
    index   : dict

    Returns
    -------
    dict  {doc_id: {"phrase1": info}}
    """
    results1 = phrase_search(phrase1, index)
    results2 = phrase_search(phrase2, index)

    # Difference: documents in results1 that are NOT in results2
    excluded_docs = set(results2.keys())

    return {
        doc_id: {"phrase1": results1[doc_id]}
        for doc_id in results1
        if doc_id not in excluded_docs
    }


def boolean_query(clauses: list[str], operators: list[str], index: dict) -> dict:
    """Evaluate a left-to-right chain of AND, OR, and AND NOT operators."""
    if not clauses or len(operators) != len(clauses) - 1:
        return {}

    clause_results = [phrase_search(clause, index) for clause in clauses]
    selected = set(clause_results[0])
    for operator, clause_result in zip(operators, clause_results[1:]):
        if operator == "AND":
            selected.intersection_update(clause_result)
        elif operator == "OR":
            selected.update(clause_result)
        elif operator == "AND NOT":
            selected.difference_update(clause_result)
        else:
            return {}

    matches = {}
    for doc_id in selected:
        info = {f"clause{i + 1}": result[doc_id]
                for i, result in enumerate(clause_results) if doc_id in result}
        # Preserve the result keys used by the existing UI and CLI for two-clause queries.
        if clauses and doc_id in clause_results[0]:
            info["phrase1"] = clause_results[0][doc_id]
        if len(clauses) >= 2 and operators[0] == "AND" and doc_id in clause_results[1]:
            info["phrase2"] = clause_results[1][doc_id]
        matches[doc_id] = info
    return matches


# ── Dispatch ──────────────────────────────────────────────────────────────────

def execute_query(parsed_query: dict, index: dict) -> dict:
    """
    Execute a parsed query and return the retrieval result.

    Parameters
    ----------
    parsed_query : dict   Output of query_parser.parse_query()
    index        : dict   Positional index

    Returns
    -------
    dict with keys:
      "type"       → query type string
      "matches"    → retrieval result dict (structure depends on type)
      "doc_ids"    → sorted list of matching document IDs
      "error"      → str or None
    """
    qtype = parsed_query.get("type")

    if qtype == "ERROR":
        return {
            "type": qtype,
            "matches": {},
            "doc_ids": [],
            "error": parsed_query.get("error_message", "Unknown query error"),
        }

    if qtype == "SINGLE_TERM":
        term = parsed_query["operands"][0]
        matches = single_term_search(term, index)

    elif qtype == "PHRASE":
        phrase = parsed_query["operands"][0]
        matches = phrase_search(phrase, index)

    elif qtype == "BOOLEAN_AND":
        clauses = parsed_query.get("clauses", parsed_query.get("operands", []))
        operators = parsed_query.get("operators", ["AND"] * max(0, len(clauses) - 1))
        matches = boolean_query(clauses, operators, index)

    elif qtype == "BOOLEAN_AND_NOT":
        clauses = parsed_query.get("clauses", parsed_query.get("operands", []))
        operators = parsed_query.get("operators", ["AND NOT"])
        matches = boolean_query(clauses, operators, index)

    elif qtype == "BOOLEAN_OR":
        clauses = parsed_query.get("clauses", parsed_query.get("operands", []))
        operators = parsed_query.get("operators", ["OR"] * max(0, len(clauses) - 1))
        matches = boolean_query(clauses, operators, index)

    else:
        return {
            "type": qtype,
            "matches": {},
            "doc_ids": [],
            "error": f"Unknown query type: {qtype}",
        }

    # Sort matching doc IDs numerically
    doc_ids = sorted(matches.keys(), key=lambda d: int(d[1:]))

    return {
        "type": qtype,
        "matches": matches,
        "doc_ids": doc_ids,
        "error": None,
    }
