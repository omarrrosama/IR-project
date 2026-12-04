"""
ranking.py
==========
Query vector construction and cosine similarity ranking.

Algorithm
---------
1. Build query vector:
   - Tokenize the query text into terms.
   - Compute TF for each query term (how many times it appears in the query).
   - Look up IDF from the document collection.
   - Compute WeightedTF × IDF for each query term.
   - Normalize the query vector.

2. Compute cosine similarity for each matching document:
   Similarity(q, d) = sum( NormQuery[t] × NormDoc[t] for all shared terms )

3. Sort matching documents by similarity score (descending).
   Documents with equal scores are sorted alphabetically by doc_id.

Notes
-----
- Only matching documents (found by the retrieval module) are ranked.
- If a matching document has similarity = 0.0, it is still shown but ranked last.
- The query vector uses the same IDF values as the document collection.
- Zero-length query vectors result in similarity = 0 for all documents.
"""

import math
from tokenizer import tokenize_query
from calculations import compute_idf, compute_df


def _compute_query_vector(query_text: str, index: dict, N: int) -> dict:
    """
    Build a normalized TF-IDF vector for the query.

    Parameters
    ----------
    query_text : str   The query phrase or term(s).
    index      : dict  Positional index (used to get collection IDF).
    N          : int   Total number of documents.

    Returns
    -------
    dict  {term: normalized_tfidf_weight}
    """
    # Tokenize query
    terms = tokenize_query(query_text)
    if not terms:
        return {}

    # Count term frequencies in the query itself
    query_tf = {}
    for term in terms:
        query_tf[term] = query_tf.get(term, 0) + 1

    # Compute IDF from document collection
    df = compute_df(index)
    idf = compute_idf(df, N)

    # Compute weighted TF-IDF for each query term
    query_tfidf = {}
    for term, tf_count in query_tf.items():
        if tf_count > 0:
            wtf = 1 + math.log10(tf_count)
        else:
            wtf = 0.0
        # If the term is not in the collection, IDF = 0 → no contribution
        query_tfidf[term] = wtf * idf.get(term, 0.0)

    # Normalize the query vector
    length = math.sqrt(sum(v ** 2 for v in query_tfidf.values()))
    if length == 0:
        return {term: 0.0 for term in query_tfidf}

    return {term: score / length for term, score in query_tfidf.items()}


def _extract_query_text(parsed_query: dict) -> str:
    """
    Extract the query text to use for vector construction.
    For Boolean queries, use the positive/left clause.
    """
    qtype = parsed_query.get("type")
    if qtype in ("SINGLE_TERM", "PHRASE"):
        return parsed_query["operands"][0] if parsed_query["operands"] else ""
    elif qtype in ("BOOLEAN_AND", "BOOLEAN_AND_NOT", "BOOLEAN_OR"):
        # Clauses before the first exclusion are positive ranking evidence.
        clauses = parsed_query.get("clauses", parsed_query["operands"])
        operators = parsed_query.get("operators", ["AND"] * max(0, len(clauses) - 1))
        positive_clauses = [clauses[0]]
        for operator, clause in zip(operators, clauses[1:]):
            if operator == "AND NOT":
                break
            positive_clauses.append(clause)
        return " ".join(positive_clauses)
    return " ".join(parsed_query.get("operands", []))


def rank_documents(
    parsed_query: dict,
    matching_doc_ids: list,
    norm_tfidf: dict,
    index: dict,
    N: int,
) -> list[dict]:
    """
    Rank the matching documents by cosine similarity to the query.

    Parameters
    ----------
    parsed_query     : dict  Output of query_parser.parse_query()
    matching_doc_ids : list  Document IDs returned by retrieval
    norm_tfidf       : dict  Normalized TF-IDF  {term: {doc_id: float}}
    index            : dict  Positional index
    N                : int   Total number of documents

    Returns
    -------
    list of dicts, sorted by similarity descending:
      [{"doc_id": str, "similarity": float}, ...]
    """
    if not matching_doc_ids:
        return []

    # Build the normalized query vector
    query_text = _extract_query_text(parsed_query)
    query_vector = _compute_query_vector(query_text, index, N)

    if not query_vector:
        # Can't compute similarity → return all matches with score 0
        return [{"doc_id": d, "similarity": 0.0} for d in matching_doc_ids]

    ranked = []
    for doc_id in matching_doc_ids:
        # Compute dot product of query vector and document vector
        similarity = 0.0
        for term, q_score in query_vector.items():
            d_score = norm_tfidf.get(term, {}).get(doc_id, 0.0)
            similarity += q_score * d_score

        ranked.append({"doc_id": doc_id, "similarity": round(similarity, 6)})

    # Sort by similarity descending; ties broken by doc_id ascending
    ranked.sort(key=lambda x: (-x["similarity"], x["doc_id"]))
    return ranked
