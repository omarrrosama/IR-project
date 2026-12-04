"""
positional_index.py
===================
Orchestrates building, displaying, and querying the Positional Index.

The Positional Index structure:
  {
    "term": {
      "d1": [1, 4, 8],   ← positions where "term" appears in document d1
      "d2": [2, 6]
    },
    ...
  }

Positions are 1-based (first word = position 1).
"""

from spark_engine import build_positional_index_spark


def build_index(doc_texts: dict) -> tuple[dict, str | None]:
    """
    Build the Positional Index using PySpark.

    Parameters
    ----------
    doc_texts : dict  {doc_id: text_string}

    Returns
    -------
    index : dict  {term: {doc_id: [positions]}}
    error : str or None
    """
    return build_positional_index_spark(doc_texts)


def get_vocabulary(index: dict) -> list[str]:
    """Return all terms in the index, sorted alphabetically."""
    return sorted(index.keys())


def get_all_doc_ids(index: dict) -> list[str]:
    """Return all unique document IDs present in the index, sorted."""
    doc_ids = set()
    for postings in index.values():
        doc_ids.update(postings.keys())
    return sorted(doc_ids, key=lambda d: int(d[1:]))  # sort d1 < d2 < d10


def format_index_for_display(index: dict, max_terms: int = 200) -> str:
    """
    Return a human-readable string representation of the Positional Index.

    Parameters
    ----------
    index : dict  The positional index.
    max_terms : int  Limit output to this many terms (for very large indexes).

    Returns
    -------
    str
    """
    if not index:
        return "(Index is empty)"

    lines = []
    terms = sorted(index.keys())
    shown = terms[:max_terms]

    for term in shown:
        postings = index[term]
        # Sort by doc_id numerically
        sorted_postings = sorted(postings.items(), key=lambda x: int(x[0][1:]))
        posting_strs = []
        for doc_id, positions in sorted_postings:
            posting_strs.append(f"{doc_id}: {positions}")
        lines.append(f"  {term:20s} → {',  '.join(posting_strs)}")

    output = "\n".join(lines)
    if len(terms) > max_terms:
        output += f"\n\n  ... and {len(terms) - max_terms} more terms."
    return output
