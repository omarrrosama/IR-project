"""
calculations.py
===============
All Information Retrieval mathematical calculations.

Formulas implemented
--------------------
TF(t, d)          = number of times term t appears in document d
                  = len(positional_index[t][d])

DF(t)             = number of documents that contain term t
                  = len(positional_index[t])

IDF(t)            = log10(N / DF(t))
                    where N = total number of documents
                    If DF(t) = 0, IDF = 0  (term not in any document)

WeightedTF(t, d)  = 1 + log10(TF(t, d))   if TF > 0
                  = 0                       if TF = 0

TF-IDF(t, d)      = WeightedTF(t, d) × IDF(t)

Length(d)         = sqrt( sum( TF-IDF(t,d)^2 for all terms t ) )

NormTF-IDF(t, d)  = TF-IDF(t, d) / Length(d)
                    If Length(d) = 0, NormTF-IDF = 0 (zero vector)
"""

import math


# ── TF ────────────────────────────────────────────────────────────────────────

def compute_tf(index: dict, doc_ids: list) -> dict:
    """
    Compute Term Frequency for every (term, document) pair.

    Parameters
    ----------
    index   : dict  Positional index {term: {doc_id: [positions]}}
    doc_ids : list  All document IDs

    Returns
    -------
    tf : dict  {term: {doc_id: count}}
    """
    return {
        term: {doc_id: len(postings.get(doc_id, [])) for doc_id in doc_ids}
        for term, postings in index.items()
    }


# ── DF ────────────────────────────────────────────────────────────────────────

def compute_df(index: dict) -> dict:
    """
    Compute Document Frequency for every term.

    Returns
    -------
    df : dict  {term: int}
    """
    return {term: len(postings) for term, postings in index.items()}


# ── IDF ───────────────────────────────────────────────────────────────────────

def compute_idf(df: dict, N: int) -> dict:
    """
    Compute Inverse Document Frequency.

    IDF(t) = log10(N / DF(t))

    Parameters
    ----------
    df : dict  {term: document_frequency}
    N  : int   Total number of documents

    Returns
    -------
    idf : dict  {term: float}
    """
    idf = {}
    for term, doc_freq in df.items():
        if doc_freq == 0 or N == 0:
            idf[term] = 0.0
        else:
            idf[term] = math.log10(N / doc_freq)
    return idf


# ── Weighted TF ───────────────────────────────────────────────────────────────

def compute_weighted_tf(tf: dict) -> dict:
    """
    Compute Weighted TF using the formula:
      WeightedTF(t,d) = 1 + log10(TF(t,d))  if TF > 0
                      = 0                    if TF = 0

    Returns
    -------
    wtf : dict  {term: {doc_id: float}}
    """
    return {
        term: {
            doc_id: 1 + math.log10(count) if count > 0 else 0.0
            for doc_id, count in doc_counts.items()
        }
        for term, doc_counts in tf.items()
    }


# ── TF-IDF ────────────────────────────────────────────────────────────────────

def compute_tfidf(wtf: dict, idf: dict) -> dict:
    """
    Compute TF-IDF for every (term, document) pair.

    TF-IDF(t, d) = WeightedTF(t, d) × IDF(t)

    Returns
    -------
    tfidf : dict  {term: {doc_id: float}}
    """
    return {
        term: {
            doc_id: weight * idf.get(term, 0.0)
            for doc_id, weight in doc_weights.items()
        }
        for term, doc_weights in wtf.items()
    }


# ── Document vector lengths ───────────────────────────────────────────────────

def compute_doc_lengths(tfidf: dict, doc_ids: list) -> dict:
    """
    Compute the Euclidean length of each document's TF-IDF vector.

    Length(d) = sqrt( sum( TF-IDF(t,d)^2 for all terms t ) )

    Returns
    -------
    lengths : dict  {doc_id: float}
    """
    lengths = {doc_id: 0.0 for doc_id in doc_ids}

    for term, doc_scores in tfidf.items():
        for doc_id, score in doc_scores.items():
            lengths[doc_id] = lengths.get(doc_id, 0.0) + score ** 2

    # Take the square root to get the Euclidean norm
    for doc_id in lengths:
        lengths[doc_id] = math.sqrt(lengths[doc_id])

    return lengths


# ── Normalized TF-IDF ─────────────────────────────────────────────────────────

def compute_normalized_tfidf(tfidf: dict, lengths: dict) -> dict:
    """
    Normalize each document's TF-IDF vector by its length.

    NormTF-IDF(t, d) = TF-IDF(t, d) / Length(d)
    If Length(d) = 0, all normalized scores for that document are 0.

    Returns
    -------
    norm_tfidf : dict  {term: {doc_id: float}}
    """
    return {
        term: {
            doc_id: score / lengths[doc_id] if lengths.get(doc_id, 0.0) > 0.0 else 0.0
            for doc_id, score in doc_scores.items()
        }
        for term, doc_scores in tfidf.items()
    }


# ── Convenience: run all calculations in one call ─────────────────────────────

def compute_all(index: dict, doc_ids: list) -> dict:
    """
    Run the full IR calculation pipeline and return all results.

    Parameters
    ----------
    index   : dict  Positional index
    doc_ids : list  All document IDs

    Returns
    -------
    results : dict with keys:
        "tf"            → {term: {doc_id: int}}
        "df"            → {term: int}
        "idf"           → {term: float}
        "weighted_tf"   → {term: {doc_id: float}}
        "tfidf"         → {term: {doc_id: float}}
        "lengths"       → {doc_id: float}
        "norm_tfidf"    → {term: {doc_id: float}}
        "N"             → int (number of documents)
    """
    N = len(doc_ids)
    tf = compute_tf(index, doc_ids)
    df = compute_df(index)
    idf = compute_idf(df, N)
    wtf = compute_weighted_tf(tf)
    tfidf = compute_tfidf(wtf, idf)
    lengths = compute_doc_lengths(tfidf, doc_ids)
    norm_tfidf = compute_normalized_tfidf(tfidf, lengths)

    return {
        "tf": tf,
        "df": df,
        "idf": idf,
        "weighted_tf": wtf,
        "tfidf": tfidf,
        "lengths": lengths,
        "norm_tfidf": norm_tfidf,
        "N": N,
    }
