"""
spark_engine.py
===============
Manages the PySpark session and performs distributed document processing.

PySpark runs in local[*] mode to build the positional index:
  - sc.parallelize()     → distribute (doc_id, text) pairs across the cluster
  - flatMap()            → expand each document into many (term, doc_id, pos) triples
  - combineByKey()       → aggregate positions per (term, doc_id)
  - toLocalIterator()    → stream aggregated pairs to the driver

The final index is held in driver memory. TF-IDF, search, and ranking run in
plain Python on the driver; Spark is not used for those steps.

Windows compatibility:
  - PYSPARK_PYTHON is set to the current interpreter.
  - spark.driver.host is set to 'localhost'.
  - Hadoop native libraries are not required for local mode.
  - If Spark fails to start, a human-readable error is returned instead of a traceback.
"""

import os
import sys
import logging

# Suppress verbose Spark / Java logs so they don't clutter the UI
logging.getLogger("py4j").setLevel(logging.ERROR)
logging.getLogger("pyspark").setLevel(logging.ERROR)
os.environ["PYSPARK_PYTHON"] = sys.executable
os.environ.setdefault("SPARK_LOCAL_IP", "127.0.0.1")

from tokenizer import tokenize


# ── SparkSession management ───────────────────────────────────────────────────

_spark = None  # module-level singleton so we don't start Spark twice


def get_spark():
    """
    Return (or create) the global SparkSession.
    Returns (spark, None) on success, (None, error_message) on failure.
    """
    global _spark
    if _spark is not None:
        return _spark, None

    try:
        from pyspark.sql import SparkSession

        spark = (
            SparkSession.builder
            .appName("IR_Project")
            .master("local[*]")  # use all available CPU cores
            .config("spark.driver.host", "localhost")
            .config("spark.ui.showConsoleProgress", "false")
            .config("spark.sql.shuffle.partitions", "4")
            # Reduce log noise
            .config("spark.driver.extraJavaOptions", "-Dlog4j.logLevel=ERROR")
            .getOrCreate()
        )

        # Suppress Spark's own logger
        spark.sparkContext.setLogLevel("ERROR")

        _spark = spark
        return _spark, None

    except Exception as exc:
        msg = (
            f"Could not start Apache Spark.\n\n"
            f"Error: {exc}\n\n"
            "Possible causes:\n"
            "  • Java is not installed. Install Java 8 or 11 from https://adoptium.net/\n"
            "  • JAVA_HOME environment variable is not set.\n"
            "  • PySpark is not installed. Run:  pip install pyspark\n"
        )
        return None, msg


def stop_spark():
    """Stop the SparkSession if it is running."""
    global _spark
    if _spark is not None:
        try:
            _spark.stop()
        except Exception:
            pass
        _spark = None


# ── Core Spark pipeline ───────────────────────────────────────────────────────

def build_positional_index_spark(doc_texts: dict) -> tuple[dict, str | None]:
    """
    Use PySpark to build a positional index from a collection of documents.

    Parameters
    ----------
    doc_texts : dict  {doc_id: text_string}

    Returns
    -------
    positional_index : dict
        {term: {doc_id: [pos1, pos2, ...]}}
        or empty dict on failure.
    error : str or None
        Human-readable error message, or None on success.

    How Spark is used
    -----------------
    1. sc.parallelize(doc_items) — creates an RDD of (doc_id, text) pairs.
       Each partition can run on a different CPU core.
    2. flatMap(expand_document) — each (doc_id, text) pair is expanded into
       many (term, doc_id, position) triples.  This is a true 1-to-many
       transformation handled in parallel by Spark.
    3. map(to_key_value) — reformat to ((term, doc_id), position).
    4. combineByKey() — aggregate positions for each (term, doc_id).
    5. toLocalIterator() — stream pairs to the driver, where the final index is held in memory.
       TF-IDF, search, and ranking run in plain Python on the driver (Spark uses local[*]).
    """
    spark, error = get_spark()
    if error:
        return {}, error

    if not doc_texts:
        return {}, None

    sc = spark.sparkContext

    # ── Step 1: Distribute documents across Spark partitions ─────────────────
    doc_items = list(doc_texts.items())   # [(doc_id, text), ...]
    num_partitions = min(len(doc_items), 8)  # reasonable partition count
    docs_rdd = sc.parallelize(doc_items, numSlices=num_partitions)

    # ── Step 2: flatMap — expand each document into (term, doc_id, pos) ──────
    def expand_document(doc_id_text_pair):
        """
        Called by Spark workers on each (doc_id, text) pair.
        Returns an iterable of (term, doc_id, position) triples.
        """
        doc_id, text = doc_id_text_pair
        token_positions = tokenize(text)
        return [(term, doc_id, pos) for term, pos in token_positions]

    triples_rdd = docs_rdd.flatMap(expand_document)
    # triples_rdd now contains entries like: ("machine", "d1", 3)

    # ── Step 3: map to key-value pairs ((term, doc_id) → position) ───────────
    kv_rdd = triples_rdd.map(lambda triple: ((triple[0], triple[1]), triple[2]))
    # kv_rdd: (("machine", "d1"), 3)

    # Step 4: combineByKey aggregates positions for each (term, doc_id)
    def create_positions(position):
        return [position]

    def append_position(positions, position):
        positions.append(position)
        return positions

    def merge_positions(left, right):
        left.extend(right)
        return left

    grouped_rdd = kv_rdd.combineByKey(
        create_positions, append_position, merge_positions
    )
    # grouped_rdd: (("machine", "d1"), [3, 7, 12])

    # Step 5: stream aggregated results to the driver
    results = grouped_rdd.toLocalIterator()
    # results yields (("machine", "d1"), [3, 7, 12]) pairs

    # ── Step 6: Assemble the nested Python dict ───────────────────────────────
    positional_index = {}
    for (term, doc_id), positions in results:
        if term not in positional_index:
            positional_index[term] = {}
        positional_index[term][doc_id] = sorted(positions)

    # Sort the index alphabetically for readability
    positional_index = dict(sorted(positional_index.items()))

    return positional_index, None
