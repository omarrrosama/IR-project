"""
app.py
======
Streamlit graphical interface for the IR Search Engine.

Tabs
----
1. 📂 Dataset       — load documents, see filenames and IDs
2. 📑 Index         — browse the Positional Index and vocabulary
3. 📊 Metrics       — TF, DF, IDF tables
4. 🧮 TF-IDF        — TF-IDF matrix, document lengths, normalized TF-IDF
5. 🔍 Search        — query input, results, ranking, similarity scores

Run with:
    streamlit run app.py
"""

import streamlit as st
import pandas as pd
import math

# ── Page config (must be first Streamlit call) ────────────────────────────────
st.set_page_config(
    page_title="IR Search Engine",
    page_icon="🔍",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Custom CSS ────────────────────────────────────────────────────────────────
st.markdown("""
<style>
    /* Main background */
    .stApp { background-color: #0f1117; color: #e0e0e0; }
    
    /* Sidebar */
    [data-testid="stSidebar"] { background-color: #1a1d27; border-right: 1px solid #2d3148; }
    
    /* Metric cards */
    [data-testid="stMetric"] { 
        background: linear-gradient(135deg, #1e2130 0%, #252940 100%);
        border: 1px solid #3d4166;
        border-radius: 10px;
        padding: 12px;
    }
    [data-testid="stMetricValue"] { color: #7b92ff; font-size: 1.8rem; font-weight: bold; }
    [data-testid="stMetricLabel"] { color: #9ca3af; }
    
    /* Tab styling */
    .stTabs [data-baseweb="tab-list"] { 
        background: #1a1d27; 
        border-radius: 10px;
        gap: 4px;
        padding: 4px;
    }
    .stTabs [data-baseweb="tab"] { 
        background: transparent;
        color: #9ca3af;
        border-radius: 8px;
        padding: 8px 16px;
    }
    .stTabs [aria-selected="true"] { 
        background: linear-gradient(135deg, #3d4166 0%, #4a51a0 100%) !important;
        color: #ffffff !important;
    }
    
    /* Buttons */
    .stButton > button {
        background: linear-gradient(135deg, #4a51a0 0%, #6b77d4 100%);
        color: white;
        border: none;
        border-radius: 8px;
        padding: 0.5rem 1.5rem;
        font-weight: 600;
        transition: all 0.2s;
    }
    .stButton > button:hover { opacity: 0.9; transform: translateY(-1px); }
    
    /* Info boxes */
    .info-box {
        background: linear-gradient(135deg, #1e2130 0%, #252940 100%);
        border: 1px solid #3d4166;
        border-radius: 10px;
        padding: 16px;
        margin: 8px 0;
    }
    .result-card {
        background: linear-gradient(135deg, #1a2235 0%, #1e2a40 100%);
        border: 1px solid #2d4a7a;
        border-radius: 10px;
        padding: 16px;
        margin: 8px 0;
    }
    .rank-badge {
        background: linear-gradient(135deg, #4a51a0 0%, #6b77d4 100%);
        color: white;
        border-radius: 50%;
        width: 32px;
        height: 32px;
        display: inline-flex;
        align-items: center;
        justify-content: center;
        font-weight: bold;
        font-size: 0.9rem;
    }
    
    /* Title gradient */
    .title-gradient {
        background: linear-gradient(135deg, #7b92ff 0%, #a78bfa 50%, #67e8f9 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        font-size: 2.5rem;
        font-weight: 800;
        margin-bottom: 0;
    }
    .subtitle { color: #6b7280; font-size: 1rem; margin-top: 0; }
    
    /* Dataframes */
    .dataframe { border-radius: 8px; overflow: hidden; }
    
    /* Success / warning alerts */
    .stAlert { border-radius: 8px; }
    
    /* Input fields */
    .stTextInput input { 
        background: #1e2130; 
        border: 1px solid #3d4166; 
        color: #e0e0e0;
        border-radius: 8px;
    }
</style>
""", unsafe_allow_html=True)


# ── Imports (after page config) ───────────────────────────────────────────────
from document_loader import load_documents, get_doc_texts
from positional_index import build_index, get_vocabulary, get_all_doc_ids, format_index_for_display
from calculations import compute_all
from query_parser import parse_query, describe_query
from retrieval import execute_query
from ranking import rank_documents
from tokenizer import tokenize_query


# ── Session state initialization ──────────────────────────────────────────────
def init_state():
    defaults = {
        "documents": None,        # {doc_id: {text, filename, filepath}}
        "doc_texts": None,        # {doc_id: text}
        "index": None,            # positional index
        "calc": None,             # all IR calculations
        "doc_ids": None,          # list of doc_ids
        "vocabulary": None,       # list of terms
        "load_error": None,       # error from loading
        "load_warnings": [],      # warnings from loading
        "folder_path": "",        # last used folder path
        "spark_error": None,      # spark startup error
    }
    for key, val in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = val

init_state()
def set_quick_query(query):
    """Put a sample query in the form and run it."""
    st.session_state["query_input"] = query
    st.session_state["_query_to_run"] = query

def reset_dataset():
    """Clear the loaded dataset and reset the folder input."""
    for key in [
        "documents", "doc_texts", "index", "calc", "doc_ids",
        "vocabulary", "load_error", "load_warnings", "spark_error",
    ]:
        st.session_state[key] = [] if key == "load_warnings" else None
    st.session_state.folder_path = ""
    st.session_state.folder_input = ""
    st.session_state.query_input = ""
    st.session_state.index_search = ""
    st.session_state.pop("_query_to_run", None)


# ── Sidebar ───────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown('<p class="title-gradient" style="font-size:1.5rem;">🔍 IR Search Engine</p>', unsafe_allow_html=True)
    st.markdown('<p class="subtitle">Information Retrieval System</p>', unsafe_allow_html=True)
    st.divider()

    st.markdown("**📂 Load Dataset**")
    folder_path = st.text_input(
        "Dataset folder path:",
        value=st.session_state.folder_path,
        placeholder=r"e.g. C:\Users\User\Desktop\Technology_Dataset",
        help="Enter the full path to the folder containing your .txt documents.",
        key="folder_input",
    )

    col1, col2 = st.columns(2)
    with col1:
        load_btn = st.button("⬆️ Load", use_container_width=True, key="load_btn")
    with col2:
        st.button(
            "Reset",
            use_container_width=True,
            key="reset_btn",
            on_click=reset_dataset,
        )

    if load_btn and folder_path.strip():
        st.session_state.folder_path = folder_path.strip()
        with st.spinner("Loading documents..."):
            docs, warnings, errors = load_documents(folder_path.strip())

        st.session_state.load_warnings = warnings

        if errors:
            st.session_state.load_error = "\n".join(errors)
        elif not docs:
            st.session_state.load_error = "No documents were loaded. Check the folder path."
        else:
            st.session_state.load_error = None
            st.session_state.documents = docs
            doc_texts = get_doc_texts(docs)
            st.session_state.doc_texts = doc_texts

            try:
                with st.spinner("Building Positional Index with Spark..."):
                    index, spark_error = build_index(doc_texts)
            except Exception as exc:
                from spark_engine import stop_spark

                stop_spark()
                index = None
                spark_error = f"Could not build the positional index: {exc}"

            if spark_error:
                st.session_state.spark_error = spark_error
                st.session_state.index = None
                st.session_state.calc = None
                st.session_state.doc_ids = None
                st.session_state.vocabulary = None
            else:
                st.session_state.spark_error = None
                st.session_state.index = index
                doc_ids = get_all_doc_ids(index)
                vocabulary = get_vocabulary(index)
                st.session_state.doc_ids = doc_ids
                st.session_state.vocabulary = vocabulary

                with st.spinner("Computing IR metrics..."):
                    calc = compute_all(index, doc_ids)
                st.session_state.calc = calc

    # Status summary in sidebar
    st.divider()
    if st.session_state.documents:
        n_docs = len(st.session_state.documents)
        n_terms = len(st.session_state.vocabulary) if st.session_state.vocabulary else 0
        st.success(f"✅ {n_docs} document(s) loaded")
        st.info(f"📚 {n_terms} unique terms")
    elif st.session_state.load_error:
        st.error(st.session_state.load_error)

    if st.session_state.load_warnings:
        with st.expander("⚠️ Warnings"):
            for w in st.session_state.load_warnings:
                st.warning(w)

    if st.session_state.spark_error:
        st.error("Spark Error — see Index tab for details")

    st.divider()
    st.markdown("""
    **📋 Supported file types:**  
    `.txt` · `.csv` · `.pdf`
    
    **💡 Tip:** Place your documents in a folder  
    **outside** the project directory.
    """)


# ── Main area ─────────────────────────────────────────────────────────────────
st.markdown('<h1 class="title-gradient">🔍 Information Retrieval Search Engine</h1>', unsafe_allow_html=True)
st.markdown('<p class="subtitle">PySpark-powered · Positional Index · TF-IDF · Cosine Similarity</p>', unsafe_allow_html=True)

# If nothing loaded yet, show welcome screen
if st.session_state.documents is None:
    st.info("👈 Enter your dataset folder path in the sidebar and click **Load** to begin.")
    
    with st.expander("📖 How to use this application"):
        st.markdown("""
        ### Getting Started
        1. **Prepare your dataset** — create a folder containing `.txt` documents (one document per file).
        2. **Enter the folder path** in the sidebar text box (e.g., `C:\\Users\\User\\Desktop\\Technology_Dataset`).
        3. **Click Load** — the system will import documents, build the Positional Index using Apache Spark, and compute all IR metrics.
        4. **Search** — go to the Search tab, type a query, and get ranked results.
        
        ### Query Examples
        | Query | Type |
        |---|---|
        | `machine` | Single term |
        | `"machine learning"` | Phrase |
        | `"machine learning" AND "data science"` | Boolean AND |
        | `"machine learning" OR "data science"` | Boolean OR |
        | `"machine learning" AND NOT "data science"` | Boolean AND NOT |
        
        ### IR Metrics Explained
        - **TF (Term Frequency)**: How many times a term appears in a document.
        - **DF (Document Frequency)**: How many documents contain the term.
        - **IDF**: `log10(N / DF)` — rare terms get higher scores.
        - **TF-IDF**: `WeightedTF × IDF` — the importance of a term in a document.
        - **Cosine Similarity**: How similar the query vector is to a document vector.
        """)
    st.stop()


# ── Tabs ──────────────────────────────────────────────────────────────────────
tab_dataset, tab_index, tab_metrics, tab_tfidf, tab_search = st.tabs([
    "📂 Dataset",
    "📑 Positional Index",
    "📊 TF / DF / IDF",
    "🧮 TF-IDF & Normalization",
    "🔍 Search",
])


# ═══════════════════════════════════════════════════════════════════════════════
# TAB 1 — DATASET
# ═══════════════════════════════════════════════════════════════════════════════
with tab_dataset:
    st.header("📂 Loaded Documents")

    docs = st.session_state.documents
    col1, col2, col3 = st.columns(3)
    with col1:
        st.metric("Documents Loaded", len(docs))
    with col2:
        st.metric("Vocabulary Size", len(st.session_state.vocabulary or []))
    with col3:
        st.metric("Folder Path", "✅ Set")



# ═══════════════════════════════════════════════════════════════════════════════
# TAB 2 — POSITIONAL INDEX
# ═══════════════════════════════════════════════════════════════════════════════
with tab_index:
    st.header("📑 Positional Index")

    if st.session_state.spark_error:
        st.error("Spark could not build the positional index. See the error below.")
        st.code(st.session_state.spark_error)
        st.info(
            "The Positional Index requires Apache Spark (which needs Java).\n\n"
            "**Install Java**: Download from https://adoptium.net/ and install Java 11 LTS.\n"
            "After installing Java, restart this application."
        )
    else:
        index = st.session_state.index
        vocabulary = st.session_state.vocabulary

        st.info(
            "The Positional Index maps each term to the documents it appears in "
            "and the exact positions (word numbers) within each document. "
            "Built using Apache Spark distributed processing."
        )

        col1, col2 = st.columns([1, 2])
        with col1:
            st.metric("Total Terms (Vocabulary)", len(vocabulary))
        with col2:
            search_term_in_index = st.text_input(
                "Search for a specific term in the index:",
                placeholder="e.g. machine",
                key="index_search",
            )

        if search_term_in_index:
            normalized_terms = tokenize_query(search_term_in_index)
            term_lower = normalized_terms[0] if len(normalized_terms) == 1 else ""
            if term_lower and term_lower in index:
                postings = index[term_lower]
                st.success(f"**'{term_lower}'** found in {len(postings)} document(s):")
                for doc_id, positions in sorted(postings.items(), key=lambda x: int(x[0][1:])):
                    st.markdown(
                        f'<div class="result-card">📄 <b>{doc_id}</b> — '
                        f'TF: {len(positions)} — Positions: {positions}</div>',
                        unsafe_allow_html=True,
                    )
            elif term_lower:
                st.warning(f"Term **'{term_lower}'** not found in the index.")
            else:
                st.info("Enter one searchable term at a time.")

        st.subheader("Full Positional Index")

        max_display = st.slider(
            "Maximum terms to display:",
            min_value=10, max_value=min(500, len(vocabulary)),
            value=min(100, len(vocabulary)),
            key="index_max_terms",
        )

        st.code(format_index_for_display(index, max_terms=max_display))


# TAB 3 — TF / DF / IDF
with tab_metrics:
    st.header("📊 Term Frequency and Document Frequency")
    calc = st.session_state.calc
    doc_ids = st.session_state.doc_ids
    vocabulary = st.session_state.vocabulary
    if not calc:
        st.warning("Load a dataset first to see metrics.")
    else:
        st.subheader("Term Frequency (TF) Matrix")
        df_tf = pd.DataFrame.from_dict(calc["tf"], orient="index").reindex(columns=doc_ids, fill_value=0)
        df_tf.index.name = "Term"
        st.dataframe(df_tf, use_container_width=True)
        st.subheader("Document Frequency (DF) and IDF Table")
        df_di = pd.DataFrame.from_dict(
            {term: {"DF": calc["df"].get(term, 0), "IDF = log10(N/DF)": round(calc["idf"].get(term, 0.0), 4)} for term in sorted(vocabulary)},
            orient="index",
        )
        df_di.index.name = "Term"
        st.dataframe(df_di, use_container_width=True)
        st.caption(f"N (total documents) = {calc['N']}")


# TAB 4 — TF-IDF & NORMALIZATION
with tab_tfidf:
    st.header("🧮 TF-IDF and Normalization")
    calc = st.session_state.calc
    doc_ids = st.session_state.doc_ids
    if not calc:
        st.warning("Load a dataset first.")
    else:
        st.subheader("Weighted TF Matrix")
        df_wtf = pd.DataFrame.from_dict(calc["weighted_tf"], orient="index").reindex(columns=doc_ids, fill_value=0.0).round(4)
        df_wtf.index.name = "Term"
        st.dataframe(df_wtf, use_container_width=True)
        st.subheader("TF-IDF Matrix")
        df_tfidf = pd.DataFrame.from_dict(calc["tfidf"], orient="index").reindex(columns=doc_ids, fill_value=0.0).round(4)
        df_tfidf.index.name = "Term"
        st.dataframe(df_tfidf, use_container_width=True)
        st.subheader("Document Vector Lengths")
        df_len = pd.DataFrame.from_dict(calc["lengths"], orient="index", columns=["Length = sqrt(sum(TF-IDF^2))"]).round(4)
        df_len.index.name = "Doc ID"
        st.dataframe(df_len, use_container_width=True)
        st.subheader("Normalized TF-IDF Matrix")
        df_norm = pd.DataFrame.from_dict(calc["norm_tfidf"], orient="index").reindex(columns=doc_ids, fill_value=0.0).round(4)
        df_norm.index.name = "Term"
        st.dataframe(df_norm, use_container_width=True)

# TAB 5 — SEARCH
# ═══════════════════════════════════════════════════════════════════════════════
with tab_search:
    st.header("🔍 Search Documents")

    calc = st.session_state.calc
    index = st.session_state.index
    doc_ids = st.session_state.doc_ids
    documents = st.session_state.documents

    if not calc or not index:
        st.warning("Load a dataset first to search.")
    else:
        st.markdown("""
        **Query formats:**
        - Single term: `machine`
        - Phrase: `"machine learning"`
        - Boolean AND: `"machine learning" AND "data science"`
        - Boolean OR: `"machine learning" OR "data science"`
        - Boolean AND NOT: `"machine learning" AND NOT "data science"`
        """)

        with st.form("document_search_form"):
            col1, col2 = st.columns([4, 1])
            with col1:
                query_input = st.text_input(
                    "Enter your query:",
                    placeholder='"machine learning" AND "data science"',
                    key="query_input",
                )
            with col2:
                st.write("")
                st.write("")
                search_btn = st.form_submit_button("Search", use_container_width=True)

        # Quick test queries
        st.markdown("**Quick test queries:**")
        test_queries = [
            "machine",
            '"machine learning"',
            '"data science"',
            '"machine learning" AND "data science"',
            '"machine learning" OR "data science"',
            '"machine learning" AND NOT "data science"',
        ]
        q_cols = st.columns(len(test_queries))
        for i, tq in enumerate(test_queries):
            with q_cols[i]:
                st.button(
                    tq,
                    key=f"tq_{i}",
                    use_container_width=True,
                    on_click=set_quick_query,
                    args=(tq,),
                )

        if "_query_to_run" in st.session_state:
            query_input = st.session_state.pop("_query_to_run")
            search_btn = True

        # Normalize whitespace for parsing without changing the text in the
        # input widget. This keeps trailing spaces harmless and makes repeated
        # spaces between query terms behave like a single separator.
        query_text = " ".join(query_input.split())
        if search_btn and query_text:
            parsed = parse_query(query_text)

            trailing_spaces = len(query_input) - len(query_input.rstrip())
            if trailing_spaces:
                st.caption(
                    "Trailing space captured: "
                    + "␠" * trailing_spaces
                    + " (spaces at the end of a text field are otherwise invisible)."
                )

            st.divider()
            st.subheader("🔎 Query Analysis")
            st.markdown(f'<div class="info-box"><b>Query:</b> {query_text}<br><b>Type:</b> {parsed["type"]}<br><b>Description:</b> {describe_query(parsed)}</div>', unsafe_allow_html=True)

            if parsed["type"] == "ERROR":
                st.error(parsed.get("error_message", "Query parsing error"))
            else:
                # Execute retrieval
                result = execute_query(parsed, index)

                if result["error"]:
                    st.error(result["error"])
                elif not result["doc_ids"]:
                    st.warning("⚠️ No matching documents found for this query.")
                else:
                    matching_ids = result["doc_ids"]
                    st.success(f"✅ Found **{len(matching_ids)}** matching document(s): {', '.join(matching_ids)}")

                    # Rank results
                    ranked = rank_documents(
                        parsed,
                        matching_ids,
                        calc["norm_tfidf"],
                        index,
                        calc["N"],
                    )

                    # ── Results display ───────────────────────────────────────
                    st.subheader("📊 Ranked Results")
                    st.caption("Sorted by cosine similarity (highest first)")

                    # ── Explain zero-similarity scores (correct IR behaviour) ──
                    all_zero = all(r["similarity"] == 0.0 for r in ranked)
                    if all_zero:
                        st.info(
                            "ℹ️ **Why are all similarity scores 0.0?**\n\n"
                            "Every query term appears in **all** documents, so "
                            "IDF = log₁₀(N / N) = 0 for each term. "
                            "When IDF = 0, the TF-IDF weight is 0, making the "
                            "cosine similarity 0 for every document. "
                            "This is **correct IR behaviour** — the system still "
                            "returns all matching documents in alphabetical order. "
                            "Try a more selective query (e.g. one that doesn't appear in every document)."
                        )

                    for rank_pos, item in enumerate(ranked, start=1):
                        doc_id = item["doc_id"]
                        similarity = item["similarity"]
                        filename = documents[doc_id]["filename"] if documents and doc_id in documents else doc_id

                        # Determine what position info to show
                        match_info = result["matches"].get(doc_id, {})

                        with st.container():
                            st.markdown(
                                f'<div class="result-card">'
                                f'<span style="font-size:1.2rem;">🏅 <b>Rank #{rank_pos}</b></span> &nbsp;'
                                f'<span style="color:#7b92ff;font-size:1.1rem;"><b>{doc_id}</b></span> &nbsp;'
                                f'<span style="color:#9ca3af;">— {filename}</span><br>'
                                f'<span style="color:#67e8f9;">Similarity Score: <b>{similarity:.6f}</b></span>',
                                unsafe_allow_html=True,
                            )

                            # Show phrase positions
                            if parsed["type"] in ("PHRASE",):
                                starts = match_info.get("start_positions", [])
                                st.markdown(
                                    f'&nbsp;&nbsp;📍 Phrase starts at position(s): <b>{starts}</b>',
                                    unsafe_allow_html=True,
                                )

                            elif parsed["type"] in ("BOOLEAN_AND", "BOOLEAN_AND_NOT", "BOOLEAN_OR"):
                                clause_details = []
                                for clause_number in range(len(parsed.get("operands", []))):
                                    clause_info = match_info.get(
                                        f"clause{clause_number + 1}",
                                        match_info.get(f"phrase{clause_number + 1}", {}),
                                    )
                                    positions = clause_info.get("start_positions", [])
                                    clause_details.append(
                                        f"Clause {clause_number + 1} positions: {positions}"
                                    )
                                st.write(" · ".join(clause_details))

                            elif parsed["type"] == "SINGLE_TERM":
                                positions = match_info.get("positions", [])
                                tf_val = match_info.get("tf", 0)
                                st.markdown(
                                    f'&nbsp;&nbsp;📍 Term positions: <b>{positions}</b> &nbsp; TF: <b>{tf_val}</b>',
                                    unsafe_allow_html=True,
                                )

                            st.markdown('</div>', unsafe_allow_html=True)

                    # ── Similarity score table ────────────────────────────────
                    st.subheader("📋 Similarity Scores Table")
                    score_rows = [
                        {"Rank": i + 1, "Doc ID": r["doc_id"],
                         "Filename": documents[r["doc_id"]]["filename"] if documents else r["doc_id"],
                         "Cosine Similarity": r["similarity"]}
                        for i, r in enumerate(ranked)
                    ]
                    df_scores = pd.DataFrame(score_rows)
                    st.dataframe(df_scores, use_container_width=True, hide_index=True)

                    st.markdown("""
                    > **Cosine Similarity** measures how similar the query is to each document  
                    > using their TF-IDF vectors. Score ranges from 0 (no similarity) to 1 (identical).
                    """)
