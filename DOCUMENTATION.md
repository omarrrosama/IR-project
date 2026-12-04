# IR Search Engine — Simple Guide

## What this project does

This project searches a folder of documents. It can find words and phrases, combine searches with **AND**, **OR**, and **AND NOT**, and rank matching documents by how closely they match the query.

The website is the file `app.py`. It uses Streamlit for the screens and PySpark to build the search index.

## Start the website

Open PowerShell in the project folder and run:

```powershell
python -m streamlit run app.py --server.port 8501
```

Then open `http://localhost:8501` in your browser.

If port 8501 is already in use, choose another port, for example:

```powershell
python -m streamlit run app.py --server.port 8555
```

Use the address Streamlit prints. The port is the number after `localhost:`.

## Load your documents

1. Put your documents in a folder.
2. In the website sidebar, enter that folder's path.
3. Click **Load** and wait for indexing to finish.
4. Open the **Search** tab and enter a query.

Supported file types are `.txt`, `.csv`, and `.pdf`. The loader also checks subfolders. PDF reading requires PyPDF2. Empty files and unsupported file types are skipped with a warning.

The loader gives files IDs such as `d1`, `d2`, and `d10`. It sorts filenames naturally, so `doc2.txt` comes before `doc10.txt`.

## Search examples

| What you type | What it does |
|---|---|
| `machine` | Finds the word “machine”. |
| `"machine learning"` | Finds those words next to each other, in that order. |
| `machine AND learning` | Finds documents containing both words. |
| `machine OR learning` | Finds documents containing either word, or both. |
| `machine AND NOT learning` | Finds documents containing “machine” but not “learning”. |

Use quotes when you want to search for an exact phrase. For example, `"research and development"` searches for those three consecutive words. Without quotes, `research AND development` treats AND as an operator.

Operators are case-insensitive and only act as operators outside quotes. For example, `"research and development"` is a phrase; the word “and” inside the quotes does not combine searches.

You can join more than two clauses. The project evaluates a chain from left to right. For example, `a OR b AND c` means “take a or b, then keep results that also contain c.”

If you get no matches, check that the dataset is loaded and that the words or phrase appear in its documents.

## How the search works

### 1. Words are prepared

The tokenizer makes document text and queries use the same word format:

- It uses Unicode-aware normalization and case folding, so searches ignore uppercase versus lowercase.
- It keeps stop words such as “and” and “the” because they matter in exact phrases.
- It does not stem words. “machine” and “machines” are different terms.
- It keeps hyphens inside words, such as “state-of-the-art”.
- It removes punctuation at the edges of words and Arabic vowel marks.
- Each word gets a position number starting at 1.

### 2. The positional index is built

The index records which documents contain each word and where it appears. For example:

```text
machine → d1: [1, 4], d2: [3]
```

This means “machine” appears at positions 1 and 4 in document d1, and at position 3 in d2. The positions let the search check whether phrase words are next to each other.

### 3. Spark builds the index

PySpark is used only when building the positional index. It runs in local mode using the computer's available CPU cores. Spark groups word positions and sends the results back to the driver. The final index is held in the driver's memory.

The later steps—calculations, searching, and ranking—run in regular Python on the driver. Java is required to run PySpark.

### 4. Search scores are calculated

The project shows these values in the **TF / DF / IDF** and **TF-IDF & Normalization** tabs:

- **TF (Term Frequency):** how many times a word appears in a document.
- **DF (Document Frequency):** how many documents contain the word.
- **IDF (Inverse Document Frequency):** `log10(number of documents / DF)`. A word found in fewer documents gets a higher IDF.
- **Weighted TF:** `1 + log10(TF)` when TF is greater than zero; otherwise it is zero.
- **TF-IDF:** Weighted TF multiplied by IDF. This gives more weight to useful, less common words.
- **Document length:** the square root of the sum of squared TF-IDF values for that document.
- **Normalized TF-IDF:** each TF-IDF value divided by its document's length. If the length is zero, the normalized values are zero.

The TF, Weighted TF, TF-IDF, and Normalized TF-IDF tables include a value for every term and document. Missing terms appear as zero.

### 5. Results are ranked

The project compares the query's word weights with each matching document's weights using cosine similarity. A higher score means the document is more similar to the query. Results are shown from highest score to lowest.

## Website tabs

- **Dataset:** shows the loaded documents and lets you preview them.
- **Positional Index:** shows indexed words and their positions; use its search box to look up a word.
- **TF / DF / IDF:** shows term and document frequency values.
- **TF-IDF & Normalization:** shows weighted scores, document lengths, and normalized scores.
- **Search:** accepts a query, shows its type and matches, then ranks the results.

The **Reset** button clears the loaded dataset from the website.

## Main project files

- `app.py`: the Streamlit website.
- `document_loader.py`: reads supported files from a folder.
- `tokenizer.py`: prepares words from documents and queries.
- `spark_engine.py`: uses PySpark to build the index.
- `positional_index.py`: creates and displays the index.
- `calculations.py`: calculates TF, DF, IDF, TF-IDF, and normalized values.
- `query_parser.py`: decides whether a query is a word, phrase, or Boolean query.
- `retrieval.py`: finds matching documents.
- `ranking.py`: sorts matches by cosine similarity.

## Tests

Tests check that the tokenizer, index, calculations, queries, ranking, and Spark integration work.

Run the main test suite from the project folder:

```powershell
python -m pytest tests/ -v
```

Other useful checks are:

```powershell
python test_spark_integration.py
python test_cooking_dataset.py
python test_cli_technology.py
```

`test_cli_technology.py` runs the full search pipeline on the Technology dataset. Its dataset folder is set inside that script, so change the path there if your dataset is somewhere else. The script's sample queries may differ from the website quick tests.

The last recorded test run for this project passed **108 tests**. Run pytest again to see the current result after future changes.

## Common problems

- **The browser says it cannot connect:** the website process may have stopped. Start it again with the command above.
- **The port is already in use:** choose another port, such as 8555, and open the matching `localhost` address.
- **Spark does not start:** check that Java and PySpark are installed and that Java is available to your terminal.
- **No documents loaded:** check the folder path and confirm it contains supported, non-empty files.
- **A phrase returns no matches:** phrase words must appear next to each other and in the same order.
- **An OR query is shown as a phrase or error:** the browser may be connected to an older Streamlit process. Stop the old app, start `app.py` again from this project folder, and refresh the page.
