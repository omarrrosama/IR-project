"""
tests/test_boolean_queries.py
==============================
Tests for Boolean AND, OR, and AND NOT retrieval.
"""

import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from retrieval import boolean_and, boolean_and_not, execute_query
from query_parser import parse_query
from tokenizer import tokenize


# ── Test index ────────────────────────────────────────────────────────────────
# d1: contains "machine learning" (adjacent)
# d2: contains "data science" (adjacent) and "machine learning" (adjacent)
# d3: contains "machine learning" but NOT "data science"

BOOL_INDEX = {
    "machine":  {"d1": [1], "d2": [4], "d3": [1]},
    "learning": {"d1": [2], "d2": [5], "d3": [2]},
    "data":     {"d2": [1]},
    "science":  {"d2": [2]},
    "cloud":    {"d3": [5]},
    "computing":{"d3": [6]},
}


class TestBooleanAND:
    def test_and_returns_intersection(self):
        """AND should return only docs that have BOTH phrases."""
        result = boolean_and("machine learning", "data science", BOOL_INDEX)
        # d1: has "machine learning" but not "data science"
        # d2: has both
        # d3: has "machine learning" but not "data science"
        assert set(result.keys()) == {"d2"}

    def test_and_no_common_docs(self):
        """AND with no common documents returns empty."""
        result = boolean_and("cloud computing", "data science", BOOL_INDEX)
        # "cloud computing": d3 (cloud:5, computing:6 → consecutive)
        # "data science": d2
        # No overlap → empty
        assert result == {}

    def test_and_result_contains_both_phrase_infos(self):
        """Result should contain info for both phrases."""
        result = boolean_and("machine learning", "data science", BOOL_INDEX)
        assert "d2" in result
        assert "phrase1" in result["d2"]
        assert "phrase2" in result["d2"]

    def test_and_nonexistent_phrase(self):
        """If one phrase doesn't exist at all, AND returns empty."""
        result = boolean_and("machine learning", "quantum physics", BOOL_INDEX)
        assert result == {}


class TestBooleanANDNOT:
    def test_and_not_excludes_second_phrase(self):
        """AND NOT should return docs with phrase1 but NOT phrase2."""
        result = boolean_and_not("machine learning", "data science", BOOL_INDEX)
        # d1: has "machine learning", no "data science" → included
        # d2: has both → excluded
        # d3: has "machine learning", no "data science" → included
        assert set(result.keys()) == {"d1", "d3"}

    def test_and_not_excludes_correctly(self):
        """d2 must be excluded because it has the negative phrase."""
        result = boolean_and_not("machine learning", "data science", BOOL_INDEX)
        assert "d2" not in result

    def test_and_not_phrase1_nonexistent(self):
        """If phrase1 doesn't exist, result is empty."""
        result = boolean_and_not("quantum physics", "machine learning", BOOL_INDEX)
        assert result == {}

    def test_and_not_phrase2_nonexistent(self):
        """If phrase2 doesn't exist, all docs with phrase1 are returned."""
        result = boolean_and_not("machine learning", "quantum physics", BOOL_INDEX)
        # "quantum physics" doesn't exist so nothing is excluded
        assert set(result.keys()) == {"d1", "d2", "d3"}

    def test_and_not_result_contains_phrase1_info(self):
        result = boolean_and_not("machine learning", "data science", BOOL_INDEX)
        for doc_id in result:
            assert "phrase1" in result[doc_id]


class TestExecuteQueryDispatch:
    """Test the execute_query dispatcher with parsed queries."""

    def test_single_term_dispatch(self):
        parsed = parse_query("machine")
        result = execute_query(parsed, BOOL_INDEX)
        assert result["type"] == "SINGLE_TERM"
        assert "d1" in result["doc_ids"]

    def test_phrase_dispatch(self):
        parsed = parse_query('"machine learning"')
        result = execute_query(parsed, BOOL_INDEX)
        assert result["type"] == "PHRASE"
        assert set(result["doc_ids"]) == {"d1", "d2", "d3"}

    def test_boolean_and_dispatch(self):
        parsed = parse_query('"machine learning" AND "data science"')
        result = execute_query(parsed, BOOL_INDEX)
        assert result["type"] == "BOOLEAN_AND"
        assert result["doc_ids"] == ["d2"]

    def test_boolean_and_not_dispatch(self):
        parsed = parse_query('"machine learning" AND NOT "data science"')
        result = execute_query(parsed, BOOL_INDEX)
        assert result["type"] == "BOOLEAN_AND_NOT"
        assert "d2" not in result["doc_ids"]
        assert "d1" in result["doc_ids"]

    def test_error_query_dispatch(self):
        parsed = parse_query("")
        result = execute_query(parsed, BOOL_INDEX)
        assert result["type"] == "ERROR"
        assert result["error"] is not None

    def test_no_match_returns_empty_list(self):
        parsed = parse_query('"quantum entanglement"')
        result = execute_query(parsed, BOOL_INDEX)
        assert result["doc_ids"] == []


def _build_fixture_index(documents):
    index = {}
    for doc_id, text in documents.items():
        for term, position in tokenize(text):
            index.setdefault(term, {}).setdefault(doc_id, []).append(position)
    return index


class TestBooleanQueryChainsEndToEnd:
    documents = {
        "d1": "Research and development drives modern technology",
        "d2": "Machine learning and data science are growing fields",
        "d3": "Development of cloud computing and research tools",
        "d4": "Cloud computing needs security and data science skills",
    }

    def test_expected_fixture_results(self):
        index = _build_fixture_index(self.documents)
        cases = {
            '"research and development"': ["d1"],
            '"learning and data"': ["d2"],
            '"cloud computing" AND "data science"': ["d4"],
            '"cloud computing" AND NOT "data science"': ["d3"],
            '"machine learning and data" AND NOT "cloud computing"': ["d2"],
            '"research and development" AND "cloud computing"': [],
            '"cloud computing" AND "data science" AND "security"': ["d4"],
            '"cloud computing" AND "research" AND NOT "data science"': ["d3"],
        }
        for query, expected in cases.items():
            result = execute_query(parse_query(query), index)
            assert result["doc_ids"] == expected, query

    def test_or_queries_return_union(self):
        index = _build_fixture_index(self.documents)
        cases = {
            '\"cloud computing\" OR \"data science\"': ["d2", "d3", "d4"],
            '\"research and development\" OR \"machine learning and data science\"': ["d1", "d2"],
            '\"research and development\" OR \"cloud computing\" OR \"security\"': ["d1", "d3", "d4"],
        }
        for query, expected in cases.items():
            result = execute_query(parse_query(query), index)
            assert result["type"] == "BOOLEAN_OR", query
            assert result["doc_ids"] == expected, query
