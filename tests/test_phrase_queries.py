"""
tests/test_phrase_queries.py
============================
Tests for phrase search using the positional index.
Verifies that phrase matching uses position information, not just document
intersection.
"""

import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from retrieval import phrase_search, single_term_search


# ── Test index ────────────────────────────────────────────────────────────────
# Carefully constructed so we can verify positional correctness.
#
# d1: "machine learning is great machine"
#      machine:1  learning:2  is:3  great:4  machine:5
#
# d2: "data science and machine learning"
#      data:1  science:2  and:3  machine:4  learning:5
#
# d3: "machine is learning not adjacent"  ← machine and learning NOT adjacent
#      machine:1  is:2  learning:3  not:4  adjacent:5

TEST_INDEX = {
    "machine":   {"d1": [1, 5], "d2": [4], "d3": [1]},
    "learning":  {"d1": [2],    "d2": [5], "d3": [3]},
    "is":        {"d1": [3],    "d3": [2]},
    "great":     {"d1": [4]},
    "data":      {"d2": [1]},
    "science":   {"d2": [2]},
    "and":       {"d2": [3]},
    "not":       {"d3": [4]},
    "adjacent":  {"d3": [5]},
}


class TestSingleTermSearch:
    def test_term_found_in_multiple_docs(self):
        result = single_term_search("machine", TEST_INDEX)
        assert set(result.keys()) == {"d1", "d2", "d3"}

    def test_tf_counts(self):
        result = single_term_search("machine", TEST_INDEX)
        # d1 has machine at positions 1 and 5 → TF=2
        assert result["d1"]["tf"] == 2
        assert result["d2"]["tf"] == 1
        assert result["d3"]["tf"] == 1

    def test_positions_returned(self):
        result = single_term_search("machine", TEST_INDEX)
        assert result["d1"]["positions"] == [1, 5]

    def test_term_not_found(self):
        result = single_term_search("blockchain", TEST_INDEX)
        assert result == {}

    def test_case_insensitive(self):
        result_lower = single_term_search("machine", TEST_INDEX)
        result_upper = single_term_search("MACHINE", TEST_INDEX)
        assert result_lower == result_upper


class TestPhraseSearch:
    def test_phrase_found_in_d1(self):
        """'machine learning' is consecutive in d1 at positions 1,2."""
        result = phrase_search("machine learning", TEST_INDEX)
        assert "d1" in result
        assert 1 in result["d1"]["start_positions"]

    def test_phrase_found_in_d2(self):
        """'machine learning' is consecutive in d2 at positions 4,5."""
        result = phrase_search("machine learning", TEST_INDEX)
        assert "d2" in result
        assert 4 in result["d2"]["start_positions"]

    def test_phrase_NOT_found_in_d3(self):
        """
        In d3: machine is at 1, learning is at 3 (NOT adjacent).
        'machine learning' should NOT match d3.
        """
        result = phrase_search("machine learning", TEST_INDEX)
        assert "d3" not in result, \
            "d3 should not match because 'machine' and 'learning' are not adjacent"

    def test_phrase_order_matters(self):
        """'learning machine' should NOT match if order is reversed."""
        result = phrase_search("learning machine", TEST_INDEX)
        # In d1: learning=2, machine=5 → not adjacent in correct order
        # In d2: learning=5, machine=4 → reversed, so no match
        assert "d1" not in result
        assert "d2" not in result

    def test_single_word_phrase(self):
        """Single word phrase behaves like single-term search."""
        result = phrase_search("machine", TEST_INDEX)
        assert set(result.keys()) == {"d1", "d2", "d3"}

    def test_phrase_not_in_corpus(self):
        """Phrase that doesn't exist returns empty dict."""
        result = phrase_search("quantum computing", TEST_INDEX)
        assert result == {}

    def test_phrase_start_positions(self):
        """The start positions dict is populated correctly."""
        result = phrase_search("data science", TEST_INDEX)
        assert "d2" in result
        assert result["d2"]["start_positions"] == [1]

    def test_multiple_phrase_occurrences(self):
        """
        If a phrase appears multiple times in a document, all start
        positions are reported.
        
        We add a special index entry for this test.
        """
        multi_index = {
            "hello": {"d1": [1, 4]},
            "world": {"d1": [2, 5]},
        }
        result = phrase_search("hello world", multi_index)
        assert "d1" in result
        assert set(result["d1"]["start_positions"]) == {1, 4}

    def test_three_word_phrase(self):
        """
        Three-word phrase: 'data science and' in d2 at position 1.
        data:1, science:2, and:3 → consecutive, should match starting at 1.
        """
        result = phrase_search("data science and", TEST_INDEX)
        assert "d2" in result
        assert 1 in result["d2"]["start_positions"]

    def test_three_word_phrase_partial_match_excluded(self):
        """
        'data science machine' should NOT match d2 because:
        data:1, science:2, machine:4 (not consecutive after science).
        """
        result = phrase_search("data science machine", TEST_INDEX)
        assert "d2" not in result
