"""
tests/test_positional_index.py
==============================
Tests for positional index construction (without requiring Spark).
Tests the core logic using a mock index (built from known data).
"""

import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from positional_index import get_vocabulary, get_all_doc_ids, format_index_for_display


# ── Shared test fixture ───────────────────────────────────────────────────────

SAMPLE_INDEX = {
    "machine": {
        "d1": [1, 4, 8],
        "d2": [2, 6],
    },
    "learning": {
        "d1": [2, 5],
        "d2": [3],
    },
    "data": {
        "d1": [3],
        "d3": [1, 5],
    },
    "science": {
        "d2": [7],
        "d3": [2, 6],
    },
}


class TestGetVocabulary:
    def test_returns_all_terms(self):
        vocab = get_vocabulary(SAMPLE_INDEX)
        assert set(vocab) == {"machine", "learning", "data", "science"}

    def test_sorted_alphabetically(self):
        vocab = get_vocabulary(SAMPLE_INDEX)
        assert vocab == sorted(vocab)

    def test_empty_index(self):
        assert get_vocabulary({}) == []


class TestGetAllDocIds:
    def test_returns_all_doc_ids(self):
        ids = get_all_doc_ids(SAMPLE_INDEX)
        assert set(ids) == {"d1", "d2", "d3"}

    def test_sorted_numerically(self):
        ids = get_all_doc_ids(SAMPLE_INDEX)
        # d1 < d2 < d3 numerically
        assert ids == ["d1", "d2", "d3"]

    def test_empty_index(self):
        assert get_all_doc_ids({}) == []


class TestPositionalIndexStructure:
    def test_positions_are_sorted(self):
        """All position lists should be sorted in ascending order."""
        for term, postings in SAMPLE_INDEX.items():
            for doc_id, positions in postings.items():
                assert positions == sorted(positions), \
                    f"Positions for '{term}' in {doc_id} should be sorted"

    def test_positions_are_one_based(self):
        """Minimum position in any posting should be >= 1."""
        for term, postings in SAMPLE_INDEX.items():
            for doc_id, positions in postings.items():
                assert min(positions) >= 1, \
                    f"Positions should be 1-based, got {positions}"

    def test_positions_are_unique(self):
        """No term should appear twice at the same position in a document."""
        for term, postings in SAMPLE_INDEX.items():
            for doc_id, positions in postings.items():
                assert len(positions) == len(set(positions)), \
                    f"Duplicate position for '{term}' in {doc_id}"


class TestFormatIndexForDisplay:
    def test_non_empty_output(self):
        output = format_index_for_display(SAMPLE_INDEX)
        assert len(output) > 0

    def test_contains_terms(self):
        output = format_index_for_display(SAMPLE_INDEX)
        assert "machine" in output
        assert "learning" in output

    def test_empty_index_message(self):
        output = format_index_for_display({})
        assert "empty" in output.lower()

    def test_max_terms_limit(self):
        """max_terms should limit the number of terms shown."""
        output = format_index_for_display(SAMPLE_INDEX, max_terms=2)
        # Only 2 terms (data and learning alphabetically) should be fully shown
        lines = [l for l in output.split("\n") if "→" in l]
        assert len(lines) <= 2
