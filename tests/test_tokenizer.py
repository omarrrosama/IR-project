"""
tests/test_tokenizer.py
=======================
Tests for the tokenizer module.
"""

import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from tokenizer import tokenize, tokenize_query


class TestTokenize:
    """Tests for the tokenize() function."""

    def test_basic_tokenization(self):
        """Words are lowercased and positions start at 1."""
        result = tokenize("Machine Learning")
        assert result == [("machine", 1), ("learning", 2)]

    def test_punctuation_stripped(self):
        """Punctuation at word boundaries is removed."""
        result = tokenize("machine, learning.")
        assert result == [("machine", 1), ("learning", 2)]

    def test_exclamation_stripped(self):
        result = tokenize("Hello! World!")
        assert result == [("hello", 1), ("world", 2)]

    def test_positions_are_one_based(self):
        """Position of first word is 1."""
        result = tokenize("first second third")
        assert result[0] == ("first", 1)
        assert result[1] == ("second", 2)
        assert result[2] == ("third", 3)

    def test_stop_words_kept(self):
        """Stop words are intentionally kept for phrase matching."""
        result = tokenize("machine learning is great")
        tokens = [t for t, _ in result]
        assert "is" in tokens, "Stop word 'is' should be kept"

    def test_empty_string(self):
        """Empty string returns empty list."""
        assert tokenize("") == []

    def test_whitespace_only(self):
        """Whitespace-only string returns empty list."""
        assert tokenize("   ") == []

    def test_numbers_kept(self):
        """Numeric tokens are preserved."""
        result = tokenize("version 2 release")
        tokens = [t for t, _ in result]
        assert "2" in tokens

    def test_hyphen_inside_word(self):
        """Hyphens inside words are preserved."""
        result = tokenize("state-of-the-art")
        # The word should remain intact (hyphens are internal)
        tokens = [t for t, _ in result]
        assert len(tokens) == 1
        assert tokens[0] == "state-of-the-art"

    def test_multiple_spaces(self):
        """Multiple spaces between words do not create empty tokens."""
        result = tokenize("hello   world")
        assert len(result) == 2

    def test_requested_example_and_unstemmed_tokens(self):
        assert tokenize("Machine learning is great!") == [
            ("machine", 1), ("learning", 2), ("is", 3), ("great", 4)
        ]
        assert tokenize_query("machines does Apple's") == ["machines", "does", "apple's"]

    def test_unicode_and_arabic_marks(self):
        assert tokenize_query("café") == ["café"]
        assert tokenize_query("مُحَرِّك") == ["محرك"]

    def test_hyphen_punctuation_and_consecutive_positions(self):
        assert tokenize("...state-of-the-art, next!") == [
            ("state-of-the-art", 1), ("next", 2)
        ]


class TestTokenizeQuery:
    """Tests for the tokenize_query() function."""

    def test_returns_flat_list(self):
        result = tokenize_query("machine learning")
        assert isinstance(result, list)
        assert all(isinstance(t, str) for t in result)

    def test_no_positions(self):
        """tokenize_query returns tokens, not (token, pos) pairs."""
        result = tokenize_query("machine learning")
        assert result == ["machine", "learning"]

    def test_case_insensitive(self):
        result = tokenize_query("Machine LEARNING")
        assert result == ["machine", "learning"]

    def test_empty(self):
        assert tokenize_query("") == []

    def test_plural_and_other_words_are_not_stemmed(self):
        assert tokenize_query("machines caches sizes does news") == [
            "machines", "caches", "sizes", "does", "news"
        ]
