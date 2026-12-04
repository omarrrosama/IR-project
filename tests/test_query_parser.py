"""Regression tests for quoted phrases and Boolean query chains."""

import os
import sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from query_parser import parse_query


class TestQueryParser:
    def test_phrases_and_boolean_chains(self):
        assert parse_query('"research and development"')["type"] == "PHRASE"
        assert parse_query('"research and development"')["operands"] == ["research and development"]
        assert parse_query('"learning and data"')["type"] == "PHRASE"
        assert parse_query('"cloud computing" AND "data science"')["type"] == "BOOLEAN_AND"
        assert parse_query('"cloud computing" AND NOT "data science"')["type"] == "BOOLEAN_AND_NOT"
        parsed = parse_query('"machine learning and data" AND NOT "cloud computing"')
        assert parsed["type"] == "BOOLEAN_AND_NOT"
        assert len(parsed["clauses"]) == 2
        parsed = parse_query('"a b" AND "c d" AND "e f"')
        assert parsed["type"] == "BOOLEAN_AND"
        assert len(parsed["clauses"]) == 3

    def test_and_inside_word_is_not_operator(self):
        assert parse_query("android")["type"] == "SINGLE_TERM"

    def test_malformed_queries_are_errors(self):
        for query in ('"x y" AND', 'AND "x y"', '"x y AND z', '"a" NOT "b"', "", "   "):
            assert parse_query(query)["type"] == "ERROR", query

    def test_operators_are_case_insensitive(self):
        assert parse_query("Cloud AND Data")["type"] == "BOOLEAN_AND"
        parsed = parse_query('\"machine learning\" oR \"data science\"')
        assert parsed["type"] == "BOOLEAN_OR"
        assert parsed["operands"] == ["machine learning", "data science"]

    def test_or_inside_quotes_is_phrase_text(self):
        parsed = parse_query('\"research or development\"')
        assert parsed["type"] == "PHRASE"
        assert parsed["operands"] == ["research or development"]

    def test_malformed_or_queries_are_errors(self):
        for query in ('\"x y\" OR', 'OR \"x y\"'):
            assert parse_query(query)["type"] == "ERROR", query
