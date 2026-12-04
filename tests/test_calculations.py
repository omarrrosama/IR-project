"""
tests/test_calculations.py
==========================
Tests for TF, DF, IDF, WeightedTF, TF-IDF, vector lengths, and normalization.
All expected values are manually calculated and verified.
"""

import sys
import os
import math
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from calculations import (
    compute_tf, compute_df, compute_idf, compute_weighted_tf,
    compute_tfidf, compute_doc_lengths, compute_normalized_tfidf, compute_all,
)


# ── Test fixture ──────────────────────────────────────────────────────────────
# Small known index for manual verification
#
# d1: "machine learning machine"  → machine:[1,3], learning:[2]
# d2: "data science"              → data:[1], science:[2]
# d3: "machine data"              → machine:[1], data:[2]

SAMPLE_INDEX = {
    "machine":  {"d1": [1, 3], "d3": [1]},
    "learning": {"d1": [2]},
    "data":     {"d2": [1], "d3": [2]},
    "science":  {"d2": [2]},
}
DOC_IDS = ["d1", "d2", "d3"]
N = 3


class TestTF:
    def setup_method(self):
        self.tf = compute_tf(SAMPLE_INDEX, DOC_IDS)

    def test_machine_d1_tf(self):
        # "machine" appears 2 times in d1 (positions 1 and 3)
        assert self.tf["machine"]["d1"] == 2

    def test_machine_d3_tf(self):
        assert self.tf["machine"]["d3"] == 1

    def test_machine_d2_tf(self):
        # "machine" does not appear in d2
        assert self.tf["machine"]["d2"] == 0

    def test_learning_d1_tf(self):
        assert self.tf["learning"]["d1"] == 1

    def test_learning_d2_tf(self):
        assert self.tf["learning"]["d2"] == 0

    def test_all_docs_covered(self):
        for term in SAMPLE_INDEX:
            for doc_id in DOC_IDS:
                assert doc_id in self.tf[term]


class TestDF:
    def setup_method(self):
        self.df = compute_df(SAMPLE_INDEX)

    def test_machine_df(self):
        # "machine" appears in d1 and d3 → DF = 2
        assert self.df["machine"] == 2

    def test_learning_df(self):
        # "learning" only in d1 → DF = 1
        assert self.df["learning"] == 1

    def test_science_df(self):
        # "science" only in d2 → DF = 1
        assert self.df["science"] == 1

    def test_data_df(self):
        # "data" in d2 and d3 → DF = 2
        assert self.df["data"] == 2


class TestIDF:
    def setup_method(self):
        df = compute_df(SAMPLE_INDEX)
        self.idf = compute_idf(df, N)

    def test_machine_idf(self):
        # IDF = log10(3/2) ≈ 0.1761
        expected = math.log10(3 / 2)
        assert abs(self.idf["machine"] - expected) < 1e-6

    def test_learning_idf(self):
        # IDF = log10(3/1) ≈ 0.4771
        expected = math.log10(3 / 1)
        assert abs(self.idf["learning"] - expected) < 1e-6

    def test_zero_df_handled(self):
        # Edge case: DF=0 should give IDF=0, not division by zero
        idf_zero = compute_idf({"ghost": 0}, N)
        assert idf_zero["ghost"] == 0.0

    def test_zero_N_handled(self):
        # No documents at all
        df = {"word": 1}
        idf = compute_idf(df, 0)
        assert idf["word"] == 0.0


class TestWeightedTF:
    def setup_method(self):
        tf = compute_tf(SAMPLE_INDEX, DOC_IDS)
        self.wtf = compute_weighted_tf(tf)

    def test_machine_d1_weighted(self):
        # TF=2 → WTF = 1 + log10(2) ≈ 1.3010
        expected = 1 + math.log10(2)
        assert abs(self.wtf["machine"]["d1"] - expected) < 1e-6

    def test_machine_d3_weighted(self):
        # TF=1 → WTF = 1 + log10(1) = 1.0
        assert abs(self.wtf["machine"]["d3"] - 1.0) < 1e-6

    def test_zero_tf_gives_zero(self):
        # TF=0 → WTF = 0
        assert self.wtf["machine"]["d2"] == 0.0

    def test_learning_d1_weighted(self):
        # TF=1 → WTF = 1.0
        assert abs(self.wtf["learning"]["d1"] - 1.0) < 1e-6


class TestTFIDF:
    def setup_method(self):
        tf = compute_tf(SAMPLE_INDEX, DOC_IDS)
        df = compute_df(SAMPLE_INDEX)
        idf = compute_idf(df, N)
        wtf = compute_weighted_tf(tf)
        self.tfidf = compute_tfidf(wtf, idf)
        self.idf = idf
        self.wtf = wtf

    def test_machine_d1_tfidf(self):
        # TF-IDF = WTF(machine, d1) × IDF(machine)
        expected = self.wtf["machine"]["d1"] * self.idf["machine"]
        assert abs(self.tfidf["machine"]["d1"] - expected) < 1e-9

    def test_zero_tf_gives_zero_tfidf(self):
        # machine not in d2, so TF-IDF = 0
        assert self.tfidf["machine"]["d2"] == 0.0


class TestDocLengths:
    def setup_method(self):
        tf = compute_tf(SAMPLE_INDEX, DOC_IDS)
        df = compute_df(SAMPLE_INDEX)
        idf = compute_idf(df, N)
        wtf = compute_weighted_tf(tf)
        tfidf = compute_tfidf(wtf, idf)
        self.lengths = compute_doc_lengths(tfidf, DOC_IDS)
        self.tfidf = tfidf

    def test_all_docs_have_length(self):
        for doc_id in DOC_IDS:
            assert doc_id in self.lengths

    def test_lengths_non_negative(self):
        for doc_id in DOC_IDS:
            assert self.lengths[doc_id] >= 0.0

    def test_length_formula(self):
        # Manually verify d1's length
        # d1 has machine (tfidf=x) and learning (tfidf=y)
        # length = sqrt(x^2 + y^2)
        machine_tfidf_d1 = self.tfidf["machine"]["d1"]
        learning_tfidf_d1 = self.tfidf["learning"]["d1"]
        expected = math.sqrt(machine_tfidf_d1**2 + learning_tfidf_d1**2)
        assert abs(self.lengths["d1"] - expected) < 1e-9


class TestNormalization:
    def setup_method(self):
        tf = compute_tf(SAMPLE_INDEX, DOC_IDS)
        df = compute_df(SAMPLE_INDEX)
        idf = compute_idf(df, N)
        wtf = compute_weighted_tf(tf)
        tfidf = compute_tfidf(wtf, idf)
        lengths = compute_doc_lengths(tfidf, DOC_IDS)
        self.norm = compute_normalized_tfidf(tfidf, lengths)
        self.tfidf = tfidf
        self.lengths = lengths

    def test_normalized_values_between_0_and_1(self):
        for term, doc_scores in self.norm.items():
            for doc_id, score in doc_scores.items():
                assert 0.0 <= score <= 1.0 + 1e-9, \
                    f"Normalized score out of range: {term} {doc_id} = {score}"

    def test_document_vector_magnitude_is_one(self):
        """After normalization, each document's vector length should be ~1."""
        for doc_id in DOC_IDS:
            sq_sum = sum(
                self.norm.get(term, {}).get(doc_id, 0.0) ** 2
                for term in SAMPLE_INDEX
            )
            magnitude = math.sqrt(sq_sum)
            # Allow small floating-point tolerance
            assert abs(magnitude - 1.0) < 1e-6 or magnitude == 0.0, \
                f"Doc {doc_id} magnitude = {magnitude}, expected ~1.0"

    def test_zero_length_handled(self):
        """Zero-length document vector should not cause division by zero."""
        # Artificially inject a zero-length scenario
        tfidf_zero = {"word": {"empty_doc": 0.0}}
        lengths_zero = {"empty_doc": 0.0}
        norm = compute_normalized_tfidf(tfidf_zero, lengths_zero)
        assert norm["word"]["empty_doc"] == 0.0


class TestComputeAll:
    def test_returns_all_keys(self):
        result = compute_all(SAMPLE_INDEX, DOC_IDS)
        expected_keys = ["tf", "df", "idf", "weighted_tf", "tfidf", "lengths", "norm_tfidf", "N"]
        for k in expected_keys:
            assert k in result

    def test_N_matches_doc_count(self):
        result = compute_all(SAMPLE_INDEX, DOC_IDS)
        assert result["N"] == len(DOC_IDS)
