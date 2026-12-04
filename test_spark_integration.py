"""
test_spark_integration.py
=========================
Direct integration test to verify PySpark genuinely executes.
Run with:
    python test_spark_integration.py

This script:
1. Creates a SparkSession
2. Distributes documents as an RDD
3. Runs flatMap / combineByKey
4. Collects the positional index
5. Verifies the results
6. Stops Spark

If Java is not installed, the error is printed clearly.
"""

import sys
import os

# Put the project on the path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from spark_engine import build_positional_index_spark, get_spark, stop_spark

# ── Mini test corpus ──────────────────────────────────────────────────────────
TEST_DOCS = {
    "d1": "machine learning is great machine",
    "d2": "data science and machine learning",
    "d3": "cloud computing transforms technology",
}

def run():
    print("=" * 60)
    print("  PySpark Integration Test")
    print("=" * 60)

    # Step 1: Try to get a Spark session
    print("\n[1] Starting SparkSession...")
    spark, error = get_spark()
    if error:
        print(f"\n  SPARK ERROR: {error}")
        print("\n  CONCLUSION: Spark could NOT be started.")
        print("  This is likely because Java is not installed or JAVA_HOME is not set.")
        return False

    print(f"  SparkSession started. Version: {spark.version}")
    print(f"  Spark master: {spark.sparkContext.master}")

    # Step 2: Build positional index via Spark
    print("\n[2] Building Positional Index via PySpark...")
    index, error = build_positional_index_spark(TEST_DOCS)
    if error:
        print(f"\n  ERROR during Spark processing: {error}")
        return False

    print(f"  Index built successfully.")
    print(f"  Vocabulary size: {len(index)} terms")

    # Step 3: Verify the index
    print("\n[3] Verifying index contents...")
    all_ok = True

    # machine should be in d1 and d2 (d3 contains only cloud computing technology)
    if "machine" not in index:
        print("  FAIL: 'machine' not in index!")
        all_ok = False
    else:
        machine_docs = set(index["machine"].keys())
        if machine_docs != {"d1", "d2"}:
            print(f"  FAIL: 'machine' docs = {machine_docs}, expected {{d1, d2}}")
            all_ok = False
        else:
            print(f"  PASS: 'machine' found in {machine_docs}")

    # In d1: machine at positions 1 and 5
    if "machine" in index and "d1" in index["machine"]:
        pos = index["machine"]["d1"]
        if 1 in pos and 5 in pos:
            print(f"  PASS: 'machine' in d1 at positions {pos}")
        else:
            print(f"  FAIL: 'machine' in d1 at {pos}, expected [1, 5]")
            all_ok = False

    # learning should only be in d1 and d2
    if "learning" in index:
        learning_docs = set(index["learning"].keys())
        if learning_docs == {"d1", "d2"}:
            print(f"  PASS: 'learning' found in {learning_docs}")
        else:
            print(f"  FAIL: 'learning' docs = {learning_docs}")
            all_ok = False

    # cloud should only be in d3
    if "cloud" in index:
        cloud_docs = set(index["cloud"].keys())
        if cloud_docs == {"d3"}:
            print(f"  PASS: 'cloud' found in {cloud_docs}")
        else:
            print(f"  FAIL: 'cloud' docs = {cloud_docs}")
            all_ok = False

    # Step 4: Show part of the index
    print("\n[4] Sample index entries:")
    for term in sorted(index.keys())[:10]:
        postings = index[term]
        postings_str = ", ".join(f"{d}:{p}" for d, p in sorted(postings.items()))
        print(f"    {term:15s} → {postings_str}")

    # Step 5: Stop Spark
    print("\n[5] Stopping Spark...")
    stop_spark()
    print("  Spark stopped cleanly.")

    print("\n" + "=" * 60)
    if all_ok:
        print("  RESULT: ALL CHECKS PASSED — PySpark is genuinely working.")
    else:
        print("  RESULT: SOME CHECKS FAILED — See errors above.")
    print("=" * 60)
    return all_ok


if __name__ == "__main__":
    success = run()
    sys.exit(0 if success else 1)
