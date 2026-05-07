#!/usr/bin/env python3
"""
Test script to verify ChromaDB persistence is working correctly.
"""
import os
import shutil
from pathlib import Path

from dotenv import load_dotenv

from rag_assistant import answer_query, build_vector_store, load_vector_store


def test_persistence():
    load_dotenv()

    # Create a test PDF path (you can replace this with a real PDF)
    test_pdf = Path("test_sample.pdf")
    persist_dir = Path("./test_chroma_db")

    # Clean up previous test
    if persist_dir.exists():
        shutil.rmtree(persist_dir)
        print(f"🧹 Cleaned up previous test data from {persist_dir}")

    # Check if test PDF exists
    if not test_pdf.exists():
        print(f"❌ Test PDF not found at {test_pdf}")
        print("   Please provide a PDF file named 'test_sample.pdf' in the project root")
        return False

    try:
        print("\n" + "="*60)
        print("🧪 Testing ChromaDB Persistence")
        print("="*60)

        # Step 1: Build vector store
        print("\n📍 Step 1: Building vector store and persisting...")
        vectordb = build_vector_store(test_pdf, persist_dir)

        # Step 2: Check if files were created
        print("\n📍 Step 2: Checking if persist directory was created...")
        if persist_dir.exists():
            print(f"✅ Persist directory created: {persist_dir.absolute()}")
            files = list(persist_dir.rglob("*"))
            print(f"   Contains {len(files)} files/folders:")
            for f in files[:10]:  # Show first 10
                print(f"   - {f.relative_to(persist_dir)}")
            if len(files) > 10:
                print(f"   ... and {len(files) - 10} more")
        else:
            print(f"❌ Persist directory NOT created at {persist_dir}")
            return False

        # Step 3: Test loading from persistence
        print("\n📍 Step 3: Loading vector store from persistence...")
        vectordb_loaded = load_vector_store(persist_dir)
        print("✅ Successfully loaded vector store from disk")

        # Step 4: Test a simple query
        print("\n📍 Step 4: Testing query with loaded vector store...")
        query = "What is the main topic?"
        result = answer_query(vectordb_loaded, query)
        print(f"✅ Query executed successfully")
        print(f"   Answer: {result['result'][:100]}...")

        # Step 5: Cleanup
        print("\n📍 Step 5: Cleaning up test data...")
        shutil.rmtree(persist_dir)
        print(f"✅ Test data cleaned up")

        print("\n" + "="*60)
        print("✅ ALL PERSISTENCE TESTS PASSED!")
        print("="*60)
        print("\n💡 ChromaDB is persisting data correctly!")
        print(f"   Default persist directory: {os.getenv('PERSIST_DIRECTORY', './chroma_db')}")
        return True

    except Exception as e:
        print(f"\n❌ ERROR during persistence test: {e}")
        import traceback
        traceback.print_exc()
        return False


if __name__ == "__main__":
    success = test_persistence()
    exit(0 if success else 1)
