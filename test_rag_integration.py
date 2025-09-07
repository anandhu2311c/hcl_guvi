"""
Test script to verify RAG integration functionality
"""
import os
from dotenv import load_dotenv

load_dotenv()

def test_rag_imports():
    """Test if all RAG dependencies can be imported"""
    try:
        import PyPDF2
        print("✅ PyPDF2 imported successfully")
        
        import docx
        print("✅ python-docx imported successfully")
        
        from sentence_transformers import SentenceTransformer
        print("✅ sentence-transformers imported successfully")
        
        import pinecone
        print("✅ pinecone-client imported successfully")
        
        from langchain.text_splitter import RecursiveCharacterTextSplitter
        print("✅ langchain imported successfully")
        
        import numpy as np
        print("✅ numpy imported successfully")
        
        return True
    except ImportError as e:
        print(f"❌ Import error: {e}")
        return False

def test_embedding_model():
    """Test if the embedding model can be loaded"""
    try:
        from sentence_transformers import SentenceTransformer
        
        print("Loading embedding model...")
        model = SentenceTransformer('all-MiniLM-L6-v2')
        print("✅ Embedding model loaded successfully")
        
        # Test encoding
        test_text = ["This is a test sentence for embedding generation."]
        embeddings = model.encode(test_text)
        print(f"✅ Test embedding shape: {embeddings.shape}")
        
        return True
    except Exception as e:
        print(f"❌ Embedding model error: {e}")
        return False

def test_text_processing():
    """Test text chunking functionality"""
    try:
        from langchain.text_splitter import RecursiveCharacterTextSplitter
        
        text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=500,
            chunk_overlap=50,
            length_function=len,
        )
        
        test_text = "This is a long text that needs to be chunked for processing. " * 20
        chunks = text_splitter.split_text(test_text)
        
        print(f"✅ Text chunking successful. Generated {len(chunks)} chunks")
        return True
    except Exception as e:
        print(f"❌ Text processing error: {e}")
        return False

def main():
    """Run all RAG integration tests"""
    print("🧪 Testing RAG Integration...")
    print("=" * 50)
    
    tests = [
        ("Import Test", test_rag_imports),
        ("Embedding Model Test", test_embedding_model),
        ("Text Processing Test", test_text_processing)
    ]
    
    results = []
    for test_name, test_func in tests:
        print(f"\n📋 {test_name}:")
        result = test_func()
        results.append(result)
        print("-" * 30)
    
    print("\n📊 Test Summary:")
    print(f"✅ Passed: {sum(results)}/{len(results)}")
    if all(results):
        print("🎉 All RAG integration tests passed!")
        print("\n🚀 Ready to use RAG features:")
        print("   - Resume upload and processing")
        print("   - Contextual question generation")
        print("   - Personalized evaluation and summary")
    else:
        print("❌ Some tests failed. Check the error messages above.")

if __name__ == "__main__":
    main()
