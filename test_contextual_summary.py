"""
Test script to validate the contextual summary function works correctly
"""
import os
from dotenv import load_dotenv

load_dotenv()

# Import the functions from app.py
import sys
sys.path.append('.')

def test_contextual_summary():
    """Test the contextual summary generation with mock data"""
    
    try:
        # Import from app.py
        from app import generate_final_summary_with_context
        
        # Mock interview data
        mock_interview_data = {
            "role": "Software Engineer",
            "domain": "Backend", 
            "interview_mode": "Technical Interview",
            "questions": [
                {"question": "Explain RESTful API design principles"},
                {"question": "How do you handle database transactions?"},
                {"question": "Describe your experience with microservices"}
            ],
            "answers": [
                "RESTful APIs should follow HTTP methods, be stateless, and have clear resource-based URLs",
                "I use ACID properties and implement transaction boundaries carefully",
                "I've worked with Docker and Kubernetes to deploy microservices"
            ],
            "evaluations": [
                {"score": 8, "feedback": "Good understanding"},
                {"score": 7, "feedback": "Solid approach"},
                {"score": 6, "feedback": "Basic knowledge"}
            ]
        }
        
        # Mock resume context
        mock_resume_context = """
        John Doe is a Senior Software Engineer with 5 years of experience in backend development.
        Experience with Python, Django, PostgreSQL, and AWS.
        Previously worked at TechCorp building REST APIs for e-commerce platform.
        Led migration from monolith to microservices architecture.
        Strong background in database optimization and system scalability.
        """
        
        print("🧪 Testing contextual summary generation...")
        
        # Generate contextual summary
        summary = generate_final_summary_with_context(mock_interview_data, mock_resume_context)
        
        if summary and isinstance(summary, str) and len(summary) > 100:
            print("✅ Contextual summary generated successfully!")
            print(f"📝 Summary length: {len(summary)} characters")
            print("\n📋 Sample summary preview:")
            print("-" * 50)
            print(summary[:300] + "..." if len(summary) > 300 else summary)
            print("-" * 50)
            return True
        else:
            print("❌ Contextual summary generation failed or returned invalid data")
            print(f"Returned: {type(summary)} - {summary}")
            return False
            
    except Exception as e:
        print(f"❌ Error testing contextual summary: {e}")
        return False

def test_data_structure():
    """Test that the data structure handling works correctly"""
    
    try:
        from app import generate_final_summary_with_context
        
        # Test with simplified data structure to match actual app behavior
        simple_data = {
            "questions": ["What is your experience?", "How do you solve problems?"],
            "answers": ["I have 3 years experience", "I break down complex problems"],
            "role": "Developer",
            "domain": "Web Development"
        }
        
        resume_context = "Experienced developer with web development background"
        
        summary = generate_final_summary_with_context(simple_data, resume_context)
        
        if summary and "Error" not in summary:
            print("✅ Data structure handling test passed!")
            return True
        else:
            print(f"❌ Data structure test failed: {summary}")
            return False
            
    except Exception as e:
        print(f"❌ Data structure test error: {e}")
        return False

def main():
    """Run contextual summary tests"""
    print("🧪 Testing RAG Contextual Summary Functionality...")
    print("=" * 60)
    
    tests = [
        ("Contextual Summary Generation", test_contextual_summary),
        ("Data Structure Handling", test_data_structure)
    ]
    
    results = []
    for test_name, test_func in tests:
        print(f"\n📋 {test_name}:")
        result = test_func()
        results.append(result)
        print("-" * 40)
    
    print("\n📊 Test Summary:")
    print(f"✅ Passed: {sum(results)}/{len(results)}")
    
    if all(results):
        print("🎉 All contextual summary tests passed!")
        print("\n✨ RAG features are working correctly:")
        print("   - Resume context integration")
        print("   - Personalized summary generation") 
        print("   - Data structure handling")
    else:
        print("❌ Some tests failed. Check the error messages above.")

if __name__ == "__main__":
    main()
