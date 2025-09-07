"""
Quick test script to verify Groq API connection
Run this before using the main app to ensure everything is working
"""

import os
from dotenv import load_dotenv
from groq import Groq

load_dotenv()

def test_groq_connection():
    """Test the Groq API connection"""
    api_key = os.environ.get("GROQ_API_KEY")
    
    if not api_key or api_key == "YOUR_GROQ_API_KEY_HERE":
        print("❌ Error: GROQ_API_KEY not set in .env file")
        print("Please add your Groq API key to the .env file")
        return False
    
    try:
        client = Groq(api_key=api_key)
        
        # Test with a simple prompt
        response = client.chat.completions.create(
            messages=[
                {"role": "system", "content": "You are a helpful assistant. Respond with 'Connection successful!' if you receive this message."}
            ],
            model="openai/gpt-oss-120b",
            max_tokens=50,
            temperature=0.1
        )
        
        result = response.choices[0].message.content
        print(f"✅ Groq API connection successful!")
        print(f"Response: {result}")
        return True
        
    except Exception as e:
        print(f"❌ Error connecting to Groq API: {e}")
        print("Please check your API key and internet connection")
        return False

if __name__ == "__main__":
    print("🧪 Testing Groq API connection...")
    test_groq_connection()
