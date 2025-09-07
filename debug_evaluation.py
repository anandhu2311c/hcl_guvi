#!/usr/bin/env python3
"""
Test the evaluate_answer function to debug the issue
"""

import os
import sys
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from dotenv import load_dotenv
from groq import Groq

load_dotenv()

# Initialize the Groq client
client = Groq(api_key=os.environ.get("GROQ_API_KEY"))

def test_evaluate_answer():
    """Test the evaluate_answer function"""
    
    # Simple test data
    question = "What is your experience with Python?"
    answer = "I have 3 years of experience with Python, working on web applications and data analysis."
    question_type = "technical"
    role = "Software Engineer"
    
    evaluation_criteria = {
        "technical": "technical accuracy, problem-solving approach, code quality (if applicable), and depth of understanding",
        "behavioral": "use of STAR format, real examples, leadership qualities, and communication skills",
        "general": "clarity, relevance, and depth of response"
    }
    
    criteria = evaluation_criteria.get(question_type, evaluation_criteria["general"])
    
    prompt = f"""
    You are an expert interviewer evaluating a candidate for a {role} position.
    
    Question: {question}
    Answer: {answer}
    Question Type: {question_type}
    
    Evaluate this answer based on {criteria}.
    
    Provide your response in the following JSON format:
    {{
        "score": <score out of 10>,
        "strengths": ["strength1", "strength2"],
        "weaknesses": ["weakness1", "weakness2"],
        "feedback": "detailed feedback paragraph",
        "suggestions": ["improvement suggestion1", "improvement suggestion2"]
    }}
    """
    
    print("🧪 Testing evaluate_answer function...")
    print(f"Question: {question}")
    print(f"Answer: {answer}")
    print()
    
    try:
        # Check if API key is available
        if not client.api_key:
            raise ValueError("Groq API key is not configured")
            
        chat_completion = client.chat.completions.create(
            messages=[{"role": "system", "content": prompt}],
            model="openai/gpt-oss-120b",
            temperature=0.5,
            max_tokens=512,
        )
        response = chat_completion.choices[0].message.content.strip()
        
        print("✅ Raw API Response:")
        print(response)
        print()
        
        # Try to parse JSON response
        import json
        try:
            evaluation = json.loads(response)
            print("✅ Successfully parsed JSON:")
            print(json.dumps(evaluation, indent=2))
            return evaluation
        except json.JSONDecodeError as e:
            print(f"❌ JSON parsing failed: {e}")
            print("Trying to extract JSON from response...")
            
            # Try to extract content between JSON markers
            import re
            json_match = re.search(r'\{.*\}', response, re.DOTALL)
            if json_match:
                try:
                    evaluation = json.loads(json_match.group())
                    print("✅ Successfully extracted and parsed JSON:")
                    print(json.dumps(evaluation, indent=2))
                    return evaluation
                except:
                    print("❌ Failed to parse extracted JSON")
            else:
                print("❌ No JSON structure found in response")
                
            raise json.JSONDecodeError("Could not parse JSON from response", response, 0)
                
    except Exception as e:
        print(f"❌ Error during evaluation: {e}")
        
        # Return fallback evaluation
        fallback = {
            "score": 7,
            "strengths": ["Good effort"],
            "weaknesses": ["Could be more detailed"],
            "feedback": "Your answer shows understanding but could benefit from more specific examples.",
            "suggestions": ["Provide more concrete examples", "Elaborate on your thought process"]
        }
        print("✅ Using fallback evaluation:")
        print(json.dumps(fallback, indent=2))
        return fallback

if __name__ == "__main__":
    result = test_evaluate_answer()
    print()
    print(f"✅ Final result type: {type(result)}")
    print(f"✅ Final result: {result}")
