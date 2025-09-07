#!/usr/bin/env python3
"""
Test the enhanced evaluate_answer function with domain parameter
"""

import os
import sys
import json
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from dotenv import load_dotenv
from groq import Groq

load_dotenv()

# Initialize the Groq client
client = Groq(api_key=os.environ.get("GROQ_API_KEY"))

def test_evaluate_with_domain():
    """Test the evaluate_answer function with domain parameter"""
    
    question = "How do you optimize React component performance?"
    answer = "I use React.memo to prevent unnecessary re-renders, implement useMemo and useCallback for expensive calculations, and use lazy loading for components."
    question_type = "technical"
    role = "Software Engineer"
    domain = "Frontend"
    
    print("🧪 Testing Enhanced Evaluation with Domain...")
    print(f"Question: {question}")
    print(f"Answer: {answer}")
    print(f"Role: {role}")
    print(f"Domain: {domain}")
    print()
    
    # Enhanced role and domain-specific evaluation criteria
    role_domain_criteria = {
        "technical": f"technical accuracy specific to {domain}, problem-solving approach relevant to {role} in {domain}, best practices for {domain}, depth of understanding of {domain} concepts",
        "behavioral": f"use of STAR format with examples relevant to {role} work, leadership qualities expected in {role}, communication skills important for {domain} professionals, real scenarios from {role} experience",
        "general": f"clarity and relevance to {role} position, depth of response showing {domain} knowledge, professional communication expected from {role}"
    }
    criteria = role_domain_criteria.get(question_type, role_domain_criteria["general"])
    
    prompt = f"""
    You are an expert interviewer evaluating a candidate for a {role} position specializing in {domain}.
    
    Question: {question}
    Answer: {answer}
    Question Type: {question_type}
    Role: {role}
    Domain: {domain}
    
    Evaluate this answer specifically for a {role} role in {domain}. Consider:
    {criteria}
    
    For technical questions: Focus on {domain}-specific knowledge, tools, and practices.
    For behavioral questions: Look for examples relevant to {role} work in {domain} context.
    
    Provide detailed, role-specific feedback that helps the candidate understand what {role} professionals in {domain} should demonstrate.
    
    Provide your response in the following JSON format:
    {{
        "score": <score out of 10>,
        "strengths": ["strength1", "strength2"],
        "weaknesses": ["weakness1", "weakness2"],
        "feedback": "detailed feedback paragraph",
        "suggestions": ["improvement suggestion1", "improvement suggestion2"]
    }}
    """
    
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
        
        print("✅ Raw Evaluation Response:")
        print(response)
        print()
        
        # Try to parse JSON response
        try:
            evaluation = json.loads(response)
            print("✅ Successfully parsed evaluation:")
            print(json.dumps(evaluation, indent=2))
            return evaluation
        except json.JSONDecodeError as e:
            print(f"❌ JSON parsing failed: {e}")
            print("Trying to extract JSON from response...")
            
            # If JSON parsing fails, try to extract content between JSON markers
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
                
    except json.JSONDecodeError as e:
        print(f"❌ JSON Error: {e}")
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
        
    except Exception as e:
        print(f"❌ General Error: {e}")
        print(f"❌ Error type: {type(e)}")
        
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
    result = test_evaluate_with_domain()
    print()
    print(f"✅ Final result type: {type(result)}")
    print(f"✅ Final result is None: {result is None}")
    if result:
        print(f"✅ Score: {result.get('score', 'N/A')}")
