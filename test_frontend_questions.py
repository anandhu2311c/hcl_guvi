#!/usr/bin/env python3
"""
Test the improved question generation for specific roles and domains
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

def test_frontend_questions():
    """Test frontend-specific question generation"""
    
    role = "Software Engineer"
    domain = "Frontend" 
    interview_mode = "Technical Interview"
    num_questions = 3
    
    # Role-specific technical focus areas
    role_specific_focus = {
        "Software Engineer": {
            "Frontend": "HTML/CSS, JavaScript/TypeScript, React/Vue/Angular, responsive design, browser APIs, performance optimization, accessibility, state management",
        }
    }
    
    focus_areas = role_specific_focus.get(role, {}).get(domain, f"{domain} related topics")
    
    prompt = f"""
    You are an expert Frontend Software Engineer interviewer. Generate {num_questions} frontend-specific technical questions.
    
    Focus EXCLUSIVELY on Frontend Development topics:
    - HTML5, CSS3, JavaScript/TypeScript fundamentals
    - React, Vue, or Angular frameworks
    - DOM manipulation and browser APIs
    - Responsive design and CSS frameworks
    - Frontend performance optimization
    - State management (Redux, Vuex, etc.)
    - Frontend testing (Jest, Cypress)
    - Build tools and bundlers (Webpack, Vite)
    - Web accessibility and SEO
    - CSS preprocessors and methodologies
    
    DO NOT include:
    - System design questions about backend architecture
    - Database design questions
    - Server-side programming
    - DevOps or infrastructure questions
    
    Format as JSON: [{{"question": "question text", "type": "technical", "difficulty": "easy/medium/hard", "topic": "specific frontend topic"}}]
    """
    
    print("🧪 Testing Frontend-Specific Question Generation...")
    print(f"Role: {role}")
    print(f"Domain: {domain}")
    print(f"Interview Mode: {interview_mode}")
    print()
    
    try:
        chat_completion = client.chat.completions.create(
            messages=[{"role": "system", "content": prompt}],
            model="openai/gpt-oss-120b",
            temperature=0.7,
            max_tokens=1024,
        )
        response = chat_completion.choices[0].message.content.strip()
        
        print("✅ Generated Questions:")
        print(response)
        print()
        
        # Try to parse JSON
        try:
            questions = json.loads(response)
            print("✅ Successfully parsed questions:")
            for i, q in enumerate(questions, 1):
                print(f"{i}. {q.get('question', 'N/A')}")
                print(f"   Topic: {q.get('topic', 'N/A')}")
                print(f"   Difficulty: {q.get('difficulty', 'N/A')}")
                print()
        except json.JSONDecodeError:
            print("❌ JSON parsing failed but response was generated")
            
    except Exception as e:
        print(f"❌ Error: {e}")

if __name__ == "__main__":
    test_frontend_questions()
