import streamlit as st
import os
import json
import pandas as pd
from datetime import datetime
from groq import Groq
from dotenv import load_dotenv
import base64

# RAG imports
try:
    import PyPDF2
    import docx
    from sentence_transformers import SentenceTransformer
    import pinecone
    from langchain.text_splitter import RecursiveCharacterTextSplitter
    import tempfile
    import numpy as np
    from typing import List, Dict, Any
    RAG_AVAILABLE = True
except ImportError:
    RAG_AVAILABLE = False
    st.warning("RAG dependencies not installed. Resume upload feature will be disabled.")

load_dotenv()

# Initialize the Groq client
client = Groq(api_key=os.environ.get("GROQ_API_KEY"))

# Predefined job roles and domains
JOB_ROLES = [
    "Software Engineer", "Product Manager", "Data Analyst", "Data Scientist", 
    "DevOps Engineer", "UI/UX Designer", "Marketing Manager", "Sales Representative"
]

DOMAINS = {
    "Software Engineer": ["Frontend", "Backend", "Full Stack", "Mobile", "System Design"],
    "Product Manager": ["Technical PM", "Growth PM", "Platform PM", "Consumer PM"],
    "Data Analyst": ["Business Analytics", "Marketing Analytics", "Financial Analytics"],
    "Data Scientist": ["Machine Learning", "Deep Learning", "NLP", "Computer Vision"],
    "DevOps Engineer": ["Cloud Infrastructure", "CI/CD", "Monitoring", "Security"],
    "UI/UX Designer": ["User Research", "Interface Design", "Prototyping", "Design Systems"],
    "Marketing Manager": ["Digital Marketing", "Content Marketing", "Brand Marketing"],
    "Sales Representative": ["B2B Sales", "Enterprise Sales", "Inside Sales", "Account Management"]
}

INTERVIEW_MODES = ["Technical Interview", "Behavioral Interview", "Mixed Interview"]

# RAG Configuration and Functions
if RAG_AVAILABLE:
    # Initialize sentence transformer for embeddings
    @st.cache_resource
    def get_embedding_model():
        """Initialize and cache the embedding model"""
        return SentenceTransformer('all-MiniLM-L6-v2')

    def extract_text_from_pdf(pdf_file):
        """Extract text from PDF file"""
        text = ""
        pdf_reader = PyPDF2.PdfReader(pdf_file)
        for page in pdf_reader.pages:
            text += page.extract_text() + "\n"
        return text

    def extract_text_from_docx(docx_file):
        """Extract text from DOCX file"""
        doc = docx.Document(docx_file)
        text = ""
        for paragraph in doc.paragraphs:
            text += paragraph.text + "\n"
        return text

    def process_resume(uploaded_file):
        """Process uploaded resume and extract text"""
        try:
            if uploaded_file.name.endswith('.pdf'):
                text = extract_text_from_pdf(uploaded_file)
            elif uploaded_file.name.endswith('.docx'):
                text = extract_text_from_docx(uploaded_file)
            else:
                return None, "Unsupported file format. Please upload PDF or DOCX files only."
            
            if not text.strip():
                return None, "Could not extract text from the file. Please check the file format."
            
            return text, None
        except Exception as e:
            return None, f"Error processing file: {str(e)}"

    def chunk_text(text, chunk_size=500, chunk_overlap=50):
        """Split text into chunks for vector storage"""
        text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            length_function=len,
        )
        chunks = text_splitter.split_text(text)
        return chunks

    def create_embeddings(texts):
        """Create embeddings for text chunks"""
        model = get_embedding_model()
        embeddings = model.encode(texts)
        return embeddings

    def semantic_search(query, resume_chunks, resume_embeddings, top_k=3):
        """Perform semantic search on resume content"""
        model = get_embedding_model()
        query_embedding = model.encode([query])
        
        # Calculate cosine similarity
        similarities = np.dot(query_embedding, resume_embeddings.T).flatten()
        
        # Get top-k most relevant chunks
        top_indices = np.argsort(similarities)[-top_k:][::-1]
        relevant_chunks = [resume_chunks[i] for i in top_indices]
        relevance_scores = [similarities[i] for i in top_indices]
        
        return relevant_chunks, relevance_scores

    def generate_contextual_questions(role, domain, interview_mode, resume_context, num_questions=5):
        """Generate interview questions based on resume context using provided prompts"""
        
        # Contextual question generation prompt
        system_prompt = f"""You are an expert interviewer conducting a {interview_mode.lower()} for a {role} position specializing in {domain}. 
        
        Based on the candidate's resume context provided below, generate {num_questions} highly relevant and personalized interview questions that:
        
        1. Connect directly to the candidate's experience, projects, and skills mentioned in their resume
        2. Are appropriate for the {role} role and {domain} specialization
        3. Match the {interview_mode.lower()} format
        4. Progressively increase in complexity
        5. Allow the candidate to showcase their specific experience
        
        Resume Context:
        {resume_context}
        
        Format your response as a JSON object with this structure:
        {{
            "questions": [
                {{
                    "question": "Question text here",
                    "category": "technical/behavioral/mixed",
                    "difficulty": "beginner/intermediate/advanced",
                    "focus_area": "specific skill or experience area from resume"
                }}
            ]
        }}
        
        Make each question specific to the candidate's background rather than generic role-based questions."""

        try:
            response = client.chat.completions.create(
                model="openai/gpt-oss-120b", 
                messages=[{"role": "system", "content": system_prompt}],
                max_tokens=2000,
                temperature=0.7
            )
            
            result = response.choices[0].message.content
            parsed_result = json.loads(result)
            return parsed_result.get("questions", [])
        except json.JSONDecodeError:
            st.error("Failed to parse LLM response. Falling back to standard questions.")
            return generate_questions(role, domain, interview_mode, num_questions)
        except Exception as e:
            st.error(f"Error generating contextual questions: {e}")
            return generate_questions(role, domain, interview_mode, num_questions)

    def evaluate_answer_with_context(question, answer, role, domain, resume_context):
        """Evaluate answer with resume context using provided prompt"""
        
        evaluation_prompt = f"""You are an expert interviewer evaluating a candidate's response for a {role} position.
        
        **Question Asked:** {question}
        **Candidate's Answer:** {answer}
        **Role:** {role} - {domain}
        **Candidate's Background:** {resume_context}
        
        Evaluate this answer considering the candidate's background and provide:
        
        1. **Score** (1-10): Overall quality of the response
        2. **Strengths**: What the candidate did well, specifically relating to their background
        3. **Areas for Improvement**: Specific suggestions for enhancement
        4. **Contextual Relevance**: How well they connected their experience to the question
        5. **Follow-up Suggestion**: A relevant follow-up question based on their response and background
        
        Provide your evaluation in JSON format:
        {{
            "score": 8,
            "strengths": ["strength 1", "strength 2"],
            "improvements": ["improvement 1", "improvement 2"],
            "contextual_relevance": "assessment of how well they used their background",
            "follow_up": "suggested follow-up question"
        }}
        
        Be specific and constructive, referencing their actual experience where relevant."""

        try:
            response = client.chat.completions.create(
                model="openai/gpt-oss-120b",
                messages=[{"role": "system", "content": evaluation_prompt}],
                max_tokens=1500,
                temperature=0.3
            )
            
            result = response.choices[0].message.content
            return json.loads(result)
        except json.JSONDecodeError:
            return {
                "score": 7,
                "strengths": ["Provided a response"],
                "improvements": ["Could be more detailed"],
                "contextual_relevance": "Answer provided but could better connect to background",
                "follow_up": "Can you elaborate on your experience with this?"
            }
        except Exception as e:
            st.error(f"Error in evaluation: {e}")
            return {
                "score": 6,
                "strengths": ["Attempted to answer"],
                "improvements": ["Technical error in evaluation"],
                "contextual_relevance": "Unable to assess due to technical error",
                "follow_up": "Please try again"
            }

    def generate_final_summary_with_context(session_data, resume_context):
        """Generate final interview summary with resume context"""
        
        if not session_data.get("answers"):
            return "No interview data available for summary."
        
        # Prepare interview data
        qa_pairs = []
        questions = session_data.get("questions", [])
        answers = session_data.get("answers", [])
        
        for i, (question, answer) in enumerate(zip(questions, answers)):
            question_text = question.get('question', f'Question {i+1}') if isinstance(question, dict) else str(question)
            qa_pairs.append(f"Q{i+1}: {question_text}\nA{i+1}: {answer}\n")
        
        interview_content = "\n".join(qa_pairs)
        
        summary_prompt = f"""As an expert interviewer, provide a comprehensive final summary for this {session_data.get('role', 'N/A')} candidate.
        
        **Candidate's Background:** {resume_context}
        
        **Interview Content:**
        {interview_content}
        
        **Interview Details:**
        - Role: {session_data.get('role', 'N/A')}
        - Domain: {session_data.get('domain', 'N/A')}
        - Mode: {session_data.get('interview_mode', 'N/A')}
        
        Provide a structured summary including:
        
        1. **Overall Assessment** (1-10 with reasoning)
        2. **Key Strengths** (how they leveraged their background)
        3. **Areas for Development** (specific to their career growth)
        4. **Cultural Fit** (based on their responses and background)
        5. **Technical Competency** (relevant to their experience level)
        6. **Recommendation** (Hire/No Hire/Additional Rounds with reasoning)
        7. **Next Steps** (personalized development suggestions)
        
        Make this summary specific to the candidate's background and demonstrated competencies."""

        try:
            response = client.chat.completions.create(
                model="openai/gpt-oss-120b",
                messages=[{"role": "system", "content": summary_prompt}],
                max_tokens=2500,
                temperature=0.3
            )
            
            return response.choices[0].message.content
        except Exception as e:
            return f"Error generating summary: {str(e)}"

def generate_questions(role, domain, interview_mode, num_questions=5):
    """Generates interview questions using the LLM."""
    
    # Role-specific technical focus areas
    role_specific_focus = {
        "Software Engineer": {
            "Frontend": "HTML/CSS, JavaScript/TypeScript, React/Vue/Angular, responsive design, browser APIs, performance optimization, accessibility, state management",
            "Backend": "Server-side programming, databases, APIs/REST, authentication, caching, microservices, scalability, security",
            "Full Stack": "Frontend and backend technologies, system integration, deployment, DevOps basics, database design",
            "Mobile": "Mobile app development, platform-specific APIs, performance optimization, mobile UI/UX, app store deployment",
            "System Design": "Scalable architecture, distributed systems, load balancing, caching strategies, database design, microservices"
        },
        "Product Manager": {
            "Technical PM": "API design, technical feasibility, engineering collaboration, technical debt, system architecture understanding",
            "Growth PM": "A/B testing, analytics, user acquisition, conversion optimization, growth metrics, experimentation",
            "Platform PM": "Platform strategy, developer experience, API design, infrastructure, scalability",
            "Consumer PM": "User research, product discovery, user experience, market research, feature prioritization"
        },
        "Data Analyst": {
            "Business Analytics": "SQL, Excel, business metrics, KPI analysis, reporting, dashboard creation, business intelligence",
            "Marketing Analytics": "Campaign analysis, customer segmentation, attribution modeling, marketing metrics, A/B testing",
            "Financial Analytics": "Financial modeling, forecasting, risk analysis, revenue analysis, cost optimization"
        },
        "Data Scientist": {
            "Machine Learning": "ML algorithms, model training, feature engineering, model evaluation, Python/R, scikit-learn, TensorFlow",
            "Deep Learning": "Neural networks, CNN, RNN, transformers, PyTorch, TensorFlow, computer vision, NLP",
            "NLP": "Text processing, sentiment analysis, language models, tokenization, named entity recognition",
            "Computer Vision": "Image processing, object detection, CNN, image classification, OpenCV, deep learning for vision"
        },
        "DevOps Engineer": {
            "Cloud Infrastructure": "AWS/Azure/GCP, infrastructure as code, containerization, orchestration, monitoring",
            "CI/CD": "Build pipelines, deployment automation, version control, testing automation, release management",
            "Monitoring": "System monitoring, logging, alerting, performance metrics, observability, troubleshooting",
            "Security": "Security best practices, vulnerability management, compliance, identity management, network security"
        },
        "UI/UX Designer": {
            "User Research": "User interviews, usability testing, personas, user journey mapping, research methodologies",
            "Interface Design": "Visual design, typography, color theory, layout principles, design systems, prototyping",
            "Prototyping": "Wireframing, mockups, interactive prototypes, design tools, user testing",
            "Design Systems": "Component libraries, design tokens, style guides, consistency, scalability"
        },
        "Marketing Manager": {
            "Digital Marketing": "SEO, SEM, social media marketing, email marketing, content marketing, analytics",
            "Content Marketing": "Content strategy, storytelling, content creation, editorial calendars, content performance",
            "Brand Marketing": "Brand positioning, brand identity, messaging, brand campaigns, brand metrics"
        },
        "Sales Representative": {
            "B2B Sales": "Lead qualification, sales process, CRM, prospecting, negotiation, account management",
            "Enterprise Sales": "Complex sales cycles, stakeholder management, proposal writing, enterprise solutions",
            "Inside Sales": "Phone sales, lead nurturing, sales automation, pipeline management, closing techniques",
            "Account Management": "Client retention, upselling, relationship building, account growth, customer success"
        }
    }
    
    # Get specific focus areas for the role and domain
    focus_areas = role_specific_focus.get(role, {}).get(domain, f"{domain} related topics")
    
    if interview_mode == "Technical Interview":
        if role == "Software Engineer" and domain == "Frontend":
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
        elif role == "Software Engineer" and domain == "Backend":
            prompt = f"""
            You are an expert Backend Software Engineer interviewer. Generate {num_questions} backend-specific technical questions.
            
            Focus EXCLUSIVELY on Backend Development topics:
            - Server-side programming languages (Python, Java, Node.js, Go)
            - Database design and optimization (SQL, NoSQL)
            - API design and REST principles
            - Authentication and authorization
            - Caching strategies (Redis, Memcached)
            - Message queues and event-driven architecture
            - Backend testing and TDD
            - Security best practices
            - Performance optimization and scalability
            - Microservices architecture
            
            DO NOT include:
            - Frontend-specific questions
            - UI/UX related topics
            - Client-side JavaScript frameworks
            
            Format as JSON: [{{"question": "question text", "type": "technical", "difficulty": "easy/medium/hard", "topic": "specific backend topic"}}]
            """
        else:
            prompt = f"""
            You are an expert {role} interviewer specializing in {domain}. Generate {num_questions} highly specific technical questions.
            
            Role: {role}
            Domain: {domain}
            Focus Areas: {focus_areas}
            
            Create questions that are DIRECTLY relevant to a {domain} specialist in {role} role.
            Avoid generic questions that could apply to any software role.
            
            Include questions about:
            - Core technologies and tools used in {domain}
            - Best practices specific to {domain}
            - Common challenges in {domain}
            - Performance and optimization in {domain}
            - Industry standards for {domain}
            
            Format as JSON: [{{"question": "question text", "type": "technical", "difficulty": "easy/medium/hard", "topic": "specific domain topic"}}]
            """
            
    elif interview_mode == "Behavioral Interview":
        prompt = f"""
        You are an expert behavioral interviewer for {role} positions specializing in {domain}.
        Generate {num_questions} role-specific behavioral questions using STAR format.
        
        Role: {role}
        Domain: {domain}
        
        Create behavioral questions specifically relevant to {role} working in {domain}:
        - Situations commonly faced by {role} professionals
        - Challenges specific to {domain} work
        - Leadership scenarios relevant to this role
        - Team collaboration in {domain} contexts
        - Problem-solving situations unique to {role}
        - Career development questions for {role} path
        
        Each question should be clearly relevant to someone working as a {role} in {domain}.
        
        Format as JSON: [{{"question": "question text", "type": "behavioral", "star_format": true, "focus_area": "specific behavioral area"}}]
        """
        
    else:  # Mixed Interview
        prompt = f"""
        You are an expert interviewer for {role} positions specializing in {domain}.
        Generate {num_questions} mixed questions (60% technical, 40% behavioral).
        
        Role: {role}
        Domain: {domain}
        Technical Focus: {focus_areas}
        
        Technical questions should focus on:
        {focus_areas}
        
        Behavioral questions should cover {role}-specific scenarios in {domain} context.
        
        Ensure ALL questions are directly relevant to a {role} working in {domain}.
        Avoid generic software development questions unless specifically relevant to {domain}.
        
        Format as JSON: [{{"question": "question text", "type": "technical/behavioral/situational", "difficulty": "easy/medium/hard", "relevance": "why this is relevant to {role} in {domain}"}}]
        """
    
    try:
        # Check if API key is available
        if not client.api_key:
            raise ValueError("Groq API key is not configured")
            
        chat_completion = client.chat.completions.create(
            messages=[{"role": "system", "content": prompt}],
            model="openai/gpt-oss-120b",
            temperature=0.7,
            max_tokens=1024,
            top_p=1,
            stop=None,
        )
        response = chat_completion.choices[0].message.content.strip()
        
        # Try to parse JSON response
        try:
            questions = json.loads(response)
        except json.JSONDecodeError:
            # If JSON parsing fails, try to extract content between JSON markers
            import re
            json_match = re.search(r'\[.*\]', response, re.DOTALL)
            if json_match:
                questions = json.loads(json_match.group())
            else:
                raise json.JSONDecodeError("Could not parse JSON from response", response, 0)
        
        # Validate questions format
        if not isinstance(questions, list):
            questions = [questions] if isinstance(questions, dict) else []
        
        # Ensure each question has required fields
        for i, q in enumerate(questions):
            if not isinstance(q, dict):
                questions[i] = {"question": str(q), "type": "general", "difficulty": "medium"}
            else:
                questions[i].setdefault("question", f"Question {i+1}")
                questions[i].setdefault("type", "general")
                questions[i].setdefault("difficulty", "medium")
        
        return questions
        
    except json.JSONDecodeError as e:
        st.error(f"Error parsing AI-generated questions: {str(e)}")
        st.info("Using fallback questions due to parsing error.")
    except Exception as e:
        error_msg = str(e)
        if "api_key" in error_msg.lower():
            st.error("❌ Groq API key error. Please check your .env file.")
        elif "rate limit" in error_msg.lower():
            st.error("❌ API rate limit exceeded. Please wait a moment and try again.")
        elif "connection" in error_msg.lower():
            st.error("❌ Connection error. Please check your internet connection.")
        else:
            st.error(f"❌ Error generating questions: {error_msg}")
        
        # Fallback questions
        st.error(f"Error generating questions: {e}")
        # Fallback questions
        return [
            {"question": f"Tell me about your experience with {domain}.", "type": "general", "difficulty": "medium"},
            {"question": f"How would you approach a challenging project in {role}?", "type": "behavioral", "difficulty": "medium"},
            {"question": f"What interests you most about working as a {role}?", "type": "general", "difficulty": "easy"}
        ]

def evaluate_answer(question, answer, question_type, role, domain=None):
    """Evaluates the user's answer using the LLM and provides a score."""
    
    # Ultra-simple prompt to ensure completion within token limits
    prompt = f"""Score this answer (1-10) and give brief feedback:

Question: {question}
Answer: {answer}
Role: {role}
Domain: {domain if domain else 'General'}

Return only valid JSON:
{{"score": 7, "strengths": ["good point 1", "good point 2"], "weaknesses": ["needs work 1", "needs work 2"], "feedback": "One sentence feedback.", "suggestions": ["tip 1", "tip 2"]}}"""
    
    try:
        # Check if API key is available
        if not client.api_key:
            raise ValueError("Groq API key is not configured")
            
        chat_completion = client.chat.completions.create(
            messages=[{"role": "system", "content": prompt}],
            model="openai/gpt-oss-120b",
            temperature=0.3,  # Lower temperature for more focused responses
            max_tokens=512,   # Reduced back to ensure completion
        )
        response = chat_completion.choices[0].message.content.strip()
        
        # Try to parse JSON response
        try:
            evaluation = json.loads(response)
        except json.JSONDecodeError:
            # If JSON parsing fails, try to extract and fix incomplete JSON
            import re
            
            # Try to find JSON structure
            json_match = re.search(r'\{.*\}', response, re.DOTALL)
            if json_match:
                json_str = json_match.group()
                try:
                    evaluation = json.loads(json_str)
                except json.JSONDecodeError:
                    # Try to fix incomplete JSON by closing unclosed strings and brackets
                    try:
                        # Count open and close braces
                        open_braces = json_str.count('{')
                        close_braces = json_str.count('}')
                        
                        # Add missing closing braces
                        if open_braces > close_braces:
                            json_str += '"' * (json_str.count('"') % 2)  # Close unclosed strings
                            json_str += '}' * (open_braces - close_braces)  # Close unclosed braces
                        
                        evaluation = json.loads(json_str)
                    except:
                        raise json.JSONDecodeError("Could not parse or fix JSON", response, 0)
            else:
                raise json.JSONDecodeError("No JSON structure found", response, 0)
                
        # Validate the evaluation structure
        required_keys = ["score", "feedback"]
        for key in required_keys:
            if key not in evaluation:
                evaluation[key] = "Not provided" if key != "score" else 7
        
        # Ensure lists exist
        evaluation.setdefault("strengths", ["Response provided"])
        evaluation.setdefault("weaknesses", ["Could be more detailed"])
        evaluation.setdefault("suggestions", ["Practice more examples"])
        
        return evaluation
        
    except json.JSONDecodeError as e:
        st.error(f"Error parsing AI response: {str(e)}")
        st.info("The AI response was not in the expected format. Using fallback evaluation.")
        # Return fallback evaluation immediately
        return {
            "score": 7,
            "strengths": ["Good effort"],
            "weaknesses": ["Could be more detailed"],  
            "feedback": "Your answer shows understanding but could benefit from more specific examples.",
            "suggestions": ["Provide more concrete examples", "Elaborate on your thought process"]
        }
    except Exception as e:
        error_msg = str(e)
        if "api_key" in error_msg.lower():
            st.error("❌ Groq API key error. Please check your .env file.")
        elif "rate limit" in error_msg.lower():
            st.error("❌ API rate limit exceeded. Please wait a moment and try again.")
        elif "connection" in error_msg.lower():
            st.error("❌ Connection error. Please check your internet connection.")
        else:
            st.error(f"❌ Error evaluating answer: {error_msg}")
        
        # Return fallback evaluation immediately
        return {
            "score": 7,
            "strengths": ["Good effort"],
            "weaknesses": ["Could be more detailed"],
            "feedback": "Your answer shows understanding but could benefit from more specific examples.",
            "suggestions": ["Provide more concrete examples", "Elaborate on your thought process"]
        }

def generate_final_report(interview_data):
    """Generates a comprehensive final report."""
    prompt = f"""
    Based on the following interview data, generate a comprehensive interview summary report.
    
    Interview Data: {json.dumps(interview_data, indent=2)}
    
    Provide a detailed analysis in the following JSON format:
    {{
        "overall_score": <average score out of 10>,
        "performance_summary": "overall performance paragraph",
        "key_strengths": ["strength1", "strength2", "strength3"],
        "areas_for_improvement": ["area1", "area2", "area3"],
        "recommended_resources": ["resource1", "resource2", "resource3"],
        "interview_readiness": "assessment of readiness level",
        "next_steps": ["action1", "action2", "action3"]
    }}
    """
    
    try:
        chat_completion = client.chat.completions.create(
            messages=[{"role": "system", "content": prompt}],
            model="openai/gpt-oss-120b",
            temperature=0.3,
            max_tokens=800,
        )
        response = chat_completion.choices[0].message.content
        report = json.loads(response)
        return report
    except (json.JSONDecodeError, Exception) as e:
        st.error(f"Error generating final report: {e}")
        # Fallback report
        scores = [item.get('score', 7) for item in interview_data.get('evaluations', [])]
        avg_score = sum(scores) / len(scores) if scores else 7
        return {
            "overall_score": round(avg_score, 1),
            "performance_summary": "You demonstrated good understanding across various topics.",
            "key_strengths": ["Clear communication", "Good technical knowledge"],
            "areas_for_improvement": ["Provide more specific examples", "Practice system design"],
            "recommended_resources": ["LeetCode", "System Design Primer", "Behavioral Interview Guide"],
            "interview_readiness": "Moderately prepared - continue practicing",
            "next_steps": ["Practice more coding problems", "Prepare STAR format examples"]
        }

def save_session_data(session_data):
    """Save session data to a JSON file."""
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    filename = f"interview_session_{timestamp}.json"
    
    try:
        with open(filename, 'w') as f:
            json.dump(session_data, f, indent=2)
        return filename
    except Exception as e:
        st.error(f"Error saving session: {e}")
        return None

def create_download_link(data, filename, link_text):
    """Creates a download link for data."""
    json_str = json.dumps(data, indent=2)
    b64 = base64.b64encode(json_str.encode()).decode()
    href = f'<a href="data:application/json;base64,{b64}" download="{filename}">{link_text}</a>'
    return href

def main():
    """Main function to run the Streamlit app."""
    st.set_page_config(
        page_title="AI Interview Coach", 
        layout="wide",
        page_icon="🤖"
    )
    
    st.title("🤖 AI Interview Coach")
    st.markdown("*Perfect your interview skills with AI-powered mock interviews*")
    
    # Initialize session state
    if "questions" not in st.session_state:
        st.session_state.questions = []
    if "current_question_index" not in st.session_state:
        st.session_state.current_question_index = 0
    if "answers" not in st.session_state:
        st.session_state.answers = []
    if "evaluations" not in st.session_state:
        st.session_state.evaluations = []
    if "interview_config" not in st.session_state:
        st.session_state.interview_config = {}

    # Sidebar for configuration
    with st.sidebar:
        st.header("🎯 Interview Configuration")
        
        # Job role selection
        role = st.selectbox("Select Job Role", JOB_ROLES)
        
        # Domain selection based on role
        available_domains = DOMAINS.get(role, ["General"])
        domain = st.selectbox("Select Domain/Specialization", available_domains)
        
        # Interview mode
        interview_mode = st.selectbox("Interview Mode", INTERVIEW_MODES)
        
        # Number of questions
        num_questions = st.slider("Number of Questions", min_value=3, max_value=8, value=5)
        
        st.markdown("---")
        
        # Resume Upload Section (RAG Feature)
        if RAG_AVAILABLE:
            st.header("📄 Resume Upload (Optional)")
            st.markdown("*Upload your resume for personalized questions based on your background*")
            
            uploaded_file = st.file_uploader(
                "Choose your resume file",
                type=['pdf', 'docx'],
                help="Upload your resume in PDF or DOCX format for contextual interview questions"
            )
            
            resume_processed = False
            resume_context = ""
            
            if uploaded_file is not None:
                with st.spinner("🔍 Processing resume..."):
                    resume_text, error = process_resume(uploaded_file)
                    
                    if error:
                        st.error(f"❌ {error}")
                    else:
                        st.success("✅ Resume processed successfully!")
                        st.session_state.resume_text = resume_text
                        st.session_state.resume_chunks = chunk_text(resume_text)
                        st.session_state.resume_embeddings = create_embeddings(st.session_state.resume_chunks)
                        
                        # Show resume summary
                        with st.expander("📋 Resume Summary"):
                            st.text_area("Extracted Content Preview:", resume_text[:500] + "..." if len(resume_text) > 500 else resume_text, height=150, disabled=True)
                        
                        resume_processed = True
                        
                        # Get relevant context for the role
                        role_query = f"{role} {domain} experience skills projects"
                        relevant_chunks, _ = semantic_search(role_query, st.session_state.resume_chunks, st.session_state.resume_embeddings)
                        resume_context = " ".join(relevant_chunks[:2])  # Use top 2 relevant chunks
            
            st.markdown("---")
        
        # Start interview button
        if st.button("🚀 Start Interview", type="primary"):
            if role and domain:
                with st.spinner("🎯 Generating personalized questions..."):
                    # Check if resume context is available for contextual questions
                    if RAG_AVAILABLE and 'resume_text' in st.session_state:
                        role_query = f"{role} {domain} experience skills projects"
                        relevant_chunks, _ = semantic_search(role_query, st.session_state.resume_chunks, st.session_state.resume_embeddings)
                        resume_context = " ".join(relevant_chunks[:3])  # Use top 3 relevant chunks
                        st.session_state.questions = generate_contextual_questions(role, domain, interview_mode, resume_context, num_questions)
                        st.session_state.using_rag = True
                        st.session_state.resume_context = resume_context
                    else:
                        st.session_state.questions = generate_questions(role, domain, interview_mode, num_questions)
                        st.session_state.using_rag = False
                    st.session_state.current_question_index = 0
                    st.session_state.answers = []
                    st.session_state.evaluations = []
                    st.session_state.interview_config = {
                        "role": role,
                        "domain": domain,
                        "interview_mode": interview_mode,
                        "num_questions": num_questions,
                        "timestamp": datetime.now().isoformat()
                    }
                    st.rerun()
            else:
                st.warning("Please select both role and domain.")
        
        # Session history
        if st.session_state.evaluations:
            st.markdown("---")
            st.subheader("📊 Current Session")
            avg_score = sum(eval.get('score', 0) for eval in st.session_state.evaluations) / len(st.session_state.evaluations)
            st.metric("Average Score", f"{avg_score:.1f}/10")
            st.progress(avg_score / 10)

    # Main interview interface
    if st.session_state.questions:
        idx = st.session_state.current_question_index
        
        if idx < len(st.session_state.questions):
            # Current question display
            question_data = st.session_state.questions[idx]
            question = question_data.get('question', 'Question not available')
            question_type = question_data.get('type', 'general')
            difficulty = question_data.get('difficulty', 'medium')
            
            # Progress indicator
            progress = (idx + 1) / len(st.session_state.questions)
            st.progress(progress)
            
            col1, col2, col3 = st.columns([2, 1, 1])
            with col1:
                st.subheader(f"Question {idx + 1} of {len(st.session_state.questions)}")
            with col2:
                st.markdown(f"**`{question_type.title()}`**")
            with col3:
                difficulty_colors = {"easy": "🟢", "medium": "🟡", "hard": "🔴"}
                st.write(f"{difficulty_colors.get(difficulty, '🟡')} {difficulty.title()}")
            
            # Question display
            st.markdown(f"### {question}")
            
            # Answer input
            answer = st.text_area(
                "Your Answer",
                height=150,
                placeholder="Provide a detailed answer. For behavioral questions, consider using the STAR method (Situation, Task, Action, Result).",
                key=f"answer_{idx}"
            )
            
            # Action buttons
            col1, col2, col3, col4 = st.columns([2, 1, 1, 1])
            
            with col1:
                if st.button("✅ Submit Answer", type="primary", key=f"submit_{idx}"):
                    if answer.strip():
                        with st.spinner("🤖 Evaluating your answer..."):
                            # Use contextual evaluation if RAG is available and being used
                            if (RAG_AVAILABLE and 
                                st.session_state.get('using_rag', False) and 
                                'resume_context' in st.session_state):
                                evaluation = evaluate_answer_with_context(
                                    question, answer, 
                                    st.session_state.interview_config.get('role', 'Professional'),
                                    st.session_state.interview_config.get('domain', 'General'),
                                    st.session_state.resume_context
                                )
                            else:
                                evaluation = evaluate_answer(
                                    question, answer, question_type, 
                                    st.session_state.interview_config.get('role', 'Professional'),
                                    st.session_state.interview_config.get('domain', None)
                                )
                            
                            # Safety check to ensure evaluation is not None
                            if evaluation is None:
                                evaluation = {
                                    "score": 5,
                                    "strengths": ["Answer provided"],
                                    "weaknesses": ["Evaluation failed"],
                                    "feedback": "Unable to evaluate answer due to technical issues.",
                                    "suggestions": ["Please try again"]
                                }
                            
                            st.session_state.answers.append(answer)
                            st.session_state.evaluations.append(evaluation)
                            st.session_state.current_question_index += 1
                            
                            # Show immediate feedback
                            with st.expander("📝 Immediate Feedback", expanded=True):
                                score = evaluation.get('score', 0)
                                st.metric("Score", f"{score}/10")
                                st.write("**Feedback:**", evaluation.get('feedback', 'No feedback available'))
                                
                                if evaluation.get('strengths'):
                                    st.write("**Strengths:**")
                                    for strength in evaluation['strengths']:
                                        st.write(f"✅ {strength}")
                                
                                if evaluation.get('suggestions'):
                                    st.write("**Suggestions for improvement:**")
                                    for suggestion in evaluation['suggestions']:
                                        st.write(f"💡 {suggestion}")
                            
                            st.success("Answer submitted! Moving to next question...")
                            st.rerun()
                    else:
                        st.warning("Please provide an answer before submitting.")
            
            with col2:
                if st.button("⏭️ Skip", key=f"skip_{idx}"):
                    st.session_state.answers.append("Skipped")
                    st.session_state.evaluations.append({
                        "score": 0,
                        "feedback": "Question was skipped.",
                        "strengths": [],
                        "weaknesses": ["Question not attempted"],
                        "suggestions": ["Attempt all questions for better assessment"]
                    })
                    st.session_state.current_question_index += 1
                    st.rerun()
            
            with col3:
                if idx > 0 and st.button("⬅️ Previous", key=f"prev_{idx}"):
                    st.session_state.current_question_index -= 1
                    st.rerun()
            
            with col4:
                if st.button("🔄 Retry Question", key=f"retry_{idx}"):
                    # Allow user to retry current question
                    if st.session_state.answers and len(st.session_state.answers) > idx:
                        st.session_state.answers.pop()
                        st.session_state.evaluations.pop()
                    st.rerun()
        
        else:
            # Interview completed - Final Report
            st.success("🎉 Interview Completed!")
            st.balloons()
            
            # Generate comprehensive report
            interview_data = {
                "config": st.session_state.interview_config,
                "questions": st.session_state.questions,
                "answers": st.session_state.answers,
                "evaluations": st.session_state.evaluations
            }
            
            with st.spinner("📊 Generating comprehensive report..."):
                # Use contextual summary if RAG is available and being used
                if (RAG_AVAILABLE and 
                    st.session_state.get('using_rag', False) and 
                    'resume_context' in st.session_state):
                    # Generate contextual summary using RAG
                    contextual_summary = generate_final_summary_with_context(interview_data, st.session_state.resume_context)
                    
                    # Still generate the structured final report for metrics
                    final_report = generate_final_report(interview_data)
                    final_report['contextual_summary'] = contextual_summary
                    st.session_state.has_contextual_summary = True
                else:
                    final_report = generate_final_report(interview_data)
                    st.session_state.has_contextual_summary = False
            
            # Display final report
            st.header("📈 Final Interview Report")
            
            col1, col2, col3 = st.columns(3)
            with col1:
                st.metric("Overall Score", f"{final_report.get('overall_score', 0)}/10")
            with col2:
                readiness_level = final_report.get('interview_readiness', 'Needs Practice')
                st.metric("Interview Readiness", readiness_level)
            with col3:
                questions_answered = len([a for a in st.session_state.answers if a != "Skipped"])
                st.metric("Questions Answered", f"{questions_answered}/{len(st.session_state.questions)}")
            
            # Performance summary
            st.subheader("📝 Performance Summary")
            st.write(final_report.get('performance_summary', ''))
            
            # Show contextual summary if available
            if st.session_state.get('has_contextual_summary', False) and 'contextual_summary' in final_report:
                st.subheader("🎯 Personalized Interview Assessment")
                st.info("*This assessment is tailored to your resume and background*")
                st.markdown(final_report['contextual_summary'])
            
            col1, col2 = st.columns(2)
            
            with col1:
                st.subheader("💪 Key Strengths")
                for strength in final_report.get('key_strengths', []):
                    st.write(f"✅ {strength}")
            
            with col2:
                st.subheader("🎯 Areas for Improvement")
                for area in final_report.get('areas_for_improvement', []):
                    st.write(f"📈 {area}")
            
            st.subheader("📚 Recommended Resources")
            for resource in final_report.get('recommended_resources', []):
                st.write(f"📖 {resource}")
            
            st.subheader("🚀 Next Steps")
            for step in final_report.get('next_steps', []):
                st.write(f"👉 {step}")
            
            # Detailed question analysis
            with st.expander("📊 Detailed Question Analysis", expanded=False):
                for i, (q, a, e) in enumerate(zip(st.session_state.questions, st.session_state.answers, st.session_state.evaluations)):
                    st.markdown(f"**Question {i+1}:** {q.get('question', 'N/A')}")
                    st.write(f"**Your Answer:** {a}")
                    st.write(f"**Score:** {e.get('score', 0)}/10")
                    st.write(f"**Feedback:** {e.get('feedback', '')}")
                    if i < len(st.session_state.questions) - 1:
                        st.divider()
            
            # Export options
            st.subheader("💾 Export Options")
            col1, col2, col3 = st.columns(3)
            
            with col1:
                # Save session data
                session_data = {
                    **interview_data,
                    "final_report": final_report
                }
                
                filename = f"interview_report_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json"
                download_link = create_download_link(session_data, filename, "📄 Download Full Report (JSON)")
                st.markdown(download_link, unsafe_allow_html=True)
            
            with col2:
                # Create a summary for quick review
                summary_data = {
                    "role": st.session_state.interview_config.get('role'),
                    "domain": st.session_state.interview_config.get('domain'),
                    "overall_score": final_report.get('overall_score'),
                    "key_strengths": final_report.get('key_strengths'),
                    "areas_for_improvement": final_report.get('areas_for_improvement'),
                    "next_steps": final_report.get('next_steps')
                }
                summary_filename = f"interview_summary_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json"
                summary_link = create_download_link(summary_data, summary_filename, "📋 Download Summary")
                st.markdown(summary_link, unsafe_allow_html=True)
            
            with col3:
                if st.button("🔄 Start New Interview"):
                    # Reset all session state
                    for key in list(st.session_state.keys()):
                        del st.session_state[key]
                    st.rerun()
    
    else:
        # Welcome screen
        st.markdown("""
        ## 👋 Welcome to AI Interview Coach!
        
        This tool helps you practice and improve your interview skills with AI-powered feedback.
        
        ### 🎯 Features:
        - **Technical Interviews**: Algorithm questions, system design, domain-specific problems
        - **Behavioral Interviews**: STAR-format questions, leadership scenarios, soft skills
        - **Mixed Interviews**: Combination of technical and behavioral questions
        - **Real-time Feedback**: Instant evaluation and suggestions after each answer
        - **Comprehensive Reports**: Detailed analysis with improvement recommendations
        - **Export Options**: Save your progress and reports for future reference
        
        ### 🚀 Getting Started:
        1. Select your target job role and domain from the sidebar
        2. Choose your preferred interview mode
        3. Set the number of questions (3-8)
        4. Click "Start Interview" to begin
        
        ### 💡 Tips for Success:
        - **For Technical Questions**: Think out loud, explain your approach, consider edge cases
        - **For Behavioral Questions**: Use the STAR method (Situation, Task, Action, Result)
        - **Take Your Time**: There's no time limit, focus on quality over speed
        - **Be Specific**: Provide concrete examples and detailed explanations
        """)
        
        # Quick stats or motivational content
        col1, col2, col3 = st.columns(3)
        with col1:
            st.info("🎯 **Practice Makes Perfect**\nRegular mock interviews improve performance by 40%")
        with col2:
            st.info("🤖 **AI-Powered Feedback**\nGet instant, personalized feedback on every response")
        with col3:
            st.info("📈 **Track Progress**\nExport reports to monitor your improvement over time")

if __name__ == "__main__":
    main()
