# 🤖 AI Interview Coach

An advanced LLM-based chatbot that simulates technical and behavioral interviews for job seekers, providing real-time feedback, scoring, and comprehensive improvement suggestions.

## 🎯 Features

### Core Functionality
- **Multiple Interview Modes**:
  - Technical Interview (algorithms, system design, domain-specific)
  - Behavioral Interview (STAR-format questions, leadership, teamwork)
  - Mixed Interview (balanced combination of both)

- **Comprehensive Job Role Support**:
  - Software Engineer (Frontend, Backend, Full Stack, Mobile, System Design)
  - Product Manager (Technical PM, Growth PM, Platform PM, Consumer PM)
  - Data Scientist (ML, Deep Learning, NLP, Computer Vision)
  - Data Analyst (Business, Marketing, Financial Analytics)
  - DevOps Engineer (Cloud, CI/CD, Monitoring, Security)
  - UI/UX Designer (User Research, Interface Design, Prototyping)
  - Marketing Manager (Digital, Content, Brand Marketing)
  - Sales Representative (B2B, Enterprise, Inside Sales)

### Advanced Features
- **Real-time AI Evaluation**: Instant feedback with scoring (1-10)
- **Detailed Analysis**: Strengths, weaknesses, and improvement suggestions
- **Progress Tracking**: Live scoring and progress indicators
- **Comprehensive Reports**: Final summary with actionable insights
- **Export Capabilities**: Download reports in JSON format
- **Session Management**: Skip, retry, and navigate between questions
- **Personalized Feedback**: Role-specific evaluation criteria

### 🆕 RAG-Powered Resume Analysis
- **Resume Upload**: Upload PDF or DOCX resume files
- **Contextual Questions**: Questions tailored to your specific background and experience
- **Semantic Search**: Advanced retrieval of relevant resume content
- **Personalized Evaluation**: Assessment based on your actual experience and skills
- **Custom Summary**: Interview summary that connects to your career background
- **Smart Matching**: Questions that align with your projects, skills, and experience

## 🚀 Getting Started

### Prerequisites
- Python 3.8 or higher
- Groq API key (free at https://console.groq.com/)
- Pinecone API key (optional, for advanced RAG features - free at https://www.pinecone.io/)

### Installation

1. **Clone the repository**:
   ```bash
   git clone <repository-url>
   cd hcl_guvi
   ```

2. **Create and activate virtual environment**:
   ```bash
   python -m venv venv
   .\venv\Scripts\Activate.ps1  # Windows
   # source venv/bin/activate  # Linux/Mac
   ```

3. **Install dependencies**:
   ```bash
   pip install -r requirements.txt
   ```

4. **Configure environment variables**:
   - Open `.env` file
   - Replace with your actual API keys:
     ```
     GROQ_API_KEY="your_actual_groq_api_key_here"
     PINECONE_API_KEY="your_pinecone_api_key_here"  # Optional for RAG features
     ```

5. **Run the application**:
   ```bash
   streamlit run app.py
   ```

6. **Open your browser** and navigate to `http://localhost:8501`

## 📋 How to Use

### Starting an Interview
1. **Select Job Role**: Choose from the dropdown menu
2. **Pick Domain**: Select your specialization area
3. **Choose Interview Mode**: Technical, Behavioral, or Mixed
4. **Set Question Count**: 3-8 questions (default: 5)
5. **📄 Upload Resume (Optional)**: Upload your PDF or DOCX resume for personalized questions
6. **Click "Start Interview"**

### 🆕 Using RAG Features
- **Resume Upload**: Upload PDF/DOCX files in the sidebar
- **Automatic Processing**: Resume content is automatically extracted and analyzed
- **Contextual Questions**: Get questions tailored to your specific experience and background
- **Personalized Evaluation**: Receive feedback that references your actual skills and projects
- **Enhanced Summary**: Final report connects interview performance to your career background

### During the Interview
- **Answer Questions**: Type your responses in the text area
- **Get Immediate Feedback**: Receive instant AI evaluation after each answer
- **Track Progress**: Monitor your average score in real-time
- **Navigate Flexibly**: Skip questions, retry, or go back if needed

### After Completion
- **Review Final Report**: Comprehensive analysis with overall score
- **Identify Strengths**: See what you did well
- **Improvement Areas**: Get specific suggestions for growth
- **Action Plan**: Receive recommended resources and next steps
- **Export Results**: Download detailed reports for future reference

## 🛠️ Technical Architecture

### Tech Stack
- **Frontend**: Streamlit (Web UI)
- **Backend**: Python
- **LLM**: Groq API (openai/gpt-oss-120b)
- **Data**: JSON for session management
- **Environment**: python-dotenv for configuration
- **RAG Stack**:
  - **Vector Database**: Pinecone (for advanced RAG)
  - **Embeddings**: Sentence Transformers (all-MiniLM-L6-v2)
  - **Text Processing**: LangChain text splitters
  - **Document Processing**: PyPDF2, python-docx
  - **Vector Search**: FAISS-CPU (local fallback)

### Project Structure
```
├── app.py              # Main application file
├── requirements.txt    # Python dependencies
├── .env               # Environment variables (API keys)
├── README.md          # Project documentation
└── venv/              # Virtual environment (created during setup)
```

### Key Components

1. **Question Generation**: 
   - Role-specific prompts
   - Difficulty-balanced questions
   - JSON-structured responses

2. **Answer Evaluation**:
   - Multi-criteria assessment
   - Numerical scoring (1-10)
   - Detailed feedback with suggestions

3. **Report Generation**:
   - Comprehensive analysis
   - Actionable recommendations
   - Performance trending

## 🎯 Evaluation Criteria

### Technical Questions
- Technical accuracy and depth
- Problem-solving approach
- Code quality (when applicable)
- Understanding of concepts

### Behavioral Questions
- Use of STAR format
- Real-world examples
- Leadership and communication skills
- Relevance to role requirements

### General Assessment
- Clarity of communication
- Depth and relevance of responses
- Professional presentation
- Interview readiness

## 🧠 RAG Features Deep Dive

### Resume Processing Pipeline
1. **Document Upload**: Supports PDF and DOCX formats
2. **Text Extraction**: Advanced parsing with PyPDF2 and python-docx
3. **Content Chunking**: Intelligent text splitting using LangChain
4. **Embedding Generation**: Vector embeddings using SentenceTransformers
5. **Semantic Search**: Contextual retrieval of relevant resume sections

### Contextual Question Generation
- **Background Analysis**: AI analyzes resume content for relevant experience
- **Role Alignment**: Questions connect candidate's background to target role
- **Progressive Complexity**: Questions build on demonstrated experience levels
- **Personalization**: Each question references specific projects or skills from resume

### Enhanced Evaluation System
- **Context-Aware Scoring**: Evaluation considers candidate's actual background
- **Experience Relevance**: Feedback references specific resume content
- **Growth-Oriented**: Suggestions based on candidate's career trajectory
- **Personalized Recommendations**: Tailored advice for individual development paths

### Smart Summary Generation
- **Career-Aligned Assessment**: Summary connects interview performance to background
- **Experience Validation**: Identifies how well candidate leveraged their experience
- **Future-Focused**: Recommendations aligned with career growth based on resume
- **Holistic View**: Combines technical skills, experience, and interview performance

## 📊 Scoring System

- **9-10**: Excellent - Interview ready
- **7-8**: Good - Minor improvements needed
- **5-6**: Average - Practice recommended
- **3-4**: Below Average - Significant improvement needed
- **1-2**: Poor - Extensive preparation required

## 🔧 Configuration Options

### Environment Variables
```bash
GROQ_API_KEY=your_groq_api_key_here
PINECONE_API_KEY=your_pinecone_api_key_here  # Optional for RAG features
```

### Customizable Settings
- Number of questions (3-8)
- Interview modes
- Job roles and domains
- Evaluation criteria weights

## 📈 Export Features

### Available Formats
- **Full Report**: Complete session data including questions, answers, evaluations
- **Summary Report**: Condensed version with key insights and recommendations

### Export Contents
- Interview configuration
- All questions and answers
- Individual question scores and feedback
- Final comprehensive report
- Improvement recommendations
- Timestamp and session metadata

## 🤝 Contributing

1. Fork the repository
2. Create a feature branch
3. Make your changes
4. Add tests if applicable
5. Submit a pull request

## 📄 License

This project is licensed under the MIT License - see the LICENSE file for details.

## 🆘 Troubleshooting

### Common Issues

1. **API Key Error**:
   - Ensure your Groq API key is correctly set in the `.env` file
   - Verify the key is active and has sufficient credits

2. **Import Errors**:
   - Ensure virtual environment is activated
   - Run `pip install -r requirements.txt`

3. **Streamlit Issues**:
   - Try `streamlit run app.py --server.port 8502` if port 8501 is occupied
   - Clear browser cache if interface appears broken

4. **JSON Parsing Errors**:
   - The app includes fallback mechanisms for API response issues
   - Check your internet connection

### Getting Help
- Check the console for detailed error messages
- Ensure all dependencies are installed correctly
- Verify your Python version (3.8+ required)

## 🚀 Future Enhancements

- [ ] Voice input/output integration
- [ ] PDF report generation
- [ ] Multi-language support
- [ ] Custom question sets
- [ ] Performance analytics dashboard
- [ ] Mock interview scheduling
- [ ] Video interview simulation
- [ ] Integration with LinkedIn/job boards

## 📞 Support

For support, please open an issue in the repository or contact the development team.

---

**Made with ❤️ for job seekers worldwide**
