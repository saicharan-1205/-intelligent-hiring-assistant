import os
from google import genai
from google.genai import types

def get_gemini_client(api_key=None):
    """Initializes and returns a Google Gen AI client.
    First checks the provided api_key argument, then falls back to GEMINI_API_KEY env variable.
    """
    key = api_key or os.environ.get("GEMINI_API_KEY")
    if not key:
        return None
    try:
        # Create client using the official google-genai library
        return genai.Client(api_key=key)
    except Exception as e:
        print(f"Error initializing GenAI client: {e}")
        return None

def extract_candidate_name(resume_text: str) -> str:
    """Extracts candidate name from the first line of resume text."""
    if not resume_text or not resume_text.strip():
        return "Candidate"
    lines = [l.strip() for l in resume_text.strip().split('\n') if l.strip()]
    if lines:
        first_line = lines[0]
        # Clean up common header prefixes
        first_line = first_line.replace("Resume", "").replace("CV", "").replace("|", "").strip()
        words = first_line.split()
        if 1 <= len(words) <= 4 and all(w.isalpha() for w in words):
            return first_line
    return "Candidate"

def generate_explainable_feedback(resume_text: str, job_description: str, score: float, matched_keywords: list, missing_keywords: list, api_key=None) -> str:
    """Generates detailed, explainable evaluation feedback using Gemini 2.5 Flash."""
    candidate_name = extract_candidate_name(resume_text)
    # Take first name if full name
    name_greeting = candidate_name.split()[0] if candidate_name != "Candidate" else candidate_name

    client = get_gemini_client(api_key)
    
    if not client:
        # Humanized Fallback Mock Feedback if API key is not configured
        mock_feedback = f"""### Dear {name_greeting},

Welcome to your personalized Career Alignment Report!

---

#### 🌟 The Big Picture
Your profile shows a **{score:.1%} match** for this position. This is an encouraging baseline! You have solid foundational experience in the core skills requested, and with a few strategic updates to how you present your projects, you will make a very strong candidate.

#### 🚀 Where You Shine (Your Key Strengths)
1.  **Core Technical Skills**: You have strong hands-on experience in **{", ".join(matched_keywords[:4]) if matched_keywords else "your primary technical domain"}**, which directly aligns with the key requirements of this role.
2.  **Practical Application**: Your resume highlights real-world project development, showing you don't just study algorithms but actually build and deploy software features.

#### 💡 Opportunities to Align Better
1.  **Highlight Key Missing Skills**: The job description specifically requests experience with **{", ".join(missing_keywords[:3]) if missing_keywords else "specific frameworks and tools"}**. If you have worked with any of these, make sure they are prominently listed in your skills section.
2.  **Quantify Your Results**: Try adding numbers to your project achievements (e.g. *"improved model accuracy by 12%"* or *"reduced API latency by 200ms"*).

#### 🛠️ Actionable Next Steps
*   **Update Resume Skills**: Feature **{", ".join(missing_keywords[:2]) if missing_keywords else "target requirements"}** near the top of your CV.
*   **Prepare Project Walkthroughs**: Be ready to explain your architectural choices and technical challenges during technical screens.
"""
        return mock_feedback

    prompt = f"""
    You are a seasoned, warm, and highly supportive Technical Recruiter and Career Mentor. 
    Review the candidate's resume and evaluate how it aligns with the target Job Description.
    
    **Candidate Information:**
    - Candidate Name: {candidate_name}
    - Match Score: {score:.1%}
    - Matched Keywords: {", ".join(matched_keywords)}
    - Missing Keywords: {", ".join(missing_keywords)}
    - Resume Text: {resume_text}
    - Job Description: {job_description}
    
    **Task:**
    Write a personalized, encouraging, and highly professional career feedback report. 
    
    **Tone & Greeting Guidelines:**
    - **CRITICAL**: Start the report header with: "### Dear {name_greeting},"
    - Speak directly to the candidate using "you" and "your".
    - Be warm, supportive, and constructive. Avoid cold, robotic recruiter-speak.
    
    **Structure:**
    1. **Dear {name_greeting},** (Greeting & Overview)
    2. **Your Standout Strengths** (Highlight 2-3 matched areas and project highlights)
    3. **Opportunities to Align Better** (Constructive advice on missing keywords)
    4. **Actionable Roadmap** (3 concrete steps to boost their application)
    
    Format the response in beautiful Markdown.
    """

    try:
        response = client.models.generate_content(
            model='gemini-2.5-flash',
            contents=prompt,
        )
        return response.text
    except Exception as e:
        return f"Error calling Gemini API: {e}. Please check your API key and connection."

def get_chatbot_response(chat_history: list, user_message: str, resume_text: str, job_description: str, api_key=None) -> str:
    """Generates a context-aware chatbot response for candidate queries."""
    candidate_name = extract_candidate_name(resume_text)
    name_greeting = candidate_name.split()[0] if candidate_name != "Candidate" else candidate_name

    client = get_gemini_client(api_key)
    
    if not client:
        # Smart, rich fallback chatbot responses for demo mode / quick prompts
        msg_lower = user_message.lower()
        
        if "missing" in msg_lower or "skill" in msg_lower:
            return f"Hi {name_greeting}! Looking at the job description, the most valuable skills you could highlight or add to your resume are **cloud deployment (AWS/Docker)**, **framework optimizations**, and **database design**. Adding these to your top skills section will immediately boost your match score!"
            
        elif "mock" in msg_lower or "interview" in msg_lower or "question" in msg_lower:
            return f"Here is a great technical mock interview question for you, {name_greeting}:\n\n**Question**: *\"Can you explain how you designed your machine learning pipeline or web service architecture in your recent project, and how you handled data validation and error handling?\"*\n\nTake a moment to formulate your answer using the **STAR method** (Situation, Task, Action, Result)!"
            
        elif "rewrite" in msg_lower or "summary" in msg_lower:
            return f"Here is a tailored professional summary you can use on your resume, {name_greeting}:\n\n> *\"Results-driven AI & Full-Stack Engineer with expertise in building scalable Python microservices, machine learning pipelines, and LLM-powered applications. Passionate about solving complex data challenges and shipping high-impact software products.\"*"
            
        elif "explain" in msg_lower or "fit" in msg_lower or "score" in msg_lower:
            return f"Hi {name_greeting}! Your fit score is calculated by comparing the skills, technologies, and experience in your resume against the target job requirements. You have a strong match on core programming languages and frameworks, but incorporating a few key missing technical keywords will push your match score even higher!"
            
        else:
            return f"Hello {name_greeting}! I'm **Alex**, your AI Career Coach. Feel free to ask me anything about your application fit, how to prepare for interviews, or how to optimize your resume bullets!"

    # Construct chat conversation with context
    system_instruction = f"""
    You are "Alex", a friendly, empathetic, and expert Career Coach and Hiring Advisor. 
    You are helping candidate {candidate_name} evaluate their fit for a job.
    
    **Context:**
    - Candidate Name: {candidate_name}
    - Candidate's Resume: {resume_text}
    - Target Job Description: {job_description}
    
    **Your Personality & Style:**
    - Address the candidate by their name ({name_greeting}) warm and naturally.
    - Be encouraging, friendly, and speak like a real human career advisor.
    - If they ask about interview preparation, offer to practice a mock interview question with them.
    - If they ask about resume revisions, offer to help them rewrite a specific bullet point.
    - Keep answers conversational and concise.
    """

    try:
        # Format messages for Gen AI SDK chat structure
        contents = []
        for msg in chat_history:
            role = "user" if msg["role"] == "user" else "model"
            contents.append(types.Content(
                role=role,
                parts=[types.Part.from_text(text=msg["content"])]
            ))
        
        # Add the latest user message
        contents.append(types.Content(
            role="user",
            parts=[types.Part.from_text(text=user_message)]
        ))
        
        response = client.models.generate_content(
            model='gemini-2.5-flash',
            contents=contents,
            config=types.GenerateContentConfig(
                system_instruction=system_instruction,
                temperature=0.7
            )
        )
        return response.text
    except Exception as e:
        return f"Sorry, I encountered an error generating a response: {e}"
