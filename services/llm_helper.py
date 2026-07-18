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

def generate_explainable_feedback(resume_text: str, job_description: str, score: float, matched_keywords: list, missing_keywords: list, api_key=None) -> str:
    """Generates detailed, explainable evaluation feedback using Gemini 2.5 Flash."""
    client = get_gemini_client(api_key)
    
    if not client:
        # Humanized Fallback Mock Feedback if API key is not configured
        mock_feedback = f"""### 👋 Welcome to Your Career Alignment Report!

*Note: This is a pre-loaded demonstration report. To get custom, live AI feedback matching any resume, simply paste your **Gemini API Key** in the sidebar.*

---

#### 🌟 The Big Picture
Your profile shows a **{score:.1%} match** for this position. This is an encouraging start! You have a solid foundation in the core technical skills requested, and with a few strategic adjustments to how you present your experience, you could make a compelling candidate.

#### 🚀 Where You Shine (Strengths)
1.  **Strong Foundations**: You already have hands-on exposure to key requirements like **{", ".join(matched_keywords[:3]) if matched_keywords else "Python, Machine Learning, and Web APIs"}**. These form the backbone of this position.
2.  **Practical Project Context**: Your resume highlights practical application building, showing you don't just learn concepts but know how to write code and ship features.

#### 💡 Let's Bridge the Gap (Areas to Develop)
1.  **Missing Keywords**: The job description specifically looks for tools like **{", ".join(missing_keywords[:3]) if missing_keywords else "cloud deployment, containers, or test frameworks"}**. If you have worked with these, make sure they are prominently featured on your resume.
2.  **Show the Impact**: Recruiters love numbers. Instead of just listing your tasks, try to frame them around the results (e.g., *"reduced loading time by 15%"* or *"automated grading for 100+ students"*).

#### 🛠️ Your Next Action Steps
*   **Resume Update**: Add a dedicated "Technical Skills" section right at the top, making sure to list **{", ".join(missing_keywords[:2]) if missing_keywords else "industry-standard tools"}** if you have experience with them.
*   **Prepare to Discuss**: Be ready to walk through your projects and explain the design decisions behind them during technical screen conversations.
"""
        return mock_feedback

    prompt = f"""
    You are a seasoned, warm, and highly supportive Technical Recruiter and Career Mentor. 
    Review the candidate's resume and evaluate how it aligns with the target Job Description.
    
    **Evaluation Metrics (For your reference):**
    - Match Score: {score:.1%}
    - Matched Keywords: {", ".join(matched_keywords)}
    - Missing Keywords: {", ".join(missing_keywords)}
    - Resume Details: {resume_text}
    - Job Requirements: {job_description}
    
    **Task:**
    Write a personalized, encouraging, and highly professional career feedback report. 
    
    **Tone Guidelines:**
    - Speak directly to the candidate (use "you" and "your", not "the candidate" or "the applicant").
    - Be warm, supportive, and constructive. Avoid cold, robotic recruiter-speak or raw mathematical tables.
    - Start by greeting them by name (look for their name at the top of the resume).
    
    **Structure of the Report:**
    1. **Overall Impression**: Give a warm welcome. Explain what their {score:.1%} fit score means in a practical, human sense (e.g., "You have a fantastic baseline for this role, especially around...").
    2. **Your Standout Strengths**: Detail 2-3 specific areas where their background beautifully aligns with the job. Reference their actual projects or experiences directly (e.g. "Your work on X project shows that you...").
    3. **Opportunities to Align Better**: Gently highlight the most critical skills or requirements from the Job Description that seem to be missing or less visible in their resume. Frame these as "things to highlight" rather than "failures."
    4. **Actionable Roadmap**: Provide 3 concrete, clear, and highly encouraging steps they can take next to upgrade their resume, learn missing skills, or ace an interview for this specific role.
    
    Format the response in beautiful, readable Markdown. Make it feel like an email or a personalized letter from a supportive mentor.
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
    client = get_gemini_client(api_key)
    
    if not client:
        # Humanized chatbot response
        user_msg_lower = user_message.lower()
        if "skill" in user_msg_lower or "missing" in user_msg_lower:
            return "Looking at the requirements, adding skills like cloud services or specific developer tools would be a great boost. If you check the 'Explainable AI Feedback' tab, I've listed a few specific keywords that you might want to add to your resume if you have experience with them!"
        elif "interview" in user_msg_lower or "prepare" in user_msg_lower:
            return "To get ready for the interview, I'd suggest practicing explaining your projects. Be ready to talk about the problems you solved, what technologies you used, and what you learned. Would you like me to do a quick mock interview question with you?"
        elif "salary" in user_msg_lower or "pay" in user_msg_lower:
            return "That's a great question! I don't see any salary details mentioned in the job description provided. However, during your initial recruiter call, it's completely natural to ask about the compensation range for this position."
        else:
            return "Hey there! I'm your career advisor chatbot. (API Key not configured - running in demo mode). Feel free to ask me anything about how your resume fits the role, how to highlight your projects, or tips for preparing for the technical interview!"

    # Construct chat conversation with context
    system_instruction = f"""
    You are "Alex", a friendly, empathetic, and expert Career Coach and Hiring Advisor. 
    You are helping a candidate evaluate their fit for a job.
    
    **Context:**
    - Candidate's Resume: {resume_text}
    - Target Job Description: {job_description}
    
    **Your Personality & Style:**
    - You are encouraging, friendly, and speak naturally. Use warm greetings (e.g., "That's a really great question!", "I'd love to help you with that!").
    - Address the candidate directly using "you" and "your".
    - Avoid robotic templates. Keep your answers conversational, short, and to the point.
    - If they ask about interview preparation, offer to practice a mock interview question with them.
    - If they ask about resume revisions, offer to help them rewrite a specific bullet point.
    - If they ask about details not in the resume or job description, answer honestly but offer general career advice on how they can ask the recruiter about it.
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
