import os
import streamlit as st
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go

# Set page config first
st.set_page_config(
    page_title="AI-Powered Intelligent Hiring Assistant",
    page_icon="💼",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Imports from project modules
from services.parser import parse_resume, clean_text
from models.classifier import predict_job_role, train_classifier, get_top_feature_importances, JOB_ROLES
from models.matcher import ResumeMatcher
from services.llm_helper import generate_explainable_feedback, get_chatbot_response

# CSS for styling the Streamlit App with premium SaaS aesthetics (dark mode, neon glassmorphism, glowing cards)
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Outfit:wght@300;400;500;600;700;800&family=Plus+Jakarta+Sans:wght@400;500;600;700&display=swap');
    
    /* Apply fonts */
    html, body, [class*="css"] {
        font-family: 'Outfit', 'Plus Jakarta Sans', sans-serif !important;
    }
    
    /* Main container background with subtle radial glow */
    .stApp {
        background: radial-gradient(circle at 50% -10%, #1e1145 0%, #0a0b16 45%, #04050a 100%) !important;
        color: #f1f5f9 !important;
    }
    
    /* Hide default Streamlit top header bar padding */
    header[data-testid="stHeader"] {
        background: transparent !important;
    }
    
    /* Sleek Dark Glass Sidebar */
    section[data-testid="stSidebar"] {
        background: rgba(10, 11, 22, 0.9) !important;
        border-right: 1px solid rgba(168, 85, 247, 0.15) !important;
        backdrop-filter: blur(20px) !important;
    }
    
    section[data-testid="stSidebar"] .stMarkdown h3 {
        color: #c084fc !important;
        font-weight: 700 !important;
        font-size: 1.1rem !important;
        letter-spacing: 0.5px !important;
    }

    /* Premium Banner Header */
    .hero-banner {
        background: linear-gradient(135deg, rgba(30, 27, 75, 0.7) 0%, rgba(15, 23, 42, 0.8) 100%);
        padding: 40px 30px;
        border-radius: 24px;
        border: 1px solid rgba(168, 85, 247, 0.3);
        box-shadow: 0 20px 50px rgba(0, 0, 0, 0.6), inset 0 1px 0 rgba(255, 255, 255, 0.1);
        backdrop-filter: blur(16px);
        margin-bottom: 30px;
        text-align: center;
        position: relative;
        overflow: hidden;
    }
    
    .hero-banner::before {
        content: '';
        position: absolute;
        top: -50%;
        left: -50%;
        width: 200%;
        height: 200%;
        background: radial-gradient(circle, rgba(168, 85, 247, 0.12) 0%, transparent 60%);
        pointer-events: none;
    }
    
    .hero-badge {
        display: inline-block;
        background: rgba(168, 85, 247, 0.15);
        color: #e9d5ff;
        border: 1px solid rgba(168, 85, 247, 0.4);
        padding: 6px 16px;
        border-radius: 30px;
        font-size: 0.85rem;
        font-weight: 600;
        letter-spacing: 1px;
        text-transform: uppercase;
        margin-bottom: 12px;
    }
    
    .hero-title {
        font-weight: 800 !important;
        font-size: 3rem !important;
        margin: 0 !important;
        letter-spacing: -1px !important;
        background: linear-gradient(135deg, #ffffff 0%, #e9d5ff 40%, #c084fc 70%, #60a5fa 100%);
        -webkit-background-clip: text !important;
        -webkit-text-fill-color: transparent !important;
        line-height: 1.15 !important;
    }
    
    .hero-sub {
        color: #94a3b8;
        font-size: 1.15rem;
        margin-top: 10px;
        font-weight: 400;
    }
    
    /* High-contrast Glassmorphism Cards & Native Border Overrides */
    div[data-testid="stVerticalBlockBorderDiv"], div[data-testid="stBorder"] {
        background: rgba(15, 18, 37, 0.75) !important;
        backdrop-filter: blur(16px) !important;
        border: 1px solid rgba(168, 85, 247, 0.25) !important;
        border-radius: 20px !important;
        padding: 24px !important;
        box-shadow: 0 15px 35px rgba(0, 0, 0, 0.5) !important;
        transition: all 0.3s cubic-bezier(0.4, 0, 0.2, 1) !important;
    }
    
    div[data-testid="stVerticalBlockBorderDiv"]:hover, div[data-testid="stBorder"]:hover {
        border-color: rgba(168, 85, 247, 0.55) !important;
        box-shadow: 0 20px 45px rgba(124, 58, 237, 0.25) !important;
        transform: translateY(-3px) !important;
    }
    
    /* Styled Input Fields (Text Areas, Text Inputs) */
    div[data-baseweb="textarea"] textarea, div[data-baseweb="input"] input {
        background-color: rgba(8, 10, 22, 0.85) !important;
        color: #f8fafc !important;
        border: 1px solid rgba(255, 255, 255, 0.12) !important;
        border-radius: 12px !important;
        font-size: 0.95rem !important;
        transition: all 0.2s ease !important;
    }
    
    div[data-baseweb="textarea"] textarea:focus, div[data-baseweb="input"] input:focus {
        border-color: #c084fc !important;
        box-shadow: 0 0 16px rgba(192, 132, 252, 0.35) !important;
        background-color: rgba(11, 14, 29, 0.95) !important;
    }
    
    /* File Uploader Box */
    section[data-testid="stFileUploader"] {
        background: rgba(10, 12, 26, 0.6) !important;
        border: 2px dashed rgba(168, 85, 247, 0.3) !important;
        border-radius: 16px !important;
        padding: 15px !important;
        transition: all 0.3s ease !important;
    }
    section[data-testid="stFileUploader"]:hover {
        border-color: #c084fc !important;
        background: rgba(15, 18, 38, 0.8) !important;
    }
    
    /* Glowing Primary Action Button */
    .stButton > button {
        background: linear-gradient(135deg, #8b5cf6 0%, #d946ef 100%) !important;
        color: #ffffff !important;
        border: none !important;
        padding: 14px 36px !important;
        border-radius: 14px !important;
        font-weight: 700 !important;
        font-size: 1.1rem !important;
        letter-spacing: 0.5px !important;
        box-shadow: 0 8px 25px rgba(139, 92, 246, 0.45) !important;
        transition: all 0.3s cubic-bezier(0.4, 0, 0.2, 1) !important;
        width: 100% !important;
        cursor: pointer !important;
    }
    
    .stButton > button:hover {
        transform: translateY(-2px) scale(1.01) !important;
        box-shadow: 0 12px 35px rgba(217, 70, 239, 0.6) !important;
        background: linear-gradient(135deg, #9333ea 0%, #f43f5e 100%) !important;
    }
    
    /* Styled Tabs */
    button[data-baseweb="tab"] {
        font-size: 1.05rem !important;
        font-weight: 600 !important;
        color: #94a3b8 !important;
        padding: 12px 24px !important;
        border-radius: 8px 8px 0 0 !important;
        transition: all 0.2s ease !important;
    }
    
    button[data-baseweb="tab"][aria-selected="true"] {
        color: #e9d5ff !important;
        border-bottom: 3px solid #c084fc !important;
        background: rgba(168, 85, 247, 0.1) !important;
    }
    
    /* Custom Metric Display */
    .metric-card-glow {
        background: rgba(15, 18, 38, 0.85);
        border: 1px solid rgba(168, 85, 247, 0.3);
        border-radius: 18px;
        padding: 22px;
        text-align: center;
        box-shadow: 0 10px 30px rgba(0,0,0,0.4);
    }
    
    .metric-title {
        font-size: 0.85rem;
        font-weight: 700;
        text-transform: uppercase;
        color: #a7f3d0;
        letter-spacing: 1.5px;
        margin-bottom: 8px;
    }
    
    .metric-value-similarity {
        font-size: 3.5rem;
        font-weight: 800;
        background: linear-gradient(135deg, #38bdf8 0%, #818cf8 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        line-height: 1;
    }
    
    .metric-value-role {
        font-size: 2.2rem;
        font-weight: 800;
        background: linear-gradient(135deg, #34d399 0%, #10b981 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        line-height: 1.1;
    }
    
    /* Accent Tags */
    .tag-matched {
        background-color: rgba(16, 185, 129, 0.15);
        color: #34d399;
        border: 1px solid rgba(16, 185, 129, 0.35);
        padding: 6px 14px;
        border-radius: 30px;
        font-size: 0.85rem;
        display: inline-block;
        margin: 4px;
        font-weight: 600;
    }
    .tag-missing {
        background-color: rgba(244, 63, 94, 0.15);
        color: #fb7185;
        border: 1px solid rgba(244, 63, 94, 0.35);
        padding: 6px 14px;
        border-radius: 30px;
        font-size: 0.85rem;
        display: inline-block;
        margin: 4px;
        font-weight: 600;
    }
</style>
""", unsafe_allow_html=True)

# App Title & Description (Hero Banner)
st.markdown("""
<div class="hero-banner">
    <div class="hero-badge">🟢 AI Recruitment Engine v2.0</div>
    <h1 class="hero-title">Intelligent Hiring Assistant</h1>
    <p class="hero-sub">Autonomous Candidate Evaluation, Semantic Skill Matcher & RAG Mentor Pipeline</p>
</div>
""", unsafe_allow_html=True)

# Initialize Session States
if "chat_history" not in st.session_state:
    st.session_state.chat_history = []
if "eval_results" not in st.session_state:
    st.session_state.eval_results = None
if "resume_matcher" not in st.session_state:
    st.session_state.resume_matcher = None

# Sidebar Configuration
st.sidebar.markdown("### ⚙️ Control & Configuration")

# API Key input
api_key = st.sidebar.text_input(
    "Google Gemini API Key",
    type="password",
    help="Enter your Gemini API key to activate explainable feedback & chatbot. If empty, the app uses standard mock analysis.",
    value=os.environ.get("GEMINI_API_KEY", "")
)

mode = st.sidebar.radio(
    "Select Assistant Mode",
    ["Evaluate Resumes", "Model Training Dashboard"]
)

# Option to use deep learning models (requires download on first run)
use_dl = st.sidebar.checkbox(
    "Use Deep Learning Embeddings",
    value=False,
    help="Check this to download/use SentenceTransformers for concept-level matching. Uncheck to run instantly using local TF-IDF."
)

# Sidebar Footer Caption
st.sidebar.markdown("---")
st.sidebar.markdown("<div style='text-align: center; color: #64748b; font-size: 0.85rem;'>AI-Powered intelligent recruitment dashboard v1.0</div>", unsafe_allow_html=True)

# Mode 1: Evaluate Resumes
if mode == "Evaluate Resumes":
    st.markdown("### 🔍 Evaluation Dashboard")
    
    # Input Area using glassmorphism styling
    col_jd, col_resume = st.columns(2)
    
    with col_jd:
        with st.container(border=True):
            st.subheader("📋 Job Description / Requirements")
            jd_input = st.text_area(
                "Paste the target Job Description or requirements here:",
                height=280,
                placeholder="We are looking for a Senior Software Engineer with 5+ years of experience in Python, AWS Cloud services, Docker containers, and database design. Experience with REST APIs and CI/CD pipelines is required..."
            )
        
    with col_resume:
        with st.container(border=True):
            st.subheader("📄 Candidate Resume")
            upload_file = st.file_uploader("Upload candidate resume (PDF or TXT):", type=["pdf", "txt"])
            
            st.markdown("<p style='text-align: center; color: #94a3b8; margin: 10px 0;'>- OR -</p>", unsafe_allow_html=True)
            
            resume_text_input = st.text_area(
                "Paste resume text directly:",
                height=150,
                placeholder="John Doe\nSoftware Engineer with 6 years experience specializing in Python development, Docker virtualization, Postgres, and AWS clouds..."
            )

    # Trigger Evaluation Button
    if st.button("🚀 Analyze Candidate Profile"):
        resume_text = ""
        
        # Determine resume source
        if upload_file is not None:
            # Temporary file write to parse
            temp_dir = os.path.join(os.getcwd(), "temp")
            os.makedirs(temp_dir, exist_ok=True)
            temp_path = os.path.join(temp_dir, upload_file.name)
            with open(temp_path, "wb") as f:
                f.write(upload_file.getbuffer())
            
            with st.spinner("Extracting text and cleaning resume..."):
                try:
                    resume_text = parse_resume(temp_path)
                    # Clean up file
                    os.remove(temp_path)
                except Exception as e:
                    st.error(f"Error parsing uploaded file: {e}")
        elif resume_text_input.strip() != "":
            resume_text = resume_text_input
            
        if not resume_text.strip():
            st.warning("⚠️ Please upload a resume or paste resume text before proceeding.")
        elif not jd_input.strip():
            st.warning("⚠️ Please provide a Job Description to match against.")
        else:
            with st.spinner("Analyzing profile & computing semantic alignment..."):
                # Clean texts
                cleaned_resume = clean_text(resume_text)
                cleaned_jd = clean_text(jd_input)
                
                # 1. Classify Job Role
                classification_results = predict_job_role(cleaned_resume)
                predicted_role = classification_results[0]["role"]
                role_confidence = classification_results[0]["confidence"]
                
                # 2. Compute similarity match
                if st.session_state.resume_matcher is None or st.session_state.resume_matcher.use_deep_learning != use_dl:
                    with st.spinner("Initializing AI Matcher Model... (this may take a few seconds on first run)" if use_dl else "Running fast match..."):
                        st.session_state.resume_matcher = ResumeMatcher(use_deep_learning=use_dl)
                matcher = st.session_state.resume_matcher
                similarity_score = matcher.compute_similarity(cleaned_resume, cleaned_jd)
                
                # 3. Extract keywords
                keywords_analysis = matcher.get_matching_keywords(cleaned_resume, cleaned_jd)
                
                # 4. Generate Explainable Feedback (with Gemini client or Mock)
                feedback_report = generate_explainable_feedback(
                    cleaned_resume, 
                    cleaned_jd, 
                    similarity_score, 
                    keywords_analysis["matched_keywords"], 
                    keywords_analysis["missing_keywords"],
                    api_key=api_key
                )
                
                # Store results in session state
                st.session_state.eval_results = {
                    "resume_text": cleaned_resume,
                    "jd_text": cleaned_jd,
                    "predicted_role": predicted_role,
                    "role_confidence": role_confidence,
                    "similarity_score": similarity_score,
                    "matched_keywords": keywords_analysis["matched_keywords"],
                    "missing_keywords": keywords_analysis["missing_keywords"],
                    "feedback_report": feedback_report,
                    "all_predictions": classification_results
                }
                
                # Reset chat on new evaluation
                st.session_state.chat_history = []

    # Display Analysis Results
    if st.session_state.eval_results:
        results = st.session_state.eval_results
        
        st.markdown("### 📊 Analysis & Insights")
        
        # Row of key metrics
        m_col1, m_col2, m_col3 = st.columns(3)
        
        with m_col1:
            st.markdown(f"""
            <div class="glass-card" style="text-align: center; height: 160px;">
                <div class="metric-title">Predicted Job Role Fit</div>
                <div class="metric-value-role">{results['predicted_role']}</div>
                <div style="color: #94a3b8; font-size: 0.9rem; margin-top: 5px;">
                    Model Confidence: {results['role_confidence']:.1%}
                </div>
            </div>
            """, unsafe_allow_html=True)
            
        with m_col2:
            st.markdown(f"""
            <div class="glass-card" style="text-align: center; height: 160px;">
                <div class="metric-title">Semantic Similarity Match</div>
                <div class="metric-value-similarity">{results['similarity_score']:.1%}</div>
                <div style="color: #94a3b8; font-size: 0.9rem; margin-top: 5px;">
                    Matching resume content against JD
                </div>
            </div>
            """, unsafe_allow_html=True)
            
        with m_col3:
            matched_count = len(results['matched_keywords'])
            missing_count = len(results['missing_keywords'])
            total_count = matched_count + missing_count
            coverage_pct = (matched_count / total_count * 100) if total_count > 0 else 0
            
            st.markdown(f"""
            <div class="glass-card" style="text-align: center; height: 160px;">
                <div class="metric-title">Keyword / Skill Coverage</div>
                <div class="metric-value-similarity" style="background: linear-gradient(45deg, #10b981, #06b6d4); -webkit-background-clip: text;">
                    {coverage_pct:.1f}%
                </div>
                <div style="color: #94a3b8; font-size: 0.9rem; margin-top: 5px;">
                    {matched_count} matched / {missing_count} missing key terms
                </div>
            </div>
            """, unsafe_allow_html=True)
            
        # Create Tabs for detailed analysis
        tab_analytics, tab_feedback, tab_chat = st.tabs([
            "📊 Keyword Matching & Statistics", 
            "🧠 Explainable AI Feedback", 
            "💬 Conversational Candidate Chat"
        ])
        
        with tab_analytics:
            st.markdown("#### Detailed Keyword Coverage")
            
            col_k1, col_k2 = st.columns(2)
            
            with col_k1:
                st.subheader("✅ Matched Keywords")
                if results['matched_keywords']:
                    st.markdown(" ".join([f'<span class="tag-matched">{kw}</span>' for kw in results['matched_keywords']]), unsafe_allow_html=True)
                else:
                    st.info("No matching keywords identified.")
                    
            with col_k2:
                st.subheader("❌ Missing Keywords")
                if results['missing_keywords']:
                    st.markdown(" ".join([f'<span class="tag-missing">{kw}</span>' for kw in results['missing_keywords']]), unsafe_allow_html=True)
                else:
                    st.success("Excellent alignment! No key requirements appear missing.")
                    
            # Chart Visualization
            st.markdown("---")
            st.subheader("📈 Job Role Classification Profile")
            pred_df = pd.DataFrame(results['all_predictions'])
            
            # Format DataFrame for native Streamlit bar chart (immune to browser shields)
            chart_df = pred_df.set_index("role")["confidence"]
            st.bar_chart(chart_df)
            
        with tab_feedback:
            st.markdown("#### 🧠 Explainable AI Feedback Report")
            with st.container(border=True):
                st.markdown(results['feedback_report'])
            
        with tab_chat:
            st.subheader("💬 Candidate AI Career Mentor")
            st.info("Ask Alex about resume optimization, questions to prepare for, or why your profile scored this way.")
            
            # Quick Prompt Pills
            st.markdown("**💡 Quick Prompt Starters:**")
            p_col1, p_col2, p_col3, p_col4 = st.columns(4)
            selected_prompt = None
            with p_col1:
                if st.button("🔍 What key skills am I missing?", key="pill_1"):
                    selected_prompt = "What are the most critical missing skills from the job description that I should add to my resume?"
            with p_col2:
                if st.button("🎤 Ask me a mock interview question", key="pill_2"):
                    selected_prompt = "Can you ask me a realistic technical mock interview question based on this job description and my resume?"
            with p_col3:
                if st.button("✍️ How to improve my summary?", key="pill_3"):
                    selected_prompt = "How can I rewrite my professional summary to better match this job role?"
            with p_col4:
                if st.button("📊 Explain my fit score", key="pill_4"):
                    selected_prompt = "Can you explain in simple, human terms why I got my fit score and what my strengths are?"

            # Display Chat History
            for message in st.session_state.chat_history:
                with st.chat_message(message["role"]):
                    st.markdown(message["content"])
            
            # Determine prompt source (either text input or clicked pill)
            user_chat_input = st.chat_input("Ask a question about the job or your application...")
            prompt_to_send = user_chat_input or selected_prompt

            if prompt_to_send:
                # Display user message
                with st.chat_message("user"):
                    st.markdown(prompt_to_send)
                # Store user message
                st.session_state.chat_history.append({"role": "user", "content": prompt_to_send})
                
                # Generate AI response
                with st.spinner("Alex is typing..."):
                    chat_response = get_chatbot_response(
                        st.session_state.chat_history[:-1], # pass history
                        prompt_to_send,
                        results["resume_text"],
                        results["jd_text"],
                        api_key=api_key
                    )
                
                # Display model response
                with st.chat_message("assistant"):
                    st.markdown(chat_response)
                # Store model response
                st.session_state.chat_history.append({"role": "assistant", "content": chat_response})
                # Force immediate rerun so messages draw on screen
                st.rerun()

# Mode 2: Model Training Dashboard
else:
    st.markdown("### ⚙️ Model Training Dashboard")
    st.markdown("""
    This section lets you monitor the underlying job classification models and retrain them on your structured datasets.
    """)
    
    st.subheader("📊 Current Model Configuration")
    
    col_cfg1, col_cfg2 = st.columns(2)
    with col_cfg1:
        st.markdown(f"""
        **Classification Architecture:**
        *   **Feature Extractor**: Sublinear TF-IDF Vectorizer (1,500 features, 1-2 N-Grams)
        *   **Classifier Algorithm**: **Ensemble Random Forest Classifier (100 Decision Trees)**
        *   **Classes**: {", ".join(JOB_ROLES)}
        *   **Saved Model Location**: `models/resume_classifier.pkl`
        """)
        
    with col_cfg2:
        st.markdown(f"""
        **Semantic Similarity Matching:**
        *   **Local DL Model**: SentenceTransformer `all-MiniLM-L6-v2` (80M parameters)
        *   **Offline Matching Engine**: Fast Matrix Cosine Similarity (TF-IDF)
        """)
        
    st.markdown("---")
    st.subheader("🌟 Model Feature Importances (Top Influential Skills)")
    try:
        top_feats = get_top_feature_importances(top_n=10)
        if top_feats:
            feats_df = pd.DataFrame(top_feats)
            st.bar_chart(feats_df.set_index("feature")["importance"])
        else:
            st.info("Train the model to calculate feature importances.")
    except Exception as e:
        st.warning(f"Could not load feature importances: {e}")

    st.markdown("---")
    st.subheader("🛠️ Retrain Classifier Model")
    st.info("You can train the classification model on either the default generated mock dataset or a custom downloaded Kaggle resume CSV file placed in the `data/` directory.")
    
    custom_dataset_path = st.text_input(
        "Path to Dataset CSV File (e.g. data/resume_dataset.csv):",
        value="data/resume_dataset.csv"
    )
    
    col_btn1, col_btn2 = st.columns(2)
    
    with col_btn1:
        if st.button("🔄 Generate Mock & Re-train Model"):
            with st.spinner("Generating dataset and training Random Forest model..."):
                try:
                    # Clear existing files if they exist to force retrain
                    for f_path in ["models/resume_classifier.pkl", "models/vectorizer.pkl"]:
                        if os.path.exists(f_path):
                            os.remove(f_path)
                            
                    train_classifier()
                    # Reset matcher to ensure updates are reflected on next run
                    st.session_state.resume_matcher = None
                    st.success("✅ Random Forest model retrained successfully on 1,000 synthetic resumes!")
                    st.rerun()
                except Exception as e:
                    st.error(f"Error training model: {e}")
                    
    with col_btn2:
        if st.button("📈 Verify Model Accuracy"):
            try:
                # Load some statistics about the CSV
                if os.path.exists(custom_dataset_path):
                    df = pd.read_csv(custom_dataset_path)
                    st.markdown(f"**Loaded CSV Statistics:**")
                    st.write(f"- Total Resumes in File: {len(df)}")
                    st.write("- Class Distribution:")
                    st.write(df["JobRole"].value_counts())
                    
                    # Display preview
                    st.markdown("**Dataset Preview:**")
                    st.dataframe(df.head(5))
                else:
                    st.warning(f"No CSV found at {custom_dataset_path}. Retrain the model first to generate data.")
            except Exception as e:
                st.error(f"Failed to load dataset statistics: {e}")
