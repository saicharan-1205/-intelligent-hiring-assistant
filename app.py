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

# CSS for styling the Streamlit App with premium aesthetics (dark mode, glassmorphism, glowing metrics)
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Outfit:wght@300;400;500;600;700;800&display=swap');
    
    /* Apply font */
    html, body, [class*="css"] {
        font-family: 'Outfit', sans-serif;
    }
    
    /* Main container background */
    .stApp {
        background-color: #0d0f18;
        color: #f1f3f9;
    }
    
    /* Gradient Banner */
    .banner {
        background: linear-gradient(135deg, #1f1147 0%, #0a0524 100%);
        padding: 35px 30px;
        border-radius: 18px;
        border: 1px solid rgba(127, 0, 255, 0.3);
        box-shadow: 0 10px 30px rgba(0, 0, 0, 0.5);
        margin-bottom: 25px;
        text-align: center;
    }
    .banner h1 {
        color: #ffffff !important;
        font-weight: 800;
        font-size: 2.8rem;
        margin: 0;
        letter-spacing: -0.5px;
        background: linear-gradient(45deg, #a855f7, #ec4899, #3b82f6);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
    }
    .banner p {
        color: #b0b4d4;
        font-size: 1.1rem;
        margin-top: 10px;
        margin-bottom: 0;
    }
    
    /* Glassmorphism Cards */
    .glass-card, [data-testid="stBorder"] {
        background: rgba(20, 24, 46, 0.6) !important;
        backdrop-filter: blur(12px) !important;
        border: 1px solid rgba(255, 255, 255, 0.08) !important;
        border-radius: 16px !important;
        padding: 24px !important;
        box-shadow: 0 8px 32px 0 rgba(0, 0, 0, 0.4) !important;
        margin-bottom: 20px !important;
    }
    
    /* Custom Metric Display */
    .metric-title {
        font-size: 0.95rem;
        font-weight: 600;
        text-transform: uppercase;
        color: #94a3b8;
        letter-spacing: 1px;
        margin-bottom: 5px;
    }
    .metric-value-similarity {
        font-size: 3.2rem;
        font-weight: 800;
        background: linear-gradient(45deg, #3b82f6, #06b6d4);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        line-height: 1.1;
    }
    .metric-value-role {
        font-size: 2.2rem;
        font-weight: 700;
        background: linear-gradient(45deg, #10b981, #34d399);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        line-height: 1.2;
        margin-top: 5px;
    }
    
    /* Accent tags */
    .tag-matched {
        background-color: rgba(16, 185, 129, 0.15);
        color: #34d399;
        border: 1px solid rgba(16, 185, 129, 0.3);
        padding: 4px 10px;
        border-radius: 20px;
        font-size: 0.85rem;
        display: inline-block;
        margin: 4px;
        font-weight: 500;
    }
    .tag-missing {
        background-color: rgba(239, 68, 68, 0.15);
        color: #fca5a5;
        border: 1px solid rgba(239, 68, 68, 0.3);
        padding: 4px 10px;
        border-radius: 20px;
        font-size: 0.85rem;
        display: inline-block;
        margin: 4px;
        font-weight: 500;
    }
    
    /* Buttons */
    .stButton>button {
        background: linear-gradient(90deg, #7c3aed, #db2777) !important;
        color: white !important;
        border: none !important;
        padding: 12px 30px !important;
        border-radius: 30px !important;
        font-weight: 600 !important;
        box-shadow: 0 4px 15px rgba(124, 58, 237, 0.4) !important;
        transition: all 0.3s ease !important;
        width: 100%;
    }
    .stButton>button:hover {
        transform: translateY(-2px) !important;
        box-shadow: 0 6px 20px rgba(124, 58, 237, 0.6) !important;
    }
</style>
""", unsafe_allow_html=True)

# App Title & Description
st.markdown("""
<div class="banner">
    <h1>AI-Powered Intelligent Hiring Assistant</h1>
    <p>An end-to-end recruitment evaluation & retriever-based candidate conversational interface</p>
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
