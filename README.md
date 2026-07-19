# 💼 AI-Powered Intelligent Hiring Assistant & Candidate RAG Mentor

[![Live Demo](https://img.shields.io/badge/🚀_Live_Demo-Streamlit_Cloud-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white)](https://intelligent-hiring-assistant-tadkx2h4dze2kvunxk8oen.streamlit.app/)
![Python](https://img.shields.io/badge/Python-3.9+-3776AB?style=for-the-badge&logo=python&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-FF4B4B?style=for-the-badge&logo=Streamlit&logoColor=white)
![Scikit-Learn](https://img.shields.io/badge/scikit--learn-F7931E?style=for-the-badge&logo=scikit-learn&logoColor=white)
![Gemini AI](https://img.shields.io/badge/Google%20Gemini-8E44AD?style=for-the-badge&logo=google&logoColor=white)
![License](https://img.shields.io/badge/License-MIT-green?style=for-the-badge)

> 🔗 **Live Web Application**: [https://intelligent-hiring-assistant-tadkx2h4dze2kvunxk8oen.streamlit.app/](https://intelligent-hiring-assistant-tadkx2h4dze2kvunxk8oen.streamlit.app/)

An end-to-end intelligent recruitment evaluation platform and candidate career mentor. The system parses resumes, predicts job role suitability using an **Ensemble Random Forest Classifier**, measures semantic alignment using **SentenceTransformers / TF-IDF**, and generates humanized, personalized career advice and RAG chatbot interactions powered by **Google Gemini 2.5 Flash**.

---

## 🌟 Key Features

1.  **📄 Smart Resume Parser & PII Sanitizer**:
    *   Extracts text from PDF and TXT documents.
    *   Automatically cleans regular expressions, stripping PII (emails, phone numbers) before sending data to external APIs for candidate privacy.
    *   Dynamically extracts candidate names for personalized greetings (`Dear Manish,`).

2.  **🌲 Job Role Classifier (Ensemble Random Forest)**:
    *   Trained on a 1,000-sample resume dataset across 6 core tech & business roles.
    *   Achieves **99% weighted F1-score accuracy** using 100 decision trees with sublinear TF-IDF scaling.
    *   Extracts **Feature Importances** to show top influential skill keywords per category.

3.  **🎯 Semantic Match Engine**:
    *   Dual-mode similarity matcher: dense vector embeddings (`sentence-transformers/all-MiniLM-L6-v2`) for concept-level matching and fast local TF-IDF matrix cosine similarity for offline runs.
    *   Highlights set intersection of **Matched Skills** vs. **Missing Keywords**.

4.  **💬 Explainable AI Feedback & Candidate RAG Mentor ("Alex")**:
    *   Generates warm, personalized alignment reports addressing candidates directly by name.
    *   Includes **Quick Prompt Pills** (*"What key skills am I missing?"*, *"Ask me a mock interview question"*, *"How to improve my summary?"*, *"Explain my fit score"*).
    *   Fully functional in both API mode and rich offline demo mode.

5.  **🎨 Premium Neon Glassmorphism UI**:
    *   High-contrast dark mode dashboard built with modern typography (`Outfit`), glowing radial backdrop, glassmorphism cards, and responsive sidebar.

---

## 📁 Project Architecture

```
intelligent-hiring-assistant/
├── app.py                   # Main Streamlit web application & UI stylesheet
├── requirements.txt         # Project package dependencies
├── .gitignore               # Excludes bytecode, local cache, and binary weights
├── data/                    # Dataset directory
│   └── resume_dataset.csv   # Auto-generated structured resume dataset (1,000 records)
├── models/                  # ML/DL classification & matching engines
│   ├── classifier.py        # Random Forest model training & feature importances
│   ├── matcher.py           # Similarity matching algorithm (Transformers / TF-IDF)
│   ├── resume_classifier.pkl# Saved Random Forest model weights
│   └── vectorizer.pkl       # Saved sublinear TF-IDF vectorizer
└── services/                # Backend service modules
    ├── parser.py            # PDF/TXT parser & text sanitizer
    └── llm_helper.py        # Google Gen AI SDK connector & chatbot fallback logic
```

---

## 🛠️ Installation & Setup

### 1. Clone the Repository
```bash
git clone https://github.com/manishalley/intelligent-hiring-assistant.git
cd intelligent-hiring-assistant
```

### 2. Install Dependencies
```bash
pip install -r requirements.txt
```

### 3. Initialize/Train Model Weights
```bash
python models/classifier.py
```

### 4. Run the Streamlit Dashboard
```bash
streamlit run app.py
```
*The app will automatically open in your default browser at `http://localhost:8501`.*

---

## 🔑 Environment Variables (Optional)

To enable live Google Gemini 2.5 Flash API feedback:
- **Windows (PowerShell)**:
  ```powershell
  $env:GEMINI_API_KEY="your-api-key-here"
  ```
- **Linux / macOS**:
  ```bash
  export GEMINI_API_KEY="your-api-key-here"
  ```
*(You can also paste your API key directly into the sidebar text box inside the web UI).*

---

## ☁️ Deployment

This project is optimized for **Streamlit Community Cloud**:
1. Fork/Push this repository to GitHub.
2. Log in to [share.streamlit.io](https://share.streamlit.io) with GitHub.
3. Click **New App**, set `app.py` as the main file path, and click **Deploy**.
4. *(Optional)* Add `GEMINI_API_KEY = "your-key"` in the App Secrets settings.

---

## 📜 License
Distributed under the **MIT License**. See `LICENSE` for more information.
