# AI-Powered Intelligent Hiring Assistant

An AI-powered recruitment support application that analyzes resumes, evaluates job-role suitability, compares candidate skills with job requirements, and provides personalized career guidance.

## Overview

The Intelligent Hiring Assistant combines machine learning, semantic similarity, and generative AI to help candidates understand how their resumes align with potential job roles.

The application provides resume parsing, job-role classification, skill matching, and an interactive career guidance assistant.

## Key Features

- **Resume Parsing:** Extracts text from PDF and TXT resumes.
- **PII Sanitization:** Removes detected email addresses and phone numbers before external API processing.
- **Job Role Classification:** Uses a Random Forest classifier to predict suitable job categories.
- **Semantic Matching:** Uses Sentence Transformers and TF-IDF-based similarity to compare resumes with job requirements.
- **Skill Gap Analysis:** Highlights matching skills and missing keywords.
- **AI-Powered Feedback:** Generates personalized resume and career improvement suggestions using Google Gemini.
- **RAG-Based Career Assistant:** Provides an interactive chatbot for candidate questions.
- **Offline Demo Mode:** Supports a fallback experience when the Gemini API is unavailable.

## Technology Stack

| Category | Technologies |
|---|---|
| Programming Language | Python |
| Frontend / UI | Streamlit |
| Machine Learning | Scikit-learn, Random Forest |
| NLP | Sentence Transformers, TF-IDF |
| Data Processing | Pandas, NumPy |
| Generative AI | Google Gemini API |
| Visualization | Plotly, Matplotlib |
| PDF Processing | PyPDF |

## Project Structure

```text
intelligent-hiring-assistant/
├── app.py
├── requirements.txt
├── .gitignore
├── data/
│   └── resume_dataset.csv
├── models/
│   ├── classifier.py
│   ├── matcher.py
│   ├── resume_classifier.pkl
│   └── vectorizer.pkl
└── services/
    ├── parser.py
    └── llm_helper.py
```

## Installation and Setup

### 1. Clone the repository

```bash
git clone https://github.com/saicharan-1205/-intelligent-hiring-assistant.git
cd -intelligent-hiring-assistant
```

### 2. Create a virtual environment

```bash
python -m venv venv
```

### 3. Activate the environment

**Windows:**

```bash
venv\Scripts\activate
```

### 4. Install dependencies

```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
```

### 5. Initialize the machine learning model

```bash
python models/classifier.py
```

### 6. Run the application

```bash
streamlit run app.py
```

Open the local application at:

`http://localhost:8501`

## Gemini API Configuration

The application can use the Google Gemini API for AI-generated feedback and chatbot responses.

Set your API key in Windows PowerShell:

```powershell
$env:GEMINI_API_KEY="YOUR_API_KEY"
```

Keep API keys private. Never commit them to GitHub.

The application also includes an offline demo fallback.

## Future Improvements

- Add more job categories and training data.
- Improve model evaluation and validation.
- Add candidate report export functionality.
- Improve resume parsing for different document formats.
- Enhance explainability of job-role predictions.
- Add a recruiter-facing candidate comparison dashboard.

## Project Information

This repository contains a local copy and further development of the original Intelligent Hiring Assistant project.

**Original project:** https://github.com/manishalley/intelligent-hiring-assistant

For questions, suggestions, or improvements, feel free to open an issue or submit a pull request.
