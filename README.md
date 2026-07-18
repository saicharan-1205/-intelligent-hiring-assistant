# AI-Powered Intelligent Hiring Assistant

An end-to-end intelligent recruitment system that evaluates candidate resumes against job descriptions, provides deep explanation reports using generative LLMs, and engages candidates via a conversational assistant interface.

---

## Key Features

1.  **Resume Parsing & Text Processing**: Extracted text from PDF and TXT documents, utilizing regular expression filters for clean text preprocessing.
2.  **Job Role Classification**: A multi-class machine learning classifier (TF-IDF + Logistic Regression) trained on the resume dataset to classify candidate resumes into specific job categories.
3.  **Semantic Match Score**: A retrieval-based scoring mechanism using deep learning embeddings (`sentence-transformers/all-MiniLM-L6-v2`) or TF-IDF cosine similarity matrices to measure overall candidate relevancy against specific job descriptions.
4.  **Explainable feedback (RAG)**: Integration with Google Gemini 2.5 Flash API to output detailed, structured feedback report on the candidate's alignment, highlighting strengths and missing requirements.
5.  **Conversational Chat Interface**: Context-aware candidate chatbot allowing applicants or hiring managers to interact, query matches, and prepare for interviews based on application context.

---

## Project Structure

```
intelligent-hiring-assistant/
├── app.py                   # Main Streamlit web application dashboard
├── requirements.txt         # Project package dependencies
├── data/                    # Contains structured resume training datasets
│   └── resume_dataset.csv   # Auto-generated mock dataset (trainable)
├── models/                  # ML/DL models and logic
│   ├── classifier.py        # Resume classifier model training/prediction
│   ├── matcher.py           # Similarity matching algorithm (Transformer/TF-IDF)
│   ├── resume_classifier.pkl# Saved Logistic Regression model
│   └── vectorizer.pkl       # Saved TF-IDF Vectorizer
└── services/                # App logic modules
    ├── parser.py            # Resume parser (PDF/TXT text extraction)
    └── llm_helper.py        # Google Gen AI SDK integration for feedback/chat
```

---

## Setup & Running the Application

### 1. Install Dependencies
Ensure you have Python 3.9+ installed. In your terminal, navigate to the project directory and run:
```bash
pip install -r requirements.txt
```

### 2. Configure Gemini API Key (Optional but Recommended)
Set your Google Gemini API key as an environment variable or input it directly inside the web UI's sidebar.
*   **Windows (PowerShell)**:
    ```powershell
    $env:GEMINI_API_KEY="your-api-key-here"
    ```
*   **Linux/macOS**:
    ```bash
    export GEMINI_API_KEY="your-api-key-here"
    ```

### 3. Run the Streamlit Application
Start the interactive dashboard using:
```bash
streamlit run app.py
```
This will open the application in your default web browser (typically at `http://localhost:8501`).

---

## Training on Custom/Kaggle Datasets
By default, the application generates a structured mock dataset containing 1,000 synthetic resumes matching the Kaggle dataset's schema.

To train on the full **RayyanKauchali0 Kaggle Resume Dataset**:
1.  Download the dataset CSV or JSON from [Kaggle Resume Dataset URL](https://www.kaggle.com/datasets/rayyankauchali0/resume-dataset).
2.  Save/export it as a CSV file to `data/resume_dataset.csv` (ensure it contains columns `JobRole`, `Skills`, `Education`, and `YearsExperience`).
3.  Open the **Model Training Dashboard** mode in the Streamlit Sidebar and click **Verify Model Accuracy** or **Generate Mock & Re-train Model** to automatically process the new dataset and update the classifier.
