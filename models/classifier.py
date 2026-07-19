import os
import pickle
import pandas as pd
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report

# Ensure directories exist
MODEL_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(os.path.dirname(MODEL_DIR), "data")
os.makedirs(DATA_DIR, exist_ok=True)

MODEL_PATH = os.path.join(MODEL_DIR, "resume_classifier.pkl")
VECTORIZER_PATH = os.path.join(MODEL_DIR, "vectorizer.pkl")

# Predefined job roles and skills for generating synthetic data
JOB_ROLES = ["Software Engineer", "Data Scientist", "HR Manager", "Sales Representative", "Graphic Designer", "Product Manager"]

ROLE_SKILLS = {
    "Software Engineer": ["Python", "Java", "C++", "JavaScript", "HTML", "CSS", "React", "Node.js", "SQL", "Git", "Docker", "Algorithms", "Data Structures"],
    "Data Scientist": ["Python", "R", "SQL", "Machine Learning", "Deep Learning", "TensorFlow", "PyTorch", "Pandas", "NumPy", "Statistics", "Data Visualization", "NLP"],
    "HR Manager": ["Recruiting", "Employee Relations", "Onboarding", "HR Policies", "Talent Acquisition", "Conflict Resolution", "Performance Management", "Communication"],
    "Sales Representative": ["Cold Calling", "Negotiation", "Sales Pitch", "Customer Relationship Management", "CRM", "Salesforce", "Lead Generation", "Communication", "Marketing"],
    "Graphic Designer": ["Photoshop", "Illustrator", "InDesign", "Figma", "UI/UX", "Typography", "Creativity", "Visual Arts", "Web Design", "Adobe Creative Suite"],
    "Product Manager": ["Product Roadmap", "Agile", "Scrum", "Market Research", "Product Lifecycle", "SQL", "Data Analytics", "User Stories", "Leadership", "Stakeholder Management"]
}

EDUCATIONS = ["Bachelors", "Masters", "PhD", "Associate Degree", "High School"]

def generate_mock_dataset(num_records=1000):
    """Generates a structured mock resume dataset matching the RayyanKauchali0 Kaggle schema."""
    np.random.seed(42)
    data = []
    
    first_names = ["John", "Jane", "Alice", "Bob", "Charlie", "Diana", "Ethan", "Fiona", "George", "Hannah", "David", "Emily", "Michael", "Sarah"]
    last_names = ["Smith", "Johnson", "Williams", "Brown", "Jones", "Miller", "Davis", "Garcia", "Rodriguez", "Wilson", "Martinez", "Anderson"]

    for i in range(num_records):
        role = np.random.choice(JOB_ROLES)
        skills_pool = ROLE_SKILLS[role]
        
        # Select 5 to 9 skills for this resume, sometimes adding generic skills
        num_skills = np.random.randint(5, 10)
        selected_skills = list(np.random.choice(skills_pool, min(num_skills, len(skills_pool)), replace=False))
        
        # Add some random skills from other roles to make it realistic
        other_roles = [r for r in JOB_ROLES if r != role]
        random_role = np.random.choice(other_roles)
        random_skills = list(np.random.choice(ROLE_SKILLS[random_role], 2, replace=False))
        selected_skills.extend(random_skills)
        selected_skills = list(set(selected_skills)) # Deduplicate
        
        skills_str = ", ".join(selected_skills)
        years_exp = np.random.randint(0, 16)
        education = np.random.choice(EDUCATIONS, p=[0.5, 0.3, 0.05, 0.1, 0.05])
        name = f"{np.random.choice(first_names)} {np.random.choice(last_names)}"
        
        data.append({
            "Name": name,
            "YearsExperience": years_exp,
            "Skills": skills_str,
            "Education": education,
            "JobRole": role
        })
        
    df = pd.DataFrame(data)
    csv_path = os.path.join(DATA_DIR, "resume_dataset.csv")
    df.to_csv(csv_path, index=False)
    print(f"Generated mock dataset with {num_records} records at: {csv_path}")
    return csv_path

def train_classifier(dataset_path=None):
    """Trains an Ensemble Random Forest Classifier model on the resume dataset."""
    from sklearn.ensemble import RandomForestClassifier

    if dataset_path is None or not os.path.exists(dataset_path):
        csv_path = os.path.join(DATA_DIR, "resume_dataset.csv")
        if not os.path.exists(csv_path):
            print("Dataset file not found. Generating mock dataset...")
            dataset_path = generate_mock_dataset()
        else:
            dataset_path = csv_path

    # Load dataset
    print(f"Loading dataset from {dataset_path}...")
    df = pd.read_csv(dataset_path)
    
    # Preprocess text
    df['Skills'] = df['Skills'].fillna('')
    df['Education'] = df['Education'].fillna('')
    
    # Combine Skills, Education and Years of Experience into a single text representation
    df['text_features'] = df['Skills'] + " " + df['Education'] + " experience " + df['YearsExperience'].astype(str) + " years"

    X = df['text_features']
    y = df['JobRole']

    # Train-test split
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

    # Vectorize text features using sublinear TF-IDF scaling and n-grams
    print("Vectorizing text using TF-IDF with sublinear scaling (1-2 n-grams)...")
    vectorizer = TfidfVectorizer(max_features=1500, ngram_range=(1, 2), sublinear_tf=True)
    X_train_vec = vectorizer.fit_transform(X_train)
    X_test_vec = vectorizer.transform(X_test)

    # Train Random Forest Ensemble Model
    print("Training Ensemble Random Forest Classifier (100 Decision Trees)...")
    model = RandomForestClassifier(n_estimators=100, max_depth=18, random_state=42, n_jobs=-1)
    model.fit(X_train_vec, y_train)

    # Evaluate
    y_pred = model.predict(X_test_vec)
    print("\nModel Evaluation (Ensemble Random Forest):")
    print(classification_report(y_test, y_pred))

    # Save vectorizer and model
    with open(MODEL_PATH, "wb") as f:
        pickle.dump(model, f)
    with open(VECTORIZER_PATH, "wb") as f:
        pickle.dump(vectorizer, f)
    print(f"Random Forest model saved to {MODEL_PATH}")
    print(f"Vectorizer saved to {VECTORIZER_PATH}")

def get_top_feature_importances(top_n=10):
    """Retrieves top N feature importances from the trained Random Forest model."""
    if not os.path.exists(MODEL_PATH) or not os.path.exists(VECTORIZER_PATH):
        train_classifier()

    with open(MODEL_PATH, "rb") as f:
        model = pickle.load(f)
    with open(VECTORIZER_PATH, "rb") as f:
        vectorizer = pickle.load(f)

    if not hasattr(model, "feature_importances_"):
        return []

    importances = model.feature_importances_
    feature_names = vectorizer.get_feature_names_out()
    
    sorted_indices = np.argsort(importances)[::-1][:top_n]
    top_features = []
    for idx in sorted_indices:
        top_features.append({
            "feature": feature_names[idx],
            "importance": float(importances[idx])
        })
    return top_features

def predict_job_role(resume_text: str):
    """Predicts the matching job role for a given resume text."""
    if not os.path.exists(MODEL_PATH) or not os.path.exists(VECTORIZER_PATH):
        print("Classifier model files not found. Training model now...")
        train_classifier()

    with open(MODEL_PATH, "rb") as f:
        model = pickle.load(f)
    with open(VECTORIZER_PATH, "rb") as f:
        vectorizer = pickle.load(f)

    # Transform input text
    features = vectorizer.transform([resume_text])
    probabilities = model.predict_proba(features)[0]
    classes = model.classes_
    
    # Get sorted results by probability
    sorted_indices = np.argsort(probabilities)[::-1]
    predictions = []
    for idx in sorted_indices:
        predictions.append({
            "role": classes[idx],
            "confidence": float(probabilities[idx])
        })
    return predictions

if __name__ == "__main__":
    # Test generation and training
    train_classifier()
    
    # Test prediction
    sample_resume = "Skilled in Python, Machine Learning, NLP, SQL, Pandas, NumPy. Completed Masters degree with 3 years of experience in data analytics."
    res = predict_job_role(sample_resume)
    print("\nSample Prediction for resume text:")
    for r in res[:3]:
        print(f"Role: {r['role']} | Confidence: {r['confidence']:.2%}")
