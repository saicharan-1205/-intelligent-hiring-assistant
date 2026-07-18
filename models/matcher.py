import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

class ResumeMatcher:
    def __init__(self, use_deep_learning=False):
        self.use_deep_learning = use_deep_learning
        self.model = None
        if self.use_deep_learning:
            try:
                print("Attempting to load sentence-transformers model...")
                from sentence_transformers import SentenceTransformer
                # Use a tiny, extremely fast and lightweight transformer (approx 80MB)
                self.model = SentenceTransformer("all-MiniLM-L6-v2")
                print("Successfully loaded SentenceTransformer 'all-MiniLM-L6-v2'.")
            except Exception as e:
                print(f"Could not load sentence-transformers due to: {e}.")
                print("Falling back to local TF-IDF vectorizer for semantic matching.")
                self.use_deep_learning = False

    def compute_similarity(self, resume_text: str, job_description: str) -> float:
        """Computes the similarity score between a resume and job description.
        Returns a scaled fit percentage between 0.0 and 1.0.
        """
        if not resume_text.strip() or not job_description.strip():
            return 0.0

        raw_score = 0.0
        is_dl = False

        if self.use_deep_learning and self.model is not None:
            try:
                # Compute embeddings using Sentence Transformer
                embeddings = self.model.encode([resume_text, job_description])
                # Calculate cosine similarity
                raw_score = float(cosine_similarity([embeddings[0]], [embeddings[1]])[0][0])
                is_dl = True
            except Exception as ex:
                print(f"SentenceTransformer similarity error: {ex}. Falling back to TF-IDF.")
                is_dl = False

        if not is_dl:
            # TF-IDF Cosine Similarity Fallback
            try:
                vectorizer = TfidfVectorizer(stop_words='english')
                tfidf = vectorizer.fit_transform([resume_text, job_description])
                raw_score = float(cosine_similarity(tfidf[0:1], tfidf[1:2])[0][0])
            except Exception as ex_tfidf:
                print(f"TF-IDF similarity calculation failed: {ex_tfidf}")
                raw_score = 0.0

        return self._scale_score(raw_score, is_dl)

    def _scale_score(self, raw_score: float, is_dl: bool) -> float:
        """Scales raw mathematical cosine similarities into standard human-interpretable HR fit scores."""
        if raw_score <= 0.0:
            return 0.0
            
        if is_dl:
            # Deep Learning Embeddings scale
            # Map raw range [0.15, 0.85] to [0.40, 0.98]
            if raw_score <= 0.15:
                return float(raw_score * (0.40 / 0.15))
            else:
                scaled = 0.40 + (raw_score - 0.15) * (0.58 / 0.70)
                return float(min(0.99, scaled))
        else:
            # TF-IDF overlap scale
            # Map raw range [0.05, 0.50] to [0.35, 0.98]
            if raw_score <= 0.05:
                return float(raw_score * (0.35 / 0.05))
            else:
                scaled = 0.35 + (raw_score - 0.05) * (0.63 / 0.45)
                return float(min(0.99, scaled))

    def get_matching_keywords(self, resume_text: str, job_description: str):
        """Identifies matching skills/keywords present in both the resume and the job description."""
        # Simple tokenization & keyword extraction
        import re
        words_job = set(re.findall(r'\b\w{3,}\b', job_description.lower()))
        words_resume = set(re.findall(r'\b\w{3,}\b', resume_text.lower()))
        
        # Common English stop words to exclude
        stopwords = {
            'and', 'the', 'for', 'with', 'from', 'that', 'this', 'you', 'your', 'about',
            'will', 'have', 'has', 'are', 'was', 'were', 'been', 'can', 'could', 'should',
            'would', 'their', 'them', 'they', 'our', 'development', 'management', 'experience',
            'working', 'strong', 'skills', 'ability', 'knowledge', 'years', 'using', 'used'
        }
        
        keywords_job = words_job - stopwords
        matching = keywords_job.intersection(words_resume)
        missing = keywords_job - words_resume
        
        return {
            "matched_keywords": sorted(list(matching)),
            "missing_keywords": sorted(list(missing))
        }

if __name__ == "__main__":
    # Test Matcher
    matcher = ResumeMatcher()
    
    resume = "Experienced Software Engineer. Proficient in Python, Java, Docker, Kubernetes, and AWS. Strong problem solver with 5 years experience."
    job = "Looking for a Software Engineer with solid experience in Python, AWS cloud technologies, Docker containerization, and Git. SQL knowledge is a plus."
    
    score = matcher.compute_similarity(resume, job)
    keywords = matcher.get_matching_keywords(resume, job)
    
    print(f"\nSimilarity Score: {score:.2%}")
    print(f"Matched Keywords: {keywords['matched_keywords']}")
    print(f"Missing Keywords: {keywords['missing_keywords']}")
