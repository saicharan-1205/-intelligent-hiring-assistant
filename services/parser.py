import os
import re
from pypdf import PdfReader

def extract_text_from_pdf(pdf_path: str) -> str:
    """Extracts text from a PDF file using pypdf."""
    try:
        reader = PdfReader(pdf_path)
        text = ""
        for page in reader.pages:
            page_text = page.extract_text()
            if page_text:
                text += page_text + "\n"
        return text.strip()
    except Exception as e:
        print(f"Error reading PDF {pdf_path}: {e}")
        return ""

def extract_text_from_txt(txt_path: str) -> str:
    """Extracts text from a plain text file."""
    try:
        with open(txt_path, "r", encoding="utf-8", errors="ignore") as f:
            return f.read().strip()
    except Exception as e:
        print(f"Error reading TXT {txt_path}: {e}")
        return ""

def parse_resume(file_path: str) -> str:
    """Parses a resume file and extracts its text contents based on file extension."""
    ext = os.path.splitext(file_path)[1].lower()
    if ext == ".pdf":
        return extract_text_from_pdf(file_path)
    elif ext in [".txt", ".md"]:
        return extract_text_from_txt(file_path)
    else:
        raise ValueError(f"Unsupported file extension: {ext}. Please upload a PDF or TXT resume.")

def clean_text(text: str) -> str:
    """Cleans extracted text by removing extra whitespaces, special chars, etc."""
    # Remove URL links
    text = re.sub(r'http\S+\s*', ' ', text)
    # Remove RTF/HTML-like tags
    text = re.sub(r'<[^>]*>', ' ', text)
    # Remove email addresses
    text = re.sub(r'\S+@\S+', ' ', text)
    # Remove phone numbers (simple pattern)
    text = re.sub(r'\+?\d[\d -]{8,12}\d', ' ', text)
    # Replace multiple spaces with a single space
    text = re.sub(r'\s+', ' ', text)
    # Remove non-ascii characters (optional, but keep printable ones)
    text = re.sub(r'[^\x00-\x7F]+', ' ', text)
    return text.strip()

if __name__ == "__main__":
    # Quick sanity test
    test_text = "Hello! My name is John Doe. Contact me at john.doe@email.com or visit https://johndoe.com. Phone: +1 123 456 7890."
    print("Original Text:\n", test_text)
    print("\nCleaned Text:\n", clean_text(test_text))
