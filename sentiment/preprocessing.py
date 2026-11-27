import re

LABEL_MAPPING = {
    0: "Netral",
    1: "Positif",
    2: "Negatif",
}


def preprocess_text(text: str) -> str:
    """Clean and normalize Indonesian text before TF-IDF feature extraction."""
    if text is None:
        return ""
    cleaned = str(text).lower()
    cleaned = re.sub(r"http\S+|www\.\S+", " ", cleaned)
    cleaned = re.sub(r"@\w+|#\w+", " ", cleaned)
    cleaned = re.sub(r"[^a-z\s]", " ", cleaned)
    return " ".join(cleaned.split())
