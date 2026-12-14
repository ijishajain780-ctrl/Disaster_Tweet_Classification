
import re
import html
import nltk

from nltk.tokenize import word_tokenize
from nltk.corpus import stopwords
import os
import nltk

# Store NLTK resources inside the deployment folder
nltk_data_path = os.path.join(os.path.dirname(__file__), "nltk_data")

# Tell NLTK where to look for resources
nltk.data.path.insert(0, nltk_data_path)

# Download resources if they are not already available
resources = {
    "corpora/stopwords": "stopwords",
    "tokenizers/punkt": "punkt",
    "tokenizers/punkt_tab": "punkt_tab"
}

for resource_path, package_name in resources.items():
    try:
        nltk.data.find(resource_path)
    except LookupError:
        success = nltk.download(package_name, download_dir=nltk_data_path, quiet=True)
        if not success:
            raise RuntimeError(f"Could not download NLTK resource: {package_name}")

# Load English stopwords
stop_words = set(stopwords.words('english'))

# Preserve negation words
stop_words = stop_words - {'no', 'not', 'nor'}

# Add custom stopwords
custom_stopwords = {'amp', 'via', 'im'}
stop_words = stop_words.union(custom_stopwords)


def preprocess_tweet(text):

    # Convert to lowercase
    text = str(text).lower()

    # Decode HTML entities
    text = html.unescape(text)

    # Expand contractions
    contractions = {
        "don't": "do not",
        "doesn't": "does not",
        "didn't": "did not",
        "can't": "cannot",
        "couldn't": "could not",
        "wouldn't": "would not",
        "shouldn't": "should not",
        "isn't": "is not",
        "aren't": "are not",
        "wasn't": "was not",
        "weren't": "were not",
        "haven't": "have not",
        "hasn't": "has not",
        "hadn't": "had not",
        "won't": "will not",
        "mustn't": "must not"
    }

    for contraction, expanded in contractions.items():
        text = text.replace(contraction, expanded)

    # Remove URLs
    text = re.sub(r'http\S+|www\S+', '', text)

    # Remove HTML tags
    text = re.sub(r'<.*?>', '', text)

    # Remove mentions
    text = re.sub(r'@\w+', '', text)

    # Remove hashtag symbol but retain the word
    text = re.sub(r'#', '', text)

    # Handle punctuation
    text = re.sub(r'(?<!\d)\.(?!\d)', ' ', text)

    # Remove special characters
    text = re.sub(r'[^a-z0-9.\s]', ' ', text)

    # Remove extra spaces
    text = re.sub(r'\s+', ' ', text).strip()

    # Tokenization
    tokens = word_tokenize(text)

    # Remove stopwords
    tokens_cleaned = [
        word for word in tokens
        if word not in stop_words
    ]

    return ' '.join(tokens_cleaned)


def preprocess_batch(texts):
    return [preprocess_tweet(text) for text in texts]
