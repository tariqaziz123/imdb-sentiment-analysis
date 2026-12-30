
import re
from nltk.corpus import stopwords

# Load English stopwords
stop_words = set(stopwords.words("english"))

# Preserve words that affect sentiment
stop_words -= {"not", "no", "nor", "never"}


def cleanText(text):
    # Convert text into lowercase
    text = str(text).lower()

    # Remove HTML tags
    text = re.sub(r"<.*?>", " ", text)

    # Remove punctuation and special characters
    text = re.sub(r"[^a-zA-Z\s]", " ", text)

    # Tokenization
    words = text.split()

    # Remove stopwords
    words = [word for word in words if word not in stop_words]

    # Join words
    text = " ".join(words)

    return text
