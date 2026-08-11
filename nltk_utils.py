import numpy as np
import nltk

# Ensure the tokenizer data is available. Newer nltk versions ship the
# tokenizer under "punkt_tab" instead of "punkt" - try both so this works
# regardless of which nltk version is installed.
for pkg in ("punkt", "punkt_tab"):
    try:
        nltk.data.find(f"tokenizers/{pkg}")
    except LookupError:
        nltk.download(pkg, quiet=True)

from nltk.stem.porter import PorterStemmer

stemmer = PorterStemmer()

# Common English stopwords that add noise to a small bag-of-words
# vocabulary without carrying intent signal (e.g. "do", "you", "is").
# Deliberately keeps words like "not" and "no" since they can flip meaning.
STOPWORDS = {
    "a", "an", "the", "is", "are", "am", "was", "were", "be", "been", "being",
    "do", "does", "did", "doing", "have", "has", "had", "having",
    "i", "you", "he", "she", "it", "we", "they", "me", "him", "her", "us", "them",
    "my", "your", "his", "its", "our", "their",
    "this", "that", "these", "those",
    "to", "of", "in", "on", "at", "for", "with", "about", "as", "by", "from",
    "and", "or", "but", "if", "so", "than", "then",
    "can", "could", "will", "would", "should", "may", "might",
}


def tokenize(sentence):
    """Split a sentence into an array of words/tokens."""
    return nltk.word_tokenize(sentence)


def stem(word):
    """Reduce a word to its root form, e.g. 'organize', 'organizes' -> 'organ'."""
    return stemmer.stem(word.lower())


def preprocess(tokenized_sentence):
    """Stem every token and drop stopwords, keeping only signal-bearing words."""
    return [stem(w) for w in tokenized_sentence if w.lower() not in STOPWORDS]


def bag_of_words(tokenized_sentence, all_words):
    """
    Return a binary bag-of-words vector:
    1 for each word in all_words that's present in the (stemmed, stopword-free)
    sentence, 0 otherwise.
    """
    sentence_words = preprocess(tokenized_sentence)
    bag = np.zeros(len(all_words), dtype=np.float32)
    for idx, w in enumerate(all_words):
        if w in sentence_words:
            bag[idx] = 1.0
    return bag