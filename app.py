import os
import re
from nltk.stem import WordNetLemmatizer
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS

lemmatizer = WordNetLemmatizer()


# ==========================
# Load Documents
# ==========================
def load_documents(folder_path):
    documents = {}
    for filename in os.listdir(folder_path):
        if filename.endswith(".txt"):
            with open(os.path.join(folder_path, filename), "r", encoding="utf-8") as f:
                documents[filename] = f.read()
    return documents


# ==========================
# Tokenizer
# ==========================
def tokenize(text):
    return re.findall(r"\w+", text.lower())


# ==========================
# Stop Word Removal
# ==========================
def remove_stopwords(tokens):
    return [word for word in tokens if word not in ENGLISH_STOP_WORDS]


# ==========================
# Lemmatization
# ==========================
def lemmatize(tokens):
    return [lemmatizer.lemmatize(word) for word in tokens]


# ==========================
# Build Positional Inverted Index
# ==========================
def build_index(documents):
    index = {}
    for doc_id, text in documents.items():
        words = lemmatize(remove_stopwords(tokenize(text)))
        for position, word in enumerate(words):
            if word not in index:
                index[word] = {}
            if doc_id not in index[word]:
                index[word][doc_id] = []
            index[word][doc_id].append(position)
    return index


# ==========================
# Search Function
# ==========================
def search(query, index):
    query_words = lemmatize(remove_stopwords(tokenize(query)))
    results = set()
    for word in query_words:
        if word in index:
            results.update(index[word])
    return results


# ==========================
# Boolean Search
# ==========================
def boolean_search(query, index):

    tokens = query.split()

    result = None
    current_op = "OR"

    for token in tokens:

        upper_token = token.upper()

        if upper_token in ("AND", "OR", "NOT"):
            current_op = upper_token
            continue

        word = lemmatize(remove_stopwords(tokenize(token)))
        word = word[0] if word else None

        doc_set = set(index.get(word, {}).keys())

        if result is None:
            result = doc_set
        elif current_op == "AND":
            result = result & doc_set
        elif current_op == "OR":
            result = result | doc_set
        elif current_op == "NOT":
            result = result - doc_set

    return result if result is not None else set()


# ==========================
# Phrase Search
# ==========================
def phrase_search(phrase, index):

    words = lemmatize(remove_stopwords(tokenize(phrase)))

    if not words:
        return set()

    if words[0] not in index:
        return set()

    candidate_docs = set(index[words[0]].keys())
    for word in words[1:]:
        if word not in index:
            return set()
        candidate_docs &= set(index[word].keys())

    matching_docs = set()

    for doc_id in candidate_docs:

        positions_list = [index[word][doc_id] for word in words]

        for start_pos in positions_list[0]:
            if all((start_pos + i) in positions_list[i] for i in range(len(words))):
                matching_docs.add(doc_id)
                break

    return matching_docs