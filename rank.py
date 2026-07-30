from sklearn.feature_extraction.text import TfidfVectorizer, ENGLISH_STOP_WORDS
from nltk.stem import WordNetLemmatizer
from sklearn.metrics.pairwise import cosine_similarity

import re

lemmatizer = WordNetLemmatizer()


def custom_tokenize(text):
    tokens = re.findall(r"\w+", text.lower())
    tokens = [word for word in tokens if word not in ENGLISH_STOP_WORDS]
    return [lemmatizer.lemmatize(token) for token in tokens]


def rank_documents(query, documents, matched_docs=None):
    if matched_docs is not None:
        documents = {
            name: documents[name]
            for name in matched_docs
            if name in documents
        }

    if not documents:
        return []

    vectorizer = TfidfVectorizer(tokenizer=custom_tokenize, token_pattern=None)

    doc_names = list(documents.keys())
    doc_texts = list(documents.values())

    tfidf_matrix = vectorizer.fit_transform(doc_texts)
    query_vector = vectorizer.transform([query])
    scores = cosine_similarity(tfidf_matrix, query_vector).flatten()

    ranked = list(zip(doc_names, scores))
    return sorted(ranked, key=lambda item: item[1], reverse=True)
