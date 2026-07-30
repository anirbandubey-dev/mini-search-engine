\# Mini Search Engine



A search engine built from scratch in Python — inverted indexing, TF-IDF ranking, cosine similarity, Boolean search, and phrase search — with both a CLI and a Streamlit web interface.



\## Features



\- \*\*Document loading\*\* — reads `.txt` files from a folder

\- \*\*Text preprocessing\*\* — regex tokenization, stop word removal (scikit-learn's built-in list), lemmatization (NLTK WordNetLemmatizer)

\- \*\*Positional inverted index\*\* — maps each word to the documents and word positions where it occurs

\- \*\*Boolean search\*\* — AND / OR / NOT using Python set operations

\- \*\*Phrase search\*\* — exact word-sequence matching using the positional index

\- \*\*TF-IDF ranking\*\* — scikit-learn's `TfidfVectorizer` with a custom tokenizer to keep preprocessing consistent between indexing and ranking

\- \*\*Cosine similarity\*\* — ranks documents by similarity to the query rather than raw dot product, so ranking isn't biased by document length

\- \*\*Two interfaces\*\* — a terminal CLI (`cli.py`) and a Streamlit web app (`ui/streamlit\_app.py`)



\## How it works



\## Running it



\*\*CLI:\*\*



\*\*Web UI:\*\*



\### Query syntax (CLI)



\- Plain keyword: `machine learning`

\- Boolean: `machine AND learning`, `machine OR world`, `machine NOT artificial`

\- Phrase (exact word order): `"machine learning"`



\### Query syntax (Web UI)



\- Type your query, and check "Exact phrase search" to enable phrase mode instead of using quotes (chosen for clarity over CLI-style syntax)



\## Design decisions and known limitations



\- \*\*Stop words and lemmatization are shared between indexing and ranking\*\* via a custom tokenizer passed into `TfidfVectorizer`, to avoid the index and the ranker disagreeing about what counts as a matching word.

\- \*\*Lemmatization defaults to noun-based reduction\*\* (NLTK's WordNetLemmatizer default). Verb forms like "studying" or "testing" are not reduced to their root form ("study", "test") without POS tagging, which was deliberately deferred rather than added prematurely.

\- \*\*Phrase search operates on the normalized token stream\*\*, after stop word removal — not on raw text. This means word adjacency is measured after stop words and punctuation are stripped, so in rare cases two words from different sentences can appear "adjacent" if the words between them were removed. A more robust version would track sentence boundaries or punctuation-aware positions.

\- \*\*TF-IDF ranking is computed only across documents that pass Boolean/Phrase search\*\*, not the full corpus — meaning IDF weighting is relative to the matched subset, not the entire collection.



\## Possible future work



\- POS-aware lemmatization using `nltk.pos\_tag`

\- Sentence-boundary-aware phrase search

\- PDF document support

\- Search statistics and history

\- Modular `search/` package restructuring



\## Tech stack



Python · scikit-learn (`TfidfVectorizer`, `cosine\_similarity`, `ENGLISH\_STOP\_WORDS`) · NLTK (`WordNetLemmatizer`) · Streamlit



