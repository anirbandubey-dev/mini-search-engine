import sys
import os

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import streamlit as st
from app import load_documents, build_index, boolean_search, phrase_search
from rank import rank_documents


st.set_page_config(page_title="Mini Search Engine", layout="centered")

st.title("🔍 Mini Search Engine")
st.caption("TF-IDF ranking · Cosine similarity · Boolean & Phrase search")


@st.cache_resource
def get_index():
    docs = load_documents("documents")
    index = build_index(docs)
    return docs, index


docs, index = get_index()

query = st.text_input(
    "Enter your search query",
    placeholder="e.g. machine AND learning"
)

phrase_mode = st.checkbox("Exact phrase search (word order matters)")

if query:

    if phrase_mode:
        results = phrase_search(query, index)
        query_for_ranking = query
    else:
        results = boolean_search(query, index)
        query_for_ranking = query

    st.subheader("Matching Documents")

    if results:
        for doc in results:
            with st.expander(doc):
                st.write(docs[doc])
    else:
        st.info("No matching documents found.")

    st.subheader("TF-IDF Ranking")

    ranked_docs = rank_documents(query_for_ranking, docs, results)

    found = False
    for doc, score in ranked_docs:
        if score > 0:
            found = True
            st.write(f"**{doc}** — Score: `{score:.4f}`")

    if not found:
        st.info("No ranked results found.")