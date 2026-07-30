from app import load_documents, build_index, boolean_search, phrase_search
from rank import rank_documents


def main():

    docs = load_documents("documents")
    index = build_index(docs)

    print("\nINVERTED INDEX:\n")
    print(index)

    while True:

        query = input("\nSearch Query (or 'exit' to quit): ")

        if query.lower() == "exit":
            break

        if query.startswith('"') and query.endswith('"'):
            phrase = query[1:-1]
            results = phrase_search(phrase, index)
        else:
            results = boolean_search(query, index)

        print("\nMatching Documents:\n")

        if results:
            for doc in results:
                print(f"Document: {doc}")
                print("Content:")
                print(docs[doc])
                print("-" * 50)
        else:
            print("No matching documents found.")

        print("\nTF-IDF Ranking:\n")

        query_for_ranking = query[1:-1] if query.startswith('"') and query.endswith('"') else query
        ranked_docs = rank_documents(query_for_ranking, docs, results)

        found = False

        for doc, score in ranked_docs:
            if score > 0:
                found = True
                print(f"{doc} ---> Score: {score:.4f}")

        if not found:
            print("No ranked results found.")


if __name__ == "__main__":
    main()