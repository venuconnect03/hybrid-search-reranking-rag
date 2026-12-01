from langchain_community.document_loaders import TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.retrievers import BM25Retriever
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma
from langchain_classic.retrievers import EnsembleRetriever
from sentence_transformers import CrossEncoder

# 1. Load documents

loader = TextLoader("data/documents.txt", encoding="utf-8")
documents = loader.load()

# 2. Split documents into chunks

text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=300,
    chunk_overlap=30
)

chunks = text_splitter.split_documents(documents)

# 3. Create the BM25 keyword retriever

bm25_retriever = BM25Retriever.from_documents(chunks)
bm25_retriever.k = 5

# 4. Create the Embedding model

embeddings = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)

# 5. Create the vector store

vectorstore = Chroma.from_documents(
    documents=chunks,
    embedding=embeddings
)

# 6. Create the semantic retriever

semantic_retriever = vectorstore.as_retriever(
    search_kwargs={"k": 5}
)

# 7. Combine keyword and semantic retriever

hybrid_retriever = EnsembleRetriever(
    retrievers=[
        bm25_retriever,
        semantic_retriever
    ],
    weights=[0.5, 0.5]
)

# 8. Get the users query

while True:

    query = input("Ask a question (type exit to stop): ")

    if query.lower() == "exit":
        break

    # 9. Retrieve documents using hybrid search

    retrieved_documents = hybrid_retriever.invoke(query)

    print("\n--- Documents Before Reranking ---")

    for i, document in enumerate(retrieved_documents, start=1):
        print(f"{i}, {document.page_content}")

    # 10. Load the Cross-Encoder model

    reranker = CrossEncoder("cross-encoder/ms-marco-MiniLM-L-6-v2")

    # 11. Calculate relevance scores

    pairs = [
        [query, document.page_content]
        for document in retrieved_documents
    ]

    scores = reranker.predict(pairs)

    # 12. Sort documents by relevance scores

    ranked_results = sorted(
        zip(retrieved_documents, scores),
        key=lambda item: item[1],
        reverse=True
    )

    # 13. Display the top 3 results

    print("\n--- Documents After Reranking ---")

    for i, (document, score) in enumerate(
        ranked_results[:3],
        start=1
    ):
        print(f"\nRank: {i}")
        print(f"Relevance score: {score:.4f}")
        print(document.page_content)

