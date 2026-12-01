from langchain_community.document_loaders import TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.retrievers import BM25Retriever
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma
from langchain_classic.retrievers import EnsembleRetriever


# 1. Load documents

loader =  TextLoader("data/documents.txt", encoding="utf-8")
documents = loader.load()


# 2. Split document into small chunks

text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=350,
    chunk_overlap=30
)

documents = text_splitter.split_documents(documents)

# 3. Create the keyword retriever

bm25_retriever = BM25Retriever.from_documents(documents)

bm25_retriever.k = 4

# 4. Create the embedding model

embeddings = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)

# 5. Create a vector database

vectorstore = Chroma.from_documents(
    documents=documents,
    embedding=embeddings
)

# 6. Create the semantic retriever

semantic_retriever = vectorstore.as_retriever(
    search_kwargs={"k": 4}
)

# 7. Combine both retrievers

hybrid_retriever = EnsembleRetriever(
    retrievers=[bm25_retriever, semantic_retriever],
    weights=[0.5, 0.5]
)

# 8. Get the user's query
while True:
    query = input("Ask a question: ")

    if query.lower() == "exit":
        break

    # 9. Perform hybrid search

    results = hybrid_retriever.invoke(query)[:4]

    # 10. Display the retrieved documents

    print("\n--- Hybrid Search Results ---\n")

    for i, document in enumerate(results, start=1):
        print(f"\nDocument {i}: ")
        print(document.page_content)