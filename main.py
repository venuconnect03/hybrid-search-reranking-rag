from langchain_community.document_loaders import TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.retrievers import BM25Retriever
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma
from langchain_classic.retrievers import EnsembleRetriever
from sentence_transformers import CrossEncoder
from langchain_google_genai import ChatGoogleGenerativeAI
from dotenv import load_dotenv
import os

# 1. Load environment variables

load_dotenv()

if not os.getenv("GOOGLE_API_KEY"):
    raise ValueError(
        "GOOGLE_API_KEY is missing, Add it to your .env file."
    )

# 2. Load documents

loader = TextLoader("data/documents.txt", encoding="utf-8")
documents = loader.load()

# 3. Split documents into chunks

text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=250,
    chunk_overlap=30
)

chunks = text_splitter.split_documents(documents)

print(f"Loaded {len(documents)} documents")
print(f"Created {len(chunks)} chunks")

# 4. Create BM25 keyword retriever

bm25_retriever = BM25Retriever.from_documents(chunks)
bm25_retriever.k = 5

# 5. Create embedding model

embeddings = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)

# 6. Create vector store

vectorstore = Chroma.from_documents(
    documents=chunks,
    embedding=embeddings
)

# 7. Create semantic retriever

semantic_retriever = vectorstore.as_retriever(
    search_kwargs={"k": 5}
)

# 8. Create hybrid search

hybrid_retriever = EnsembleRetriever(
    retrievers=[bm25_retriever, semantic_retriever],
    weights=[0.5, 0.5]
)

# 9. Load the reranking model

reranker = CrossEncoder("cross-encoder/ms-marco-MiniLM-L-6-v2")

# 10. Initialize Gemini

llm = ChatGoogleGenerativeAI(
    model="gemini-3.5-flash-lite"
)

# 11. Get the users query

while True:

    query = input("Ask a question (type 'exit' to exit): ")
    if query.lower() == "exit":
        break

    # 12. Hybrid search

    retrieved_documents = hybrid_retriever.invoke(query)

    if not retrieved_documents:
        print("No relevant documents were retrieved")
        continue

    # 13. Reranking

    pairs = [
        [query, document.page_content]
        for document in retrieved_documents
    ]

    scores = reranker.predict(pairs)

    ranked_results = sorted(
        zip(retrieved_documents, scores),
        key=lambda item: item[1],
        reverse=True
    )

    # 14. Select the top 3 documents

    top_documents = [document for document, score in ranked_results[:3]]

    # 15. Prepare context

    context = "\n\n".join(
        document.page_content for document in top_documents
    )

    # 16. Generate the answer

    prompt = f"""
    Answer the question using only the context provided.
    If the answer is not available in the context, say so.
    
    Context:
    {context}
    
    Question:
    {query}
    
    Answer:
    """
    response = llm.invoke(prompt)

    print("\n--- Retrieved Document After Reranking ---")

    for i, (document, score) in enumerate(
        ranked_results[:3],
        start=1
    ):

        print(f"\nDocument {i} | Score: {score:.4f}")
        print(document.page_content)

    print("\n--- Final Answer ---")
    print(response.content)





