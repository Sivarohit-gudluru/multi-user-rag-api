from langchain_community.vectorstores import FAISS
from langchain_huggingface import HuggingFaceEmbeddings

embeddings = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)

db = FAISS.load_local(
    "vector_index",
    embeddings,
    allow_dangerous_deserialization=True
)

def retrieve_chunks(query: str, k: int = 2):
    results = db.similarity_search(query, k=k)

    chunks = []
    for i, doc in enumerate(results):
        chunks.append({
            "chunk_id": i + 1,
            "content": doc.page_content,
            "preview": doc.page_content[:200]
        })

    return chunks