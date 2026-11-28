
from langchain_community.vectorstores import FAISS


def create_vector_store(chunks, embedding_model):

    if not chunks:
        raise ValueError("No chunks available for indexing.")

    vector_store = FAISS.from_documents(
        documents=chunks,
        embedding=embedding_model
    )

    return vector_store


def save_vector_store(
    vector_store,
    path="vector_index"
):

    vector_store.save_local(path)

    print(f"Vector index saved at: {path}")
