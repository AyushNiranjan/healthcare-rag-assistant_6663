
from langchain_text_splitters import RecursiveCharacterTextSplitter


def chunk_documents(
    documents,
    chunk_size=500,
    chunk_overlap=100
):

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=["\n\n", "\n", ". ", " ", ""],
        add_start_index=True
    )

    chunks = splitter.split_documents(documents)

    for chunk in chunks:

        source = chunk.metadata["source"]
        page = chunk.metadata.get("page", 0)
        start = chunk.metadata["start_index"]

        chunk.metadata["chunk_id"] = (
            f"{source}:p{page}:s{start}"
        )

    return chunks
