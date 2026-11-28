
import re
from pathlib import Path

from langchain_community.document_loaders import (
    TextLoader,
    PyPDFLoader,
    Docx2txtLoader
)


LOADERS = {
    ".txt": TextLoader,
    ".pdf": PyPDFLoader,
    ".docx": Docx2txtLoader
}


def load_documents(folder_path):

    documents = []
    folder = Path(folder_path)

    if not folder.is_dir():
        raise FileNotFoundError(folder_path)

    for file in sorted(folder.rglob("*")):

        if not file.is_file():
            continue

        extension = file.suffix.lower()

        if extension not in LOADERS:
            continue

        try:
            # Select appropriate document loader
            if extension == ".txt":
                loader = LOADERS[extension](
                    str(file),
                    encoding="utf-8"
                )
            else:
                loader = LOADERS[extension](str(file))

            loaded_docs = loader.load()

            # Extract patient ID from the entire file
            full_text = "\n".join(
                doc.page_content for doc in loaded_docs
            )

            patient_ids = set(
                re.findall(
                    r"Patient ID:\s*(P\d+)\b",
                    full_text.upper(),
                    re.IGNORECASE
                )
            )

            # Identify document type
            if "policies" in file.relative_to(folder).parts:
                patient_id = None
                document_type = "policy"

            elif len(patient_ids) == 1:
                patient_id = next(iter(patient_ids))
                document_type = "clinical_note"

            else:
                patient_id = None
                document_type = "unknown"

            # Process individual document pages
            for doc in loaded_docs:

                if not doc.page_content.strip():
                    continue

                # Source metadata
                doc.metadata["source"] = (
                    file.relative_to(folder).as_posix()
                )

                doc.metadata["file_type"] = extension

                # Healthcare-specific metadata
                doc.metadata["patient_id"] = patient_id
                doc.metadata["document_type"] = document_type

                documents.append(doc)

            print(f"Loaded: {file.name}")

        except Exception as e:
            print(f"Error loading {file.name}: {e}")

    if not documents:
        raise ValueError("No readable documents found.")

    return documents
