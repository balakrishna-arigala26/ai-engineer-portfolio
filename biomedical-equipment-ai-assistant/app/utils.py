from hashlib import sha256

import fitz
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter


def process_pdf(file_bytes: bytes, filename: str) -> list[Document]:
    fingerprint = sha256(file_bytes).hexdigest()
    documents = []
    with fitz.open(stream=file_bytes, filetype="pdf") as pdf:
        for page in pdf:
            text = page.get_text("text").strip()
            if text:
                documents.append(Document(
                    page_content=text,
                    metadata={
                        "source": filename,
                        "page": page.get_label() or str(page.number + 1),
                        "pdf_page": page.number + 1,
                        "fingerprint": fingerprint,
                    },
                ))

    splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
    chunks = splitter.split_documents(documents)
    for index, chunk in enumerate(chunks):
        identity = f"{filename}:{fingerprint}:{index}"
        chunk.id = sha256(identity.encode()).hexdigest()
    return chunks
