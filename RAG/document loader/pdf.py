from langchain_community.document_loaders import PyPDFLoader

data = PyPDFLoader("document loader/GRU.pdf")

docs = data.load()

from langchain_text_splitters import TokenTextSplitter

splitter = TokenTextSplitter(
    chunk_size=1000,
    chunk_overlap=10
    )

split_docs = splitter.split_documents(docs)

print(f"Number of chunks: {len(split_docs)}")