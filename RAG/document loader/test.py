from langchain_community.document_loaders import TextLoader

data = TextLoader("document loader/notes.txt", encoding="utf-8")

docs = data.load()

print(docs)