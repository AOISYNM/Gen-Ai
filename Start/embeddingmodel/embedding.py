from langchain_huggingface import HuggingFaceEmbeddings

embeddings = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2",
    cache_folder="D:/Python/GenAi/models"
)

texts = ["Hello, how are you?", "I am fine, thank you!", "What about you?"]

vector = embeddings.embed_documents(texts)

print(vector)
print(len(vector))