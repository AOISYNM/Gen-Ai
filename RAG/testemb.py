
from dotenv import load_dotenv
from langchain_google_genai import GoogleGenerativeAIEmbeddings

load_dotenv()

# Initialize embedding model
embeddings = GoogleGenerativeAIEmbeddings(
    model="gemini-embedding-001"
)

# Test single text embedding
text = "Machine learning is a subset of artificial intelligence."

vector = embeddings.embed_query(text)

print("API connection successful!")
print("Embedding dimensions:", len(vector))
print("First 5 values:", vector[:5])
