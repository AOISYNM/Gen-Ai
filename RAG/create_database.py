import time
from dotenv import load_dotenv
from langchain_community.document_loaders import PyPDFLoader
from langchain_chroma import Chroma  # or keep langchain_community if not installed yet
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter

load_dotenv()

loader = PyPDFLoader("document loader/deeplearning.pdf")
docs = loader.load()

splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
chunks = splitter.split_documents(docs)

embedding_model = GoogleGenerativeAIEmbeddings(
    model="gemini-embedding-001",
    batch_size=25,
)

vectorstore = Chroma(
    collection_name="langchain",
    embedding_function=embedding_model,
    persist_directory="chroma_db",
)

print(f"Already stored in Chroma: {vectorstore._collection.count()} chunks")

START_INDEX = 800  # pick up right after the last indexed batch
BATCH_SIZE = 50
SLEEP_SECONDS = 35

for start in range(START_INDEX, len(chunks), BATCH_SIZE):
    batch = chunks[start : start + BATCH_SIZE]
    for attempt in range(5):
        try:
            vectorstore.add_documents(batch)
            print(f"Indexed {min(start + BATCH_SIZE, len(chunks))}/{len(chunks)} chunks")
            break
        except Exception as exc:
            msg = str(exc)
            if "429" in msg or "RESOURCE_EXHAUSTED" in msg:
                wait = 20 * (attempt + 1)
                print(f"Rate limited at {start}; sleeping {wait}s ({attempt + 1}/5)...")
                if attempt == 4:
                    print("Still hitting 429 — likely daily quota. Stopping so you don't skip chunks.")
                    raise
                time.sleep(wait)
            else:
                raise
    if start + BATCH_SIZE < len(chunks):
        time.sleep(SLEEP_SECONDS)