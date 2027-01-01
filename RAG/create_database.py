
import time
from dotenv import load_dotenv
from langchain_community.document_loaders import PyPDFLoader
from langchain_chroma import Chroma
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter

load_dotenv()

# 1. Load PDF
loader = PyPDFLoader("document loader/deeplearning.pdf")
docs = loader.load()

# 2. Split into chunks
splitter = RecursiveCharacterTextSplitter(
    chunk_size=1000,
    chunk_overlap=200
)
chunks = splitter.split_documents(docs)

# 3. Initialize embeddings
embedding_model = GoogleGenerativeAIEmbeddings(
    model="gemini-embedding-001",
    batch_size=25,
)

# 4. Connect to existing ChromaDB
vectorstore = Chroma(
    collection_name="langchain",
    embedding_function=embedding_model,
    persist_directory="chroma_db",
)

# 5. Automatically resume
START_INDEX = vectorstore._collection.count()

print(f"Total chunks: {len(chunks)}")
print(f"Already stored: {START_INDEX}")

if START_INDEX >= len(chunks):
    print("All chunks are already indexed!")
else:
    print(f"Remaining chunks: {len(chunks) - START_INDEX}")

    BATCH_SIZE = 50
    SLEEP_SECONDS = 35

    # 6. Add only remaining chunks
    for start in range(START_INDEX, len(chunks), BATCH_SIZE):
        batch = chunks[start:start + BATCH_SIZE]

        for attempt in range(5):
            try:
                vectorstore.add_documents(batch)

                print(
                    f"Indexed {min(start + BATCH_SIZE, len(chunks))}"
                    f"/{len(chunks)} chunks"
                )
                break

            except Exception as exc:
                msg = str(exc)

                if "429" in msg or "RESOURCE_EXHAUSTED" in msg:
                    wait = 20 * (attempt + 1)

                    print(
                        f"Rate limited. Waiting {wait}s "
                        f"({attempt + 1}/5)..."
                    )

                    if attempt == 4:
                        print("Daily quota may be exhausted. Stopping.")
                        raise

                    time.sleep(wait)
                else:
                    raise

        if start + BATCH_SIZE < len(chunks):
            time.sleep(SLEEP_SECONDS)

print("Indexing completed!")
print(f"Final ChromaDB count: {vectorstore._collection.count()}")
