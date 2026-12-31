import time
from dotenv import load_dotenv
from langchain_community.document_loaders import PyPDFLoader
from langchain_community.vectorstores import Chroma
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter

load_dotenv()

loader = PyPDFLoader("document loader/deeplearning.pdf")
docs = loader.load()

splitter = RecursiveCharacterTextSplitter(
    chunk_size=1000,
    chunk_overlap=200,
)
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

BATCH_SIZE = 50
SLEEP_SECONDS = 35  # keeps average pacing safely under 100 req/min

for start in range(0, len(chunks), BATCH_SIZE):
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
                print(f"Rate limited; sleeping {wait}s (attempt {attempt + 1}/5)...")
                time.sleep(wait)
            else:
                raise
    if start + BATCH_SIZE < len(chunks):
        time.sleep(SLEEP_SECONDS)