from dotenv import load_dotenv
load_dotenv()

from langchain_community.document_loaders import TextLoader,PyPDFLoader
from langchain_core.prompts import ChatPromptTemplate
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import Chroma
from langchain_google_genai import GoogleGenerativeAIEmbeddings

data = PyPDFLoader("document loader/deeplearning.pdf")
docs = data.load()

splitter = RecursiveCharacterTextSplitter(
    chunk_size=1000,
    chunk_overlap=200
    )

chunks = splitter.split_documents(docs)


template =  ChatPromptTemplate.from_messages([
    ("system","You are a assistant that summarizes the content provided"),
    ("human", "{data}")
])



from langchain_groq import ChatGroq

model = ChatGroq(model = "openai/gpt-oss-120b")

prompt = template.format_messages(data=docs[0].page_content)

result = model.invoke(prompt)

print(result.content)
