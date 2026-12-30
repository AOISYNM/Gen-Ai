from dotenv import load_dotenv

load_dotenv()
from langchain_community.document_loaders import TextLoader,PyPDFLoader
from langchain_core.prompts import ChatPromptTemplate

data = PyPDFLoader("document loader/GRU.pdf")

docs = data.load()


template =  ChatPromptTemplate.from_messages([
    ("system","You are a assistant that summarizes the content provided"),
    ("human", "{data}")
])



from langchain_groq import ChatGroq

model = ChatGroq(model = "openai/gpt-oss-120b")

prompt = template.format_messages(data=docs[0].page_content)

result = model.invoke(prompt)

print(result.content)
