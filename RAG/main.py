from dotenv import load_dotenv

load_dotenv()
from langchain_community.document_loaders import TextLoader
from langchain_core.prompts import ChatPromptTemplate

data = TextLoader("document loader/notes.txt", encoding="utf-8")


ChatPromptTemplate.from_messages([
    ("system"),
    ("human")
])



from langchain_groq import ChatGroq

model = ChatGroq(model = "groq/llama2-13b-chat")

