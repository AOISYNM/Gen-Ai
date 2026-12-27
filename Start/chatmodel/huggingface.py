from dotenv import load_dotenv
from langchain_huggingface import ChatHuggingFace, HuggingFaceEndpoint

load_dotenv()

llm = HuggingFaceEndpoint(
    repo_id="meta-models/Muse-Glimmer-1.5-30B",
    task="text-generation",
    max_new_tokens=100,
    temperature=0.7
)

model = ChatHuggingFace(llm=llm)

response = model.invoke("Who are you?")

print(response.content)

#wont work no money lmao 