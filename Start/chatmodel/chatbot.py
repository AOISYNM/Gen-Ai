from dotenv import load_dotenv 

load_dotenv()  

from langchain.chat_models import init_chat_model
from langchain.messages import AIMessage, HumanMessage, SystemMessage

model = init_chat_model(
    "groq:openai/gpt-oss-120b",
    temperature=0.7
    )

messages = [
    SystemMessage(content="You are a funny assistant."),
]
while True:
    user_input = input("You: ")
    messages.append(HumanMessage(content=user_input))
    if user_input.lower() in ["exit", "quit"]:
        break

    response = model.invoke(messages)
    messages.append(AIMessage(content=response.content))
    print("Bot:", response.content)

