from langgraph.checkpoint.memory import InMemorySaver
from langchain_google_genai import ChatGoogleGenerativeAI
from dotenv import load_dotenv
import os
from typing import Annotated
from typing_extensions import TypedDict
from langgraph.graph import StateGraph, START, END
from langgraph.graph.message import add_messages
import uuid


load_dotenv()

checkpointer = InMemorySaver()

llm = ChatGoogleGenerativeAI(
    model="gemini-2.5-flash",  # or "gemini-pro-vision" for multimodal
    temperature=0.0,
    api_key = os.getenv("GEMINI_API_KEY")
)

class State(TypedDict):
    messages: Annotated[list, add_messages]

def chatbot(state: State):
    return {"messages": [llm.invoke(state["messages"])]}

graph_builder = StateGraph(State)
graph_builder.add_node("chatbot", chatbot)
graph_builder.add_edge(START, "chatbot")
graph_builder.add_edge("chatbot", END)
graph = graph_builder.compile(checkpointer= checkpointer)


def stream_graph_updates(thread_id: str, user_input: str):
    for event in graph.stream({"messages": [{"role": "user", "content": user_input}]}, config={"configurable": {"thread_id": thread_id}}):
        for value in event.values():
            print("Assistant:", value["messages"][-1].content)

# Create a thread ID for this conversation session
thread_id = str(uuid.uuid4())
print(f"Starting new conversation with thread ID: {thread_id}")

while True:
    try:
        user_input = input("User: ")
        if user_input.lower() in ["quit", "exit", "q"]:
            print("Goodbye!")
            break
        stream_graph_updates(thread_id, user_input)
    except Exception as e:
        print(f"An error occurred: {e}")
        # fallback if input() is not available
        user_input = "What do you know about LangGraph?"
        print("User: " + user_input)
        stream_graph_updates(thread_id, user_input)
        break