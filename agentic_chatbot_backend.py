from langgraph.graph import StateGraph,START,END
from typing import TypedDict , Annotated
from langchain_core.messages import BaseMessage , HumanMessage
from langchain_openai import ChatOpenAI
from dotenv import load_dotenv
from langchain.agents import create_agent
from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph.message import add_messages


system_prompt = """
You are a helpful AI assistant.

IMPORTANT LANGUAGE RULE:
- You MUST respond only in English.
- Never respond in Dutch, Hindi, or any other language.
- Do not translate your answer into another language.
- Even if the question is ambiguous, explain it in English.
- Only use another language if the user explicitly requests it.

Explain programming concepts in simple English with examples.
"""
load_dotenv()
llm = ChatOpenAI(model='gpt-6-luna')

agent = create_agent(
    model = llm,
    system_prompt= system_prompt

)

class ChatState(TypedDict):
    messages : Annotated[list[BaseMessage], add_messages]

def chat_node(state : ChatState):
    messages = state['messages']

    response = agent.invoke(
        {'messages' : messages}
    )
    return {'messages': response['messages'][-1:]} 


checkpoint  = MemorySaver()

graph = StateGraph(ChatState)

#add nodes
graph.add_node('chat_node', chat_node)

#add edges
graph.add_edge(START, 'chat_node')
graph.add_edge('chat_node' , END)


chatbot = graph.compile(checkpointer=checkpoint)

