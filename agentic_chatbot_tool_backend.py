from langgraph.graph import StateGraph,START,END
from typing import TypedDict , Annotated
from langchain_core.messages import BaseMessage , HumanMessage
from langchain_openai import ChatOpenAI
from dotenv import load_dotenv
from langchain.agents import create_agent
from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.graph.message import add_messages
from langgraph.types import TracePolicy
import sqlite3

from langgraph.prebuilt import ToolNode, tools_condition
from langchain_tavily import TavilySearch
from langchain_core.tools import tool

import requests
import os
import math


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
llm = ChatOpenAI(
    model="gpt-6-luna",
    streaming=True,
    reasoning_effort="none"
)


search_tool = TavilySearch(
    max_results = 5,
    topic = "general",
    search_depth= "advanced"
)


@tool
def calculator(expression: str) -> str:
    """
    Useful for simple math calculations.
    Input should be a valid math expression.
    Examples: 2+2, math.sqrt(16), 10*5
    """

    try:
        allowed = {
            "math": math,
            "abs": abs,
            "round": round,
            "min": min,
            "max": max,
            "sum": sum
        }

        result = eval(
            expression,
            {"__builtins__": {}},
            allowed
        )

        return str(result)

    except Exception as e:
        return f"Calculation error: {str(e)}"





# agent = create_agent(
#     model = llm,
#     system_prompt= system_prompt

# )


tools = [search_tool,calculator]
llm_with_tools = llm.bind_tools(tools)

class ChatState(TypedDict):
    messages : Annotated[list[BaseMessage], add_messages]

def chat_node(state : ChatState):
    messages = state['messages']

    response = llm_with_tools.invoke(messages)
    return {'messages': [response]} 

tool_node = ToolNode(tools)

conn = sqlite3.connect(database="chatbot.db",check_same_thread=False)
checkpoint  = SqliteSaver(conn)

graph = StateGraph(ChatState)

#add nodes
graph.add_node('chat_node', chat_node)
graph.add_node('tools',tool_node)

#add edges
graph.add_edge(START, 'chat_node')
graph.add_conditional_edges("chat_node",tools_condition)
graph.add_edge('tools', 'chat_node')


chatbot = graph.compile(checkpointer=checkpoint)


def get_all_threads():
    all_threads = set()

    for ckpt in checkpoint.list(None):
        all_threads.add(ckpt.config['configurable']['thread_id'])

    return list(all_threads)



