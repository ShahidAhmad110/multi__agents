from typing import TypedDict, Annotated
import operator
import os
# import psycopg
from langgraph.graph import StateGraph, START, END
# from langgraph.checkpoint.postgres import PostgresSaver
from langchain_core.messages import AnyMessage, HumanMessage, SystemMessage, AIMessage
from langchain_groq import ChatGroq
from dotenv import load_dotenv

load_dotenv()

from flight_tools import search_flights
from tavily_tools import tavily_search

llm = ChatGroq(model="llama-3.3-70b-versatile",api_key=os.getenv("GROQ_API_KEY"))
# DATABASE_URL = os.getenv("DATABASE_URL")


class TravelState(TypedDict):
    message: Annotated[list[AnyMessage], operator.add]
    user_query: str
    flights_result: str
    hotel_result: str
    itinerary: str


def flight_agent(state: TravelState):
    query = state['user_query']
    flight_data = search_flights(query)
    return {
        'flight_result': flight_data,
        'message': [AIMessage(content=f"Flight Result Fetched")]
    }


def hotel_agent(state: TravelState):
    query = f"best hotel for{state['user_query']}"
    hotel_result = tavily_search(query)
    return {
        'hotel_result': hotel_result,
        'message': [AIMessage(content=f"Hotel Infromation Fetched")]
    }


def itinerary_agent(state: TravelState):
    prompt = f"""
    create a travel itinerarty 
    user_query:
    {state['user_query']}

    flight_result:
    {state['flights_result']}

    hotel_result:
    {state['hotel_result']}

    """

    responce = llm.invoke([
        SystemMessage(
            content="you are a  expert Travel planner"),
        HumanMessage(content=prompt)
    ])

    return {
        'itinerary': responce.content,
        'message': [responce]
    }


def final_agent(state: TravelState):
    final_prompt = f"""
    Generate final travel responce.

    Flight:
    {state['flights_result']}

    Hotel:
    {state['hotel_result']}

    Itinerary:
    {state['itinerary']}

    """

    responce = llm.invoke([
        HumanMessage(content=final_prompt)
    ])

    return {
        'message': [responce]
    }


graph = StateGraph(TravelState)

graph.add_node("flight_agent", flight_agent)
graph.add_node("hotel_agent", hotel_agent)
graph.add_node("itinerary_agent", itinerary_agent)
graph.add_node("final_agent", final_agent)

graph.add_edge(START, "flight_agent")
graph.add_edge("flight_agent", "hotel_agent")
graph.add_edge("hotel_agent", "itinerary_agent")
graph.add_edge("itinerary_agent", "final_agent")
graph.add_edge("final_agent", END)

# _conn = psycopg.connect("DATABASE_URL")
# checkpointer = PostgresSaver()
# checkpointer.setup()

# ************* testing all keys *************
# key1 = os.getenv("GROQ_API_KEY")
# key2 = os.getenv("AVIATIONSTACK_API_KEY")
# key3 = os.getenv("TAVILY_API_KEY")
#
# print(key1)
# print(key2)
# print(key3)


app = graph.compile()


if __name__ == "__main__":

    config = {
        "configurable": {
            "thread_id": "user_shahid"
        }
    }

    user_input = input("Enter Travel Request: ")

    result = app.invoke({
        'message': [
            HumanMessage(content=user_input)
        ],
        'user_query': user_input,
        'flights_result': "",
        'hotel_resull': "",
        'itinerary': ""
    },
        config=config
    )

    for mes in result['message']:
        print(mes.content)

# ******** prompt for testing ***************
# I want to travel from Pakistan to Japan for 7 days. My budget is 200,000 PKR.
# Find affordable flights, budget-friendly hotels, and create a complete day-by-day travel itinerary.
# Include famous tourist attractions, transportation options, and estimated expenses.