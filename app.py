import streamlit as st
from langchain_core.tools import tool
from langchain_tavily import TavilySearch
from langchain_google_genai import ChatGoogleGenerativeAI
from langgraph.prebuilt import create_react_agent

import os
from dotenv import load_dotenv

load_dotenv()

API_KEY_TAVILY = os.getenv("TAVILY_API_KEY")
API_KEY_GEMINI = os.getenv("GEMINI_API_KEY")

def extract_final_answer(text):
    """Extract final answer safely from dict, list, or string."""
    if isinstance(text, dict):
        for key in ["final_answer", "output", "answer", "response"]:
            if key in text:
                return str(text[key])
        return str(text)

    if text is None:
        return ""

    if not isinstance(text, str):
        return str(text)

    return text.strip()


@tool
def web_search(query: str):
    """Real world web search using Tavily"""
    search_tool = TavilySearch(
        max_results=10,
        api_key=API_KEY_TAVILY
    )
    response = search_tool.invoke({"query": query})

    content = ""
    for item in response.get("results", []):
        content += item.get("content", "") + "\n\n"
    return content


@tool
def get_hotel(city: str):
    """this is a hotel recommendation tool"""
    return web_search.invoke({"query": f"top 10 budget hotels in {city}"})


@tool
def get_famous_food(city: str):
    """this is a food recommendation tool"""
    return web_search.invoke({"query": f"famous foods in {city}"})


@tool
def get_famous_place(city: str):
    """this is a place recommendation tool"""
    return web_search.invoke({"query": f"famous tourist places in {city}"})


@tool
def mode_of_transport(city: str):
    """this is a mode of transport recommendation tool"""
    return web_search.invoke({"query": f"available transport to {city}"})


llm = ChatGoogleGenerativeAI(
    model="gemini-2.0-flash",
    api_key=API_KEY_GEMINI
)

system_prompt = """
You are an AI travel planner.

Rules:
- DO NOT show Thoughts, Actions, Observations, or tool logs.
- DO NOT reveal chain-of-thought.
- Use tools silently.
- Return ONLY the final clean travel plan in readable text.
"""

tools = [web_search, get_hotel, get_famous_food, get_famous_place, mode_of_transport]

agent = create_react_agent(
    model=llm,
    tools=tools,
)


st.set_page_config(page_title="AI Travel Planner", layout="wide")
st.title(" Tripzy ")

city = st.text_input("📍 Enter the city to visit")
home_city = st.text_input("🏠 Enter your starting city")
duration = st.text_input("🕒 Number of days")
interests = st.text_input("🎯 Your interests")

preferred_time = st.selectbox(
    "⏰ Preferred schedule",
    ["full day", "morning", "evening"]
)

if st.button("Generate Travel Plan"):
    if not city or not home_city or not duration:
        st.warning("Please fill all required fields!")
    else:
        user_query = f"""
        I am visiting {city} for {duration} days. I enjoy {interests}.
        Also find transport from {home_city}.
        Create a travel plan based on {preferred_time},
        including budget hotels, foods, and tourist places. and find out the buget friendly hotel on {city} and give a list of it ,
        and also find out the famous food on {city},and find out famous pace to visit on {city}



        """

        with st.spinner("🔍 Generating travel plan..."):

            response = agent.invoke({
    "messages": [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_query}
          ] 
                  })

        raw_output = response.get("output", response)
        clean_output = extract_final_answer(raw_output)
        final_answer = response["messages"][-1].content 

        st.success("✨ Your Travel Plan is Ready!")
        st.write( final_answer)
