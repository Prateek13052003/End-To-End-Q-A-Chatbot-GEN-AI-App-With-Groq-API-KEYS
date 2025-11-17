import streamlit as st
from langchain_groq import ChatGroq
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
import os
from dotenv import load_dotenv

load_dotenv()

# LangSmith Tracking
os.environ["LANGCHAIN_API_KEY"] = os.getenv("LANGCHAIN_API_KEY")
os.environ["LANGCHAIN_TRACING_V2"] = "true"
os.environ["LANGCHAIN_PROJECT"] = "Q&A Chatbot With GROQ"

prompt = ChatPromptTemplate.from_messages(
    [
        ("system", "You are a helpful assistant. Please respond to user queries."),
        ("user", "Question: {question}")
    ]
)

def generate_response(question, groq_api_key, model_name, temperature, max_tokens):
    llm = ChatGroq(
        groq_api_key=groq_api_key,
        model=model_name,
        temperature=temperature,
        max_tokens=max_tokens
    )
    
    output_parser = StrOutputParser()
    chain = prompt | llm | output_parser
    answer = chain.invoke({"question": question})
    return answer

# Streamlit UI
st.title("Enhanced Q-A Chatbot (GROQ - FREE)")

st.sidebar.title("Settings")

groq_api_key = st.sidebar.text_input("Enter your GROQ API Key:", type="password")

llm = st.sidebar.selectbox(
    "Select a GROQ Model",
    [
           "llama-3.3-70b-versatile",
        "openai/gpt-oss-120b",
        "openai/gpt-oss-20b",
        "llama-3.1-8b-instant",
        "meta-llama/llama-4-scout-17b-16e-instruct",
        "meta-llama/llama-4-maverick-17b-128e-instruct",
        "moonshotai/kimi-k2-instruct",
        "qwen/qwen3-32b",
        "moonshotai/kimi-k2-instruct-0905"
    ]
)

temperature = st.sidebar.slider("Temperature", 0.0, 1.0, 0.7)
max_tokens = st.sidebar.slider("Max Tokens", 50, 500, 150)

st.write("Go ahead and ask any question")
user_input = st.text_input("You:")

if user_input:
    if not groq_api_key:
        st.error("Please enter your GROQ API key.")
    else:
        response = generate_response(user_input, groq_api_key, llm, temperature, max_tokens)
        st.write(response)
else:
    st.write("Please provide a query.")
