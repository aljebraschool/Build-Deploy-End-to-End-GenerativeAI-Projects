#import libraries needed
from fastapi import FastAPI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_groq import ChatGroq
from langserve import add_routes
import os
from dotenv import load_dotenv
load_dotenv()

#create groq api key 
groq_api_key = os.getenv("GROQ_API_kEY")

#initialize groq llm model
model = ChatGroq(model='deepseek-r1-distill-llama-70b', groq_api_key = groq_api_key)

#create prompt template
template_string = """
As a model that translates from one language to another, help user translate this {text} into the given {language}:
text : {text}
langauge : {language}
"""
prompt_template = ChatPromptTemplate.from_template(template_string)

#create string output parser
parser = StrOutputParser()


#create chain
chain = prompt_template | model | parser


#app Definition
app = FastAPI(
    title="Langchain server", 
    version="1.0",
    description="A simple API server using langchain runnable interface"
)

#adding chain routes
add_routes(
    app, 
    chain,
    path = "/chain"
)

