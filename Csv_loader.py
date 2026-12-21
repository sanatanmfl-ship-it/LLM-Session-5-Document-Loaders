from dotenv import load_dotenv

## LLM Models

from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_ollama import ChatOllama
from langchain_groq import ChatGroq
from langchain_mistralai import ChatMistralAI

## Langchain Components
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnableSequence

# Document Loader
from langchain_community.document_loaders import CSVLoader

load_dotenv()

# --------------------------------------------------
# STEP 1: SELECT YOUR LLM MODEL
# --------------------------------------------------


## Model 1 Initialisation (Gemini Google)

model1=ChatGoogleGenerativeAI(
    model="gemini-3.8-flash",
    temperature=0.6
)

## Model 2 Initialisation (Ollama)

model2=ChatOllama(
    model="qwen2.5:3b",
    temperature=0.3
    )

## Model 3 Initialisation (Groq)

model3=ChatGroq(
    model="openai/gpt-oss-120b",
    temperature=0.2
)

## Model 4 Initialisation (Mistral)

model4=ChatMistralAI(
    model="ministral-8b-latest",
    temperature=0.1
)


# --------------------------------------------------
# STEP 2: CREATE PROMPT TEMPLATE
# --------------------------------------------------

prompt=PromptTemplate(
    input_variables=["content"],
    template="""
    You are an intelligent IMDb Dataset Analysis Assistant.

    Analyse the following IMDb movie dataset:

    DATASET:
    {content}


    Perform the following tasks:


    1. DATASET OVERVIEW:
       Explain what information the dataset contains.
       Identify the important columns and their purpose.


    2. MOVIE INSIGHTS:
       Identify 5 interesting observations from the dataset.


    3. RATING ANALYSIS:
       Analyse movie ratings and identify interesting
       rating patterns, if rating information is available.


    4. GENRE ANALYSIS:
       Identify the major movie genres and explain
       their representation in the dataset, if available.


    5. TOP MOVIES:
       Identify the 5 highest-rated movies using the
       available movie titles and rating information.


    6. FINAL INSIGHTS:
       Provide 5 interesting conclusions based on
       the dataset.


    IMPORTANT INSTRUCTIONS:

    - Use only the information available in the dataset.
    - Do not invent movie names, ratings or statistics.
    - Use the actual column names present in the dataset.
    - If a required column is unavailable, mention it.
    - Keep the analysis simple and beginner-friendly.


    """
    
)

# --------------------------------------------------
# STEP 3: CREATE Output Parser
# --------------------------------------------------

parser=StrOutputParser()

# --------------------------------------------------
# STEP 4: LOAD CSV DOCUMENT
# --------------------------------------------------

file_path=input("Enter the CSV file path").strip()  ## Because of File Loading error



# --------------------------------------------------
# STEP 5:Creating a CSV Loader object (loader) with file path specification i.e. file_path
# --------------------------------------------------
loader=CSVLoader(file_path)

csv_docs=loader.load()
# --------------------------------------------------
# STEP 6: INSPECT DOCUMENT
# --------------------------------------------------

print("\n========== DOCUMENT INFORMATION ==========")

# Check the type of CSV


print(f"The type of document is:{type(csv_docs)}")


# Check the length of CSV

print(f"The Length of document is:{len(csv_docs)}")

## Accessing the contents (contents are divided into page_content and meta-data)

print(f"The contents of the page are below")
print(csv_docs[34].page_content)

print("\n")
print(f"The Meta data contents of the page are below")
print(csv_docs[30].metadata)

# --------------------------------------------------
# STEP 6: Retrieving the Whole CSV
# --------------------------------------------------
full_content="\n".join(
    
    csv_doc.page_content for csv_doc in csv_docs
)

# --------------------------------------------------
# STEP 7: INSPECT DOCUMENT
# --------------------------------------------------

runnable_sequence_chain=RunnableSequence(prompt,model4,parser)



# --------------------------------------------------
# STEP 8: Invoking the Chain
# --------------------------------------------------
"""
results=runnable_sequence_chain.invoke(
    {"content":pdfs[2].page_content}
)
"""


results=runnable_sequence_chain.invoke(
    {"content":full_content}
)

print("\n========== LLM RESPONSE ==========")

print(results)