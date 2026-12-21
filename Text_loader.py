from dotenv import load_dotenv

## LLM Models

from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_ollama import ChatOllama
from langchain_groq import ChatGroq
from langchain_mistralai import ChatMistralAI

## Langchain Components
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnableParallel,RunnableSequence

# Document Loader
from langchain_community.document_loaders import TextLoader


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
    Analyze the following text and provide:
    
    1. A short summary.
    2. Five important key points.
    3. The central theme of the content.

    Text:{content}
    """
    
)

# --------------------------------------------------
# STEP 3: CREATE Output Parser
# --------------------------------------------------

parser=StrOutputParser()

# --------------------------------------------------
# STEP 4: LOAD TEXT DOCUMENT
# --------------------------------------------------

file_path=input("Enter the TXT file path").strip()  ## Because of File Loading error



# --------------------------------------------------
# STEP 5:Creating a Text Loader object (loader) with file path specification i.e. file_path
# --------------------------------------------------
loader=TextLoader(
    file_path,
    encoding="utf-8"
)

docs=loader.load()

# --------------------------------------------------
# STEP 6: INSPECT DOCUMENT
# --------------------------------------------------

print("\n========== DOCUMENT INFORMATION ==========")

# Check the type of docs


print(f"The type of document is:{type(docs)}")


# Check the length of docs

print(f"The Length of document is:{len(docs)}")

## Accessing the contents (contents are divided into page_content and meta-data)

print(f"The contents of the page are below")
print(docs[0].page_content)

print("\n")
print(f"The Meta data contents of the page are below")
print(docs[0].metadata)



# --------------------------------------------------
# STEP 6: INSPECT DOCUMENT
# --------------------------------------------------

runnable_sequence_chain=RunnableSequence(prompt,model2,parser)



# --------------------------------------------------
# STEP 7: Invoking the Chain
# --------------------------------------------------

results=runnable_sequence_chain.invoke(
    {"content":docs[0].page_content}
)

print("\n========== LLM RESPONSE ==========")

print(results)