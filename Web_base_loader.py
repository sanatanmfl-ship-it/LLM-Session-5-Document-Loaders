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
from langchain_community.document_loaders import WebBaseLoader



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
    input_variables=["question","text"],
    template="""
    Answer the following question:\n {question}  from 
    the following {text}
    
    
    """
    
)

# --------------------------------------------------
# STEP 3: Form the Output Parser Object
# --------------------------------------------------

parser=StrOutputParser()


# --------------------------------------------------
# STEP 4: Form the Url
# --------------------------------------------------

url="https://www.amazon.in/s?k=laptop+4gb+1tb&adgrpid=65775122144&gad_source=1&hvadid=763237003182&hvdev=c&hvexpln=0&hvlocphy=9062110&hvnetw=g&hvocijid=4407655545538337107--&hvqmt=b&hvrand=4407655545538337107&hvtargid=kwd-296939504539&hydadcr=26949_2890013&mcid=256f363a263031ae8d1790bd1cbff73d&tag=googinhydr1-21&ref=pd_sl_2mnmvhf7sp_b"


# --------------------------------------------------
# STEP 5: Form the WebBaseLoader object
# --------------------------------------------------

loader=WebBaseLoader(url)

contents=loader.load()

# --------------------------------------------------
# STEP 6 : Form the chain(Runnable Sequence)
# --------------------------------------------------

runnable_chain=RunnableSequence(prompt,model3,parser)

# --------------------------------------------------
# STEP 7 : Inspecting the document
# --------------------------------------------------
print("\n========== Document loader WebBASe ==========")

print("Number of Documents:", len(contents))
print("Metadata:", contents[0].metadata)
print("Content of Webpage is",contents[0].page_content)

# --------------------------------------------------
# STEP 8: Query Asking by User-
# --------------------------------------------------


query=input("Enter the question: ")

# --------------------------------------------------
# STEP 9: Invoking the chain
# --------------------------------------------------

results=runnable_chain.invoke(
    {"question":query,
     "text":contents[0].page_content
     
    }
)

print("\n========== LLM RESPONSE ==========")


print(results)