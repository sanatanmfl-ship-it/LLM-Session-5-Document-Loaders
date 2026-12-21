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
from langchain_community.document_loaders import PyPDFLoader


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
    You are an intelligent Document Analysis Assistant.

    Carefully analyze the following PDF document.

    PDF CONTENT:
    {content}


    Perform the following tasks:
    1. EXECUTIVE SUMMARY:
       Provide a concise summary of the entire document.


    2. KEY INSIGHTS:
       Extract the 5 most important insights from the document.


    3. IMPORTANT TERMINOLOGIES:
       Identify 5 important technical terms.
       Explain each term in beginner-friendly language.


    4. KNOWLEDGE ASSESSMENT:
       Generate 5 multiple-choice questions.
       Provide 4 options for each question.
       Identify the correct answer.
       Give a brief explanation.
       
    5. PRACTICAL APPLICATIONS:
       Explain 3 real-world applications based on the
       concepts discussed in the document.


    6. FINAL CONCLUSION:
       Explain the overall takeaway in simple language.


    IMPORTANT INSTRUCTIONS:
    - Use only information supported by the document.
    - Do not invent facts or technical details.
    - Keep explanations clear and beginner-friendly.
    - If something is not mentioned in the document,
      explicitly state that it is not specified.

    """
    
)

# --------------------------------------------------
# STEP 3: CREATE Output Parser
# --------------------------------------------------

parser=StrOutputParser()

# --------------------------------------------------
# STEP 4: LOAD PDF DOCUMENT
# --------------------------------------------------

file_path=input("Enter the PDF file path").strip()  ## Because of File Loading error



# --------------------------------------------------
# STEP 5:Creating a PDF Loader object (loader) with file path specification i.e. file_path
# --------------------------------------------------
loader=PyPDFLoader(file_path)
pdfs=loader.load()

# --------------------------------------------------
# STEP 6: INSPECT DOCUMENT
# --------------------------------------------------

print("\n========== DOCUMENT INFORMATION ==========")

# Check the type of docs


print(f"The type of document is:{type(pdfs)}")


# Check the length of docs

print(f"The Length of document is:{len(pdfs)}")

## Accessing the contents (contents are divided into page_content and meta-data)

print(f"The contents of the page are below")
print(pdfs[4].page_content)

print("\n")
print(f"The Meta data contents of the page are below")
print(pdfs[3].metadata)

# --------------------------------------------------
# STEP 6: Retrieving the Whole PDF
# --------------------------------------------------
full_content="\n".join(
    pdf.page_content for pdf in pdfs
)

# --------------------------------------------------
# STEP 7: INSPECT DOCUMENT
# --------------------------------------------------

runnable_sequence_chain=RunnableSequence(prompt,model2,parser)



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