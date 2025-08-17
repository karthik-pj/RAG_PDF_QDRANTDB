import os
from PyPDF2 import PdfReader
from dotenv import load_dotenv
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_cohere import CohereEmbeddings, ChatCohere
from langchain_qdrant import QdrantVectorStore
from langchain.chains import RetrievalQA

# Load environment variables (QDRANT + COHERE keys)
load_dotenv()

# ============== STEP 1: Read Word File ==================
def read_pdf(file_path: str) -> str:
    reader = PdfReader(file_path)
    content = ""
    for page in reader.pages:
        text = page.extract_text()
        if text:
            content += text + "\n"
    return content


# ============== STEP 2: Split Text ======================
def split_content(content: str):
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=500,
        chunk_overlap=50
    )
    return text_splitter.create_documents([content])

def vector_db_creation(documents):
    embeddings = CohereEmbeddings(
        model="embed-english-v3.0",
        cohere_api_key=os.getenv("COHERE_API_KEY")
    )

    vector_db = QdrantVectorStore.from_documents(
        documents=documents,
        embedding=embeddings,
        url=os.getenv("QDRANT_URL"),        
        api_key=os.getenv("QDRANT_API_KEY"), 
        collection_name="my_documents"
    )
    return vector_db


# ============== STEP 4: Create RetrievalQA Chain ========
def create_qa_chain(vector_db):
    llm = ChatCohere(
        cohere_api_key=os.getenv("COHERE_API_KEY"),
        model="command-r-plus"  # Cohere chat model
    )

    retriever = vector_db.as_retriever(search_kwargs={"k": 3})

    qa_chain = RetrievalQA.from_chain_type(
        llm=llm,
        retriever=retriever,
        chain_type="stuff",
        return_source_documents=True
    )
    return qa_chain

# ============== MAIN EXECUTION ==========================
file_path = r"C:\Users\manoj\Downloads\Python.pdf"  # Replace with your Word file
content = read_pdf(file_path)
documents = split_content(content)
vector_db = vector_db_creation(documents)
qa_chain = create_qa_chain(vector_db)

# Ask a sample question
query = "Who is the author of the document?"
response = qa_chain.invoke(query)

print("\nQuestion:", query)
print("Answer:", response["result"])