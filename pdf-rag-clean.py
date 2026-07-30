# main.py
import os
import logging
from langchain_community.document_loaders import PyPDFLoader  # Changed from UnstructuredPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import Chroma
from langchain_ollama import OllamaEmbeddings
from langchain_core.prompts import ChatPromptTemplate  # Updated import path
from langchain_ollama import ChatOllama
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnablePassthrough
import ollama

# Configure logging
logging.basicConfig(level=logging.INFO)

# Constants
DOC_PATH = "./data/BOI.pdf"
MODEL_NAME = "gemma3:1b"  # Changed to your model
EMBEDDING_MODEL = "nomic-embed-text"
VECTOR_STORE_NAME = "simple-rag"

def ingest_pdf(doc_path):
    """Load PDF documents."""
    if os.path.exists(doc_path):
        loader = PyPDFLoader(file_path=doc_path)  # Using PyPDFLoader (no poppler needed)
        data = loader.load()
        logging.info("PDF loaded successfully.")
        return data
    else:
        logging.error(f"PDF file not found at path: {doc_path}")
        return None

def split_documents(documents):
    """Split documents into smaller chunks."""
    text_splitter = RecursiveCharacterTextSplitter(chunk_size=1200, chunk_overlap=300)
    chunks = text_splitter.split_documents(documents)
    logging.info(f"Documents split into {len(chunks)} chunks.")
    return chunks

def create_vector_db(chunks):
    """Create a vector database from document chunks."""
    # No need to pull model here, Ollama handles it automatically
    vector_db = Chroma.from_documents(
        documents=chunks,
        embedding=OllamaEmbeddings(model=EMBEDDING_MODEL),
        collection_name=VECTOR_STORE_NAME,
    )
    logging.info("Vector database created.")
    return vector_db

def create_chain(retriever, llm):
    """Create the RAG chain."""
    # RAG prompt template
    template = """Answer the question based ONLY on the following context:
{context}

Question: {question}
"""
    prompt = ChatPromptTemplate.from_template(template)
    
    chain = (
        {"context": retriever, "question": RunnablePassthrough()}
        | prompt
        | llm
        | StrOutputParser()
    )
    logging.info("Chain created successfully.")
    return chain

def main():
    # Load and process the PDF document
    data = ingest_pdf(DOC_PATH)
    if data is None:
        return
    
    # Split the documents into chunks
    chunks = split_documents(data)
    
    # Create the vector database
    vector_db = create_vector_db(chunks)
    
    # Initialize the language model
    llm = ChatOllama(model=MODEL_NAME)
    
    # Create a simple retriever (removed MultiQueryRetriever)
    retriever = vector_db.as_retriever()
    logging.info("Retriever created.")
    
    # Create the chain
    chain = create_chain(retriever, llm)
    
    # Example query
    question = "How to report BOI?"
    
    # Get the response (fixed: pass string directly, not as input= parameter)
    res = chain.invoke(question)
    
    print("\n" + "="*50)
    print("Question:", question)
    print("="*50)
    print("Response:")
    print(res)
    print("="*50)

if __name__ == "__main__":
    main()