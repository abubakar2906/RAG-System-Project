# app.py

import streamlit as st
import os
import logging
from langchain_community.document_loaders import (
    PyPDFLoader,
)  # Changed from UnstructuredPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import Chroma
from langchain_ollama import OllamaEmbeddings
from langchain_core.prompts import ChatPromptTemplate  # Updated import path
from langchain_ollama import ChatOllama
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnablePassthrough

# Configure logging
logging.basicConfig(level=logging.INFO)

# Constants
DOC_PATH = "./data/csc-301.pdf"
MODEL_NAME = "gemma3:1b"  # Changed to your model
EMBEDDING_MODEL = "nomic-embed-text"
VECTOR_STORE_NAME = "simple-rag"
PERSIST_DIRECTORY = "./chroma_db"


def ingest_pdf(doc_path):
    """Load PDF documents."""
    if os.path.exists(doc_path):
        loader = PyPDFLoader(file_path=doc_path)  # Using PyPDFLoader
        data = loader.load()
        logging.info("PDF loaded successfully.")
        return data
    else:
        logging.error(f"PDF file not found at path: {doc_path}")
        st.error("PDF file not found.")
        return None


def split_documents(documents):
    """Split documents into smaller chunks."""
    text_splitter = RecursiveCharacterTextSplitter(chunk_size=1200, chunk_overlap=300)
    chunks = text_splitter.split_documents(documents)
    logging.info(f"Documents split into {len(chunks)} chunks.")
    return chunks


@st.cache_resource
def load_vector_db():
    """Load or create the vector database."""
    embedding = OllamaEmbeddings(model=EMBEDDING_MODEL)

    if os.path.exists(PERSIST_DIRECTORY):
        # Load existing vector database
        vector_db = Chroma(
            embedding_function=embedding,
            collection_name=VECTOR_STORE_NAME,
            persist_directory=PERSIST_DIRECTORY,
        )
        logging.info("Loaded existing vector database.")
    else:
        # Load and process the PDF document
        data = ingest_pdf(DOC_PATH)
        if data is None:
            return None

        # Split the documents into chunks
        chunks = split_documents(data)

        # Create new vector database
        vector_db = Chroma.from_documents(
            documents=chunks,
            embedding=embedding,
            collection_name=VECTOR_STORE_NAME,
            persist_directory=PERSIST_DIRECTORY,
        )
        logging.info("Vector database created and persisted.")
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
    st.set_page_config(page_title="Study Assistant", page_icon="📚")

    st.title("📚 Study Assistant")
    st.markdown(
        "Ask questions about CSC301(Data Structures and Algorithms taught by Dr. Kazeem"
    )

    # Initialize session state for chat history
    if "messages" not in st.session_state:
        st.session_state.messages = []

    # Display chat history
    for message in st.session_state.messages:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])

    # User input
    if user_input := st.chat_input("Ask a question about the document..."):
        # Add user message to chat history
        st.session_state.messages.append({"role": "user", "content": user_input})

        with st.chat_message("user"):
            st.markdown(user_input)

        with st.chat_message("assistant"):
            with st.spinner("Thinking..."):
                try:
                    # Initialize the language model
                    llm = ChatOllama(model=MODEL_NAME)

                    # Load the vector database
                    vector_db = load_vector_db()
                    if vector_db is None:
                        st.error("Failed to load or create the vector database.")
                        return

                    # Create simple retriever (removed MultiQueryRetriever)
                    retriever = vector_db.as_retriever()

                    # Create the chain
                    chain = create_chain(retriever, llm)

                    # Get the response (fixed: pass string directly)
                    response = chain.invoke(user_input)

                    st.markdown(response)

                    # Add assistant response to chat history
                    st.session_state.messages.append(
                        {"role": "assistant", "content": response}
                    )

                except Exception as e:
                    error_msg = f"An error occurred: {str(e)}"
                    st.error(error_msg)
                    logging.error(error_msg)

    # Sidebar with information
    with st.sidebar:
        st.header("About")
        st.markdown("""
        This RAG (Retrieval-Augmented Generation) system allows you to ask questions CSC 301.
        
        **How it works:**
        1. PDF is loaded and split into chunks
        2. Chunks are embedded and stored in a vector database
        3. Your question retrieves relevant chunks
        4. AI generates an answer based only on those chunks
        
        **Model:** gemma3:1b (local)
        """)

        if st.button("Clear Chat History"):
            st.session_state.messages = []
            st.rerun()


if __name__ == "__main__":
    main()
