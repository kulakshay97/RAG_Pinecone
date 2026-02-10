
import os
import streamlit as st
from dotenv import load_dotenv
from pypdf import PdfReader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_google_genai import GoogleGenerativeAIEmbeddings, ChatGoogleGenerativeAI
from langchain_pinecone import PineconeVectorStore
from langchain_core.prompts import PromptTemplate
from langchain_core.runnables import RunnablePassthrough
from langchain_core.output_parsers import StrOutputParser
from pinecone import Pinecone, ServerlessSpec
import time

# Load environment variables
load_dotenv()

# Configure page settings
st.set_page_config(page_title="RAG with Gemini & Pinecone", layout="wide")

def get_pdf_text(pdf_docs):
    text = ""
    for pdf in pdf_docs:
        pdf_reader = PdfReader(pdf)
        for page in pdf_reader.pages:
            text += page.extract_text()
    return text

def get_text_chunks(text):
    text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
    chunks = text_splitter.split_text(text)
    return chunks

def get_vector_store(text_chunks, google_api_key, pinecone_api_key, index_name="rag-gemini"):
    # Initialize Google Embeddings
    embeddings = GoogleGenerativeAIEmbeddings(model="models/embedding-001", google_api_key=google_api_key)
    
    # Initialize Pinecone Client
    pc = Pinecone(api_key=pinecone_api_key)
    
    # Check if index exists, create if not
    existing_indexes = [index.name for index in pc.list_indexes()]
    if index_name not in existing_indexes:
        st.info(f"Creating index '{index_name}'...")
        try:
            pc.create_index(
                name=index_name,
                dimension=768, # Dimension for embedding-001
                metric="cosine",
                spec=ServerlessSpec(
                    cloud="aws",
                    region="us-east-1"
                )
            )
            # Wait for index to be initialized
            while not pc.describe_index(index_name).status['ready']:
                time.sleep(1)
            st.success(f"Index '{index_name}' created successfully!")
        except Exception as e:
            st.error(f"Error creating index: {e}")
            return None

    # Create & return vector store
    vector_store = PineconeVectorStore.from_texts(
        text_chunks, 
        embedding=embeddings, 
        index_name=index_name,
        pinecone_api_key=pinecone_api_key
    )
    return vector_store


def get_conversational_chain(google_api_key):
    prompt_template = PromptTemplate(
        template="""
Answer the question using the provided context only.
If the answer is not in the context, say "answer is not available in the context".

Context:
{context}

Question:
{question}

Answer:
""",
        input_variables=["context", "question"]
    )

    model = ChatGoogleGenerativeAI(model="gemini-pro", temperature=0.3, google_api_key=google_api_key)

    chain = (
        {"context": RunnablePassthrough(), "question": RunnablePassthrough()}
        | prompt_template
        | model
        | StrOutputParser()
    )

    return chain

def user_input(user_question, google_api_key, pinecone_api_key, index_name="rag-gemini"):
    embeddings = GoogleGenerativeAIEmbeddings(model="models/embedding-001", google_api_key=google_api_key)
    
    try:
        # Load existing vector store for retrieval
        vector_store = PineconeVectorStore(index_name=index_name, embedding=embeddings, pinecone_api_key=pinecone_api_key)
        docs = vector_store.similarity_search(user_question)
        
        # Format documents into a single string context
        context_text = "\n\n".join([doc.page_content for doc in docs])
        
        chain = get_conversational_chain(google_api_key)
        
        response = chain.invoke(
            {"context": context_text, "question": user_question}
        )

        st.write("Reply: ", response)
    except Exception as e:
        st.error(f"Error during retrieval: {e}")

def main():
    st.header("Chat with PDF using Gemini & Pinecone 💁")

    # Sidebar for API Keys
    with st.sidebar:
        st.title("Settings")
        
        # Check for keys in .env (loaded at top) or allow user input
        google_api_key = os.getenv("GOOGLE_API_KEY")
        if not google_api_key:
            google_api_key = st.text_input("Enter Google API Key", type="password")
        
        pinecone_api_key = os.getenv("PINECONE_API_KEY")
        if not pinecone_api_key:
            pinecone_api_key = st.text_input("Enter Pinecone API Key", type="password")
            
        index_name = os.getenv("PINECONE_INDEX_NAME", "rag-gemini")
        st.info(f"Using Pinecone Index: {index_name}")

        st.subheader("Your Documents")
        pdf_docs = st.file_uploader("Upload your PDFs here and click on 'Process'", accept_multiple_files=True)
        if st.button("Submit & Process"):
            if not google_api_key or not pinecone_api_key:
                st.error("Please provide both API Keys.")
            elif not pdf_docs:
                st.error("Please upload PDF files.")
            else:
                with st.spinner("Processing..."):
                    raw_text = get_pdf_text(pdf_docs)
                    text_chunks = get_text_chunks(raw_text)
                    get_vector_store(text_chunks, google_api_key, pinecone_api_key, index_name)
                    st.success("Done")

    user_question = st.text_input("Ask a Question from the PDF Files")

    if user_question:
        if google_api_key and pinecone_api_key:
            user_input(user_question, google_api_key, pinecone_api_key, index_name)
        else:
            st.warning("Please provide API Keys in the sidebar or .env file.")

if __name__ == "__main__":
    main()
