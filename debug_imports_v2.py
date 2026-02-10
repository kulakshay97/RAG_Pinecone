
import sys
import os

print("Testing imports...")
try:
    import streamlit as st
    print("✓ streamlit imported")
except ImportError as e:
    print(f"✗ streamlit failed: {e}")

try:
    from dotenv import load_dotenv
    print("✓ dotenv imported")
except ImportError as e:
    print(f"✗ dotenv failed: {e}")

try:
    from pypdf import PdfReader
    print("✓ pypdf imported")
except ImportError as e:
    print(f"✗ pypdf failed: {e}")

try:
    from langchain_text_splitters import RecursiveCharacterTextSplitter
    print("✓ langchain_text_splitters imported")
except ImportError as e:
    print(f"✗ langchain_text_splitters failed: {e}")

try:
    from langchain_google_genai import GoogleGenerativeAIEmbeddings, ChatGoogleGenerativeAI
    print("✓ langchain_google_genai imported")
except ImportError as e:
    print(f"✗ langchain_google_genai failed: {e}")

try:
    from langchain_pinecone import PineconeVectorStore
    print("✓ langchain_pinecone imported")
except ImportError as e:
    print(f"✗ langchain_pinecone failed: {e}")

try:
    from langchain_core.prompts import PromptTemplate
    print("✓ langchain_core.prompts imported")
except ImportError as e:
    print(f"✗ langchain_core.prompts failed: {e}")

try:
    from langchain_core.runnables import RunnablePassthrough
    print("✓ langchain_core.runnables imported")
except ImportError as e:
    print(f"✗ langchain_core.runnables failed: {e}")

try:
    from langchain_core.output_parsers import StrOutputParser
    print("✓ langchain_core.output_parsers imported")
except ImportError as e:
    print(f"✗ langchain_core.output_parsers failed: {e}")

try:
    from pinecone import Pinecone, ServerlessSpec
    print("✓ pinecone imported")
except ImportError as e:
    print(f"✗ pinecone failed: {e}")

print("All imports tested.")
