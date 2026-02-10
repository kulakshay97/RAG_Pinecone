
import sys
try:
    import langchain
    print(f"LangChain version: {langchain.__version__}")
except ImportError as e:
    print(f"Could not import langchain: {e}")

try:
    from langchain.chains.question_answering import load_qa_chain
    print("Successfully imported load_qa_chain")
except ImportError as e:
    print(f"Failed to import load_qa_chain: {e}")

try:
    import langchain_community
    print(f"LangChain Community version: {langchain_community.__version__}")
except ImportError:
    print("LangChain Community not installed/found")
