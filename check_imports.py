
import langchain
try:
    print(f"Langchain version: {langchain.__version__}")
except:
    print("Langchain version not found")
print(f"Langchain file: {langchain.__file__}")
try:
    from langchain.chains.question_answering import load_qa_chain
    print("load_qa_chain imported")
except ImportError as e:
    print(f"ImportError: {e}")
    import os
    try:
        print(f"Contents of langchain: {os.listdir(os.path.dirname(langchain.__file__))}")
    except:
        print("Could not list langchain directory")
