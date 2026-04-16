import os
from langchain_community.document_loaders import DirectoryLoader, TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS

def build_vector_database(data_directory="data"):
    if not os.path.exists(data_directory):
        os.makedirs(data_directory)
        with open(os.path.join(data_directory, "placeholder.txt"), "w") as f:
            f.write("System initialized. Awaiting infrastructure data.")

    loader = DirectoryLoader(data_directory, glob="**/*.txt", loader_cls=TextLoader)
    raw_documents = loader.load()

    text_chopper = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=50)
    text_chunks = text_chopper.split_documents(raw_documents)
    
    embedding_model = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
    vector_database = FAISS.from_documents(text_chunks, embedding_model)
    return vector_database