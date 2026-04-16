main.py is the CLI and entry point. 
retrievalengine.py handles creating a fake directory to ensure progrm doesnt crash, it ingest data from the files in the directory, breaks them into chunks and paragraphs.
writetojson.py handles saving that data in a smart FAISS database that it can retrieve context from. 
test_RAG is a simple automated testing script using python's unittest framework. 