from langchain_community.chat_message_histories import FileChatMessageHistory
from langchain.memory import ConversationBufferMemory
from langchain_community.llms import HuggingFaceEndpoint
from langchain.chains import ConversationalRetrievalChain

def build_conversational_agent(vector_database, memory_filepath="memory.json"):
    message_history = FileChatMessageHistory(file_path=memory_filepath)
    conversation_memory = ConversationBufferMemory(
        memory_key="chat_history",
        chat_memory=message_history,
        return_messages=True
    )
    llm = HuggingFaceEndpoint(repo_id="mistralai/Mistral-7B-Instruct-v0.2", temperature=0.1)
    rag_chain = ConversationalRetrievalChain.from_llm(
        llm=llm,
        retriever=vector_database.as_retriever(search_kwargs={"k": 2}),
        memory=conversation_memory
    )
    return rag_chain