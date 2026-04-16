from knowledge_base import build_vector_database
from agent_core import build_conversational_agent

def main():
    print("Starting local RAG...")
    
    try:
        vector_database = build_vector_database("data")
        rag_agent = build_conversational_agent(vector_database)
        print("Ready. Type 'exit' to quit.\n")
    except Exception as e:
        print(f"Failed to start. Check your Hugging Face API token. (Error: {e})")
        return 

    while True:
        user_query = input("You: ")
        
        if user_query.lower() in ['exit', 'quit']:
            print("Saving memory. Exiting.")
            break 
            
        try:
            response = rag_agent.invoke({"question": user_query})
            print(f"\nAI response: {response['answer']}\n")
            
        except Exception as e:
            print(f"\nError: {e}\n")

if __name__ == "__main__":
    main()