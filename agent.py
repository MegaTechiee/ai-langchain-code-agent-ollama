
from langchain_classic.chains import RetrievalQA
from langchain_ollama import OllamaLLM
from embeddings import build_vectorstore

# Step 1: Build retriever
print("Building vector store and embeddings...")
retriever = build_vectorstore("../emp-leave-management-server")

# Step 2: Initialize LLM
llm = OllamaLLM(model="codellama")  # Use the model you want

# Step 3: Create RetrievalQA chain
qa = RetrievalQA.from_chain_type(llm=llm, retriever=retriever)
# qa = RetrievalQA.from_llm(llm=llm, retriever=retriever)

# Step 4: Interactive chat loop
print("\n Coding Agent Ready! Ask questions about your codebase.")
print("Type 'exit' to quit.\n")

while True:
    query = input("You: ")
    if query.lower() in ["exit", "quit"]:
        print("Exiting agent...")
        break
    response = qa.invoke(query)
    print("\nAgent: ", response, "\n")
