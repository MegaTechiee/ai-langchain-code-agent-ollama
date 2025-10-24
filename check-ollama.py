from langchain_ollama import OllamaLLM

llm = OllamaLLM(model="gemma:2b")
print(llm.invoke("Write a one-line Python function that reverses a string."))
