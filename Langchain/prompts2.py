from langchain_community.chat_models import ChatOllama
from langchain_core.prompts import PromptTemplate

# Initialize model
model = ChatOllama(model="llama3.2", temperature=0)

print("🤖 General Knowledge Chatbot")
print("Type 'exit' to quit\n")

# Prompt template (static + dynamic)
template = PromptTemplate(
    template="You are an expert in {domain}. Answer briefly: {question}",
    input_variables=["domain", "question"]
)

while True:
    domain = input("Enter domain (History / Health / Science): ")
    if domain.lower() == "exit":
        break

    question = input("Enter your question: ")
    if question.lower() == "exit":
        break

    # Inject dynamic values
    prompt = template.invoke(
        {
            "domain": domain,
            "question": question
        }
    )

    # Call model
    result = model.invoke(prompt)

    print("\nAI:", result.content)
    print("-" * 50)

print("Chat ended.")
