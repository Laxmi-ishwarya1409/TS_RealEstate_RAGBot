import os
import pdfplumber
from dotenv import load_dotenv
import google.generativeai as genai
from langchain.embeddings import HuggingFaceEmbeddings
from langchain.vectorstores import FAISS
from langchain.docstore.document import Document

# Load API Key
load_dotenv()
api_key = os.getenv("GEMINI_API_KEY")
if not api_key:
    raise ValueError("GEMINI_API_KEY not found in .env file")

genai.configure(api_key=api_key)

# Create Gemini model
model = genai.GenerativeModel("gemini-2.5-flash")

# Load and read PDFs from 'rules' folder
docs = []
rules_path = "rules"

for filename in os.listdir(rules_path):
    if filename.endswith(".pdf"):
        pdf_path = os.path.join(rules_path, filename)
        print(f"-> Reading: {filename}")
        with pdfplumber.open(pdf_path) as pdf:
            text = "\n".join(page.extract_text() or "" for page in pdf.pages)
            docs.append(Document(page_content=text))

# Create embeddings and FAISS vector store
embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
vectorstore = FAISS.from_documents(docs, embeddings)

# Continuous chat loop
print("\nRAG Chatbot is ready! Ask me anything about your PDFs.")
print("Type 'exit' to quit.\n")

while True:
    query = input("You: ")

    if query.lower() in ["exit"]:
        print("Goodbye!")
        break

    # Retrieve top relevant document
    retrieved_docs = vectorstore.similarity_search(query, k=2)
    context = "\n\n".join([doc.page_content for doc in retrieved_docs])

    # Create prompt
    prompt = f"""
    Based on the following context, answer the user's question clearly and concisely.

    Context:
    {context}

    Question: {query}

    Answer:
    """

    # Generate response
    response = model.generate_content(prompt)

    print("\n Response:", response.text)
    print("-" * 60)
