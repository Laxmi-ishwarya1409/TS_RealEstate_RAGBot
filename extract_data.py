import os
import json
import faiss
import pdfplumber
import numpy as np 
from dotenv import load_dotenv
from sentence_transformers import SentenceTransformer
from google import genai  


# Step 0: Load environment variables
load_dotenv()
GEMINI_KEY = os.getenv("GEMINI_API_KEY")

# Step 1: PDF Text Extraction
def extract_text_from_pdf(pdf_path):
    """Extracts text from all pages of a PDF."""
    text = ""
    with pdfplumber.open(pdf_path) as pdf:
        for i, page in enumerate(pdf.pages):
            page_text = page.extract_text()
            if page_text:
                text += f"\n--- Page {i + 1} ---\n{page_text}"
    return text.strip()

# Step 2: Chunking Function
def chunk_text(text, chunk_size=150, overlap=30):
    """Splits text into overlapping chunks for better context retention."""
    words = text.split()
    chunks = []
    start = 0
    while start < len(words):
        end = start + chunk_size
        chunk = " ".join(words[start:end])
        chunks.append(chunk)
        start = start + chunk_size - overlap
    return chunks

# Step 3: Process PDFs
pdf_folder = "rules"
pdf_texts = {}
pdf_chunks = {}

print("\n Extracting and chunking PDFs...")
for filename in os.listdir(pdf_folder):
    if filename.endswith(".pdf"):
        file_path = os.path.join(pdf_folder, filename)
        print(f"=> Extracting: {filename}")
        text = extract_text_from_pdf(file_path)
        if not text.strip():
            print(f"Skipping {filename} (no extractable text)")
            continue
        pdf_texts[filename] = text
        pdf_chunks[filename] = chunk_text(text)

# Step 4: Generate Embeddings and Build FAISS Index
print("\nGenerating embeddings and creating FAISS index...")
model = SentenceTransformer("all-MiniLM-L6-v2")

all_chunks = []
metadata_list = []

for filename, chunks in pdf_chunks.items():
    for i, chunk in enumerate(chunks):
        all_chunks.append(chunk)
        metadata_list.append({
            "filename": filename,
            "chunk_id": i,
            "text": chunk
        })

if not all_chunks:
    raise ValueError("No text extracted from PDFs. Please upload valid text-based PDFs.")

embeddings = model.encode(all_chunks, show_progress_bar=True)
embeddings = np.array(embeddings).astype("float32")

embedding_dim = embeddings.shape[1]
index = faiss.IndexFlatL2(embedding_dim)
index.add(embeddings)

print(f"FAISS index created with {index.ntotal} chunks.\n")

faiss.write_index(index, "faiss_index.index")
with open("metadata.json", "w", encoding="utf-8") as f:
    json.dump(metadata_list, f, ensure_ascii=False, indent=4)


def query_pdfs(query, k=5):
    """Retrieve top-k similar chunks for a given query."""
    query_vec = model.encode([query]).astype("float32")
    distances, indices = index.search(query_vec, k)
    results = []
    for idx in indices[0]:
        chunk_text = all_chunks[idx]
        pdf_name = metadata_list[idx]["filename"]
        results.append(f"[{pdf_name}]\n{chunk_text}")
    return results


def generate_answer_with_llm(user_query, top_k=5, use_gemini=True):
    """Generate final answer using Gemini based on top retrieved chunks."""
    top_chunks = query_pdfs(user_query, k=top_k)
    context_text = "\n\n".join(top_chunks)

    if not context_text.strip():
        return "No relevant information found in the PDFs."

    if use_gemini:
        client = genai.Client(api_key=GEMINI_KEY)
        prompt = (
            "You are a document-based assistant. Answer the user's question strictly "
            "based on the provided context. "
            "If the answer is not present in the context, say exactly: "
            "'No relevant information found in the PDFs.'\n\n"
            f"Context:\n{context_text}\n\n"
            f"Question: {user_query}"
        )

        try:
            response = client.models.generate_content(
                model="gemini-2.0-flash",
                contents=prompt
            )
            return response.text.strip()
        except Exception as e:
            return f" Gemini API error: {str(e)}"
    else:
        return "\n\n".join(top_chunks)



print("===== PDF RAGBot Ready =====")
print("Ask questions based only on your uploaded PDFs.")
print("Type 'exit' to quit.\n")

while True:
    user_question = input("Enter your question: ").strip()
    if user_question.lower() == "exit":
        print("Goodbye!")
        break

    answer = generate_answer_with_llm(user_question, top_k=5)
    print("\n===== Answer =====")
    print(answer)
    print("\n" + "="*60 + "\n")
