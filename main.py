import os
import uuid
from flask.cli import load_dotenv
import numpy as np
import shutil

from fastapi import FastAPI, UploadFile, File
from pypdf import PdfReader
from groq import Groq
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter

load_dotenv()

api_key = os.getenv("GROQ_API_KEY")

client = Groq(api_key=api_key)

app = FastAPI()

embedding_model = HuggingFaceEmbeddings(
    model_name="BAAI/bge-small-en-v1.5"
)

class Endee:
    def __init__(self):
        self.store = {}

    def insert(self, vector, text, metadata=None):
        self.store[str(uuid.uuid4())] = {
            "vector": vector,
            "text": text,
            "metadata": metadata or {}
        }

    def search(self, query_vector, top_k=5):

        def cosine(a, b):
            a = np.array(a)
            b = np.array(b)
            return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b)))

        scored = []

        for doc in self.store.values():
            score = cosine(query_vector, doc["vector"])
            scored.append((score, doc))

        scored.sort(reverse=True, key=lambda x: x[0])

        return [doc for _, doc in scored[:top_k]]


endee = Endee()

def call_llm(prompt: str):
    response = client.chat.completions.create(
        model="llama-3.3-70b-versatile",
        messages=[
            {"role": "system", "content": "You are a helpful AI assistant."},
            {"role": "user", "content": prompt}
        ],
        temperature=0.3
    )
    return response.choices[0].message.content

def ingest_pdf(file_path: str):
    reader = PdfReader(file_path)

    text = ""
    for page in reader.pages:
        text += page.extract_text() or ""

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=800,
        chunk_overlap=150
    )

    chunks = splitter.split_text(text)

    for chunk in chunks:
        vector = embedding_model.embed_query(chunk)

        endee.insert(
            vector=vector,
            text=chunk,
            metadata={"source": file_path}
        )

    return len(chunks)

def retrieve(query: str):
    qvec = embedding_model.embed_query(query)
    return endee.search(qvec, top_k=5)


def rag_answer(query: str):
    docs = retrieve(query)

    context = "\n\n".join([d["text"] for d in docs])

    prompt = f"""
Use ONLY the context below to answer.

Context:
{context}

Question:
{query}

Answer clearly and concisely:
"""

    answer = call_llm(prompt)

    return answer, docs

@app.post("/upload")
async def upload(file: UploadFile = File(...)):
    path = f"./{file.filename}"

    with open(path, "wb") as f:
        shutil.copyfileobj(file.file, f)

    chunks = ingest_pdf(path)

    return {
        "message": "File ingested into Endee vector DB",
        "chunks_created": chunks
    }


@app.get("/ask")
def ask(query: str):
    try:
        answer, sources = rag_answer(query)

        return {
            "query": query,
            "answer": answer,
            "sources": sources
        }

    except Exception as e:
        import traceback

        print(traceback.format_exc())

        return {
            "error": str(e)
        }