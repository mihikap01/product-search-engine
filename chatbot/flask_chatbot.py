import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from config import DATA_DIR, EMBEDDINGS_DIR, DEBUG, PORT

from flask import Flask, render_template, request, jsonify
from langchain_community.vectorstores import FAISS
from langchain.chains import ConversationalRetrievalChain
from langchain.memory import ConversationBufferMemory
from langchain_community.llms import HuggingFacePipeline
from transformers import pipeline
import numpy as np
import pickle

app = Flask(__name__)

# Load the pre-generated embeddings
with open(EMBEDDINGS_DIR / "embedding-test.npy", "rb") as f:
    document_embeddings = np.load(f)

# Load the documents from the saved file
with open(EMBEDDINGS_DIR / "documents.pkl", "rb") as f:
    documents = pickle.load(f)

# Create a list of tuples containing the text and embeddings
texts = [(doc.page_content, embedding) for doc, embedding in zip(documents, document_embeddings)]

# Create a FAISS vector store from the text embeddings
vector_store = FAISS.from_embeddings(texts, document_embeddings)

# Create a ConversationBufferMemory to store conversation history
memory = ConversationBufferMemory(memory_key="chat_history", return_messages=True)

# Create a question-answering pipeline
model_name = "sentence-transformers/all-MiniLM-L6-v2"
qa_pipeline = pipeline("question-answering", model=model_name)

# Create a ConversationalRetrievalChain for question answering
qa = ConversationalRetrievalChain.from_llm(HuggingFacePipeline(pipeline=qa_pipeline), vector_store.as_retriever(), memory=memory)

@app.route("/")
def home():
    return render_template("index.html")

@app.route("/chat", methods=["POST"])
def chat():
    query = request.json["query"]
    response = qa({"question": query})
    print(response['answer'])
    return jsonify({"answer": response["answer"]})

if __name__ == "__main__":
    app.run(debug=DEBUG, port=PORT)
