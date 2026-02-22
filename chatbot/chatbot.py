import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from config import DATA_DIR, EMBEDDINGS_DIR

import os
import pandas as pd
from transformers import AutoTokenizer, AutoModel
from langchain_community.vectorstores import FAISS
from langchain.docstore.document import Document
from langchain.embeddings.base import Embeddings
from tqdm import tqdm
import numpy as np
import pickle

# Load the Flipkart catalogue sample data
data = pd.read_csv(DATA_DIR / "flipkart_com-ecommerce_sample.csv")
data = data.head(10)

# Convert the data to a list of Document objects
documents = [Document(page_content=str(row.to_dict())) for _, row in data.iterrows()]

# Save the documents to a file
documents_path = EMBEDDINGS_DIR / "documents.pkl"
with open(documents_path, "wb") as f:
    pickle.dump(documents, f)

print("Documents saved successfully.")

# Load the pre-trained model and tokenizer from Hugging Face
model_name = "sentence-transformers/all-MiniLM-L6-v2"
tokenizer = AutoTokenizer.from_pretrained(model_name)
model = AutoModel.from_pretrained(model_name)

# Create a custom embedding class
class HuggingFaceEmbeddings(Embeddings):
    def __init__(self, model_name):
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModel.from_pretrained(model_name)

    def embed_documents(self, texts):
        embeddings = []
        for text in tqdm(texts, desc="Generating embeddings"):
            inputs = self.tokenizer(text, padding=True, truncation=True, return_tensors="pt")
            embedding = self.model(**inputs)['pooler_output']
            embeddings.append(embedding.detach().numpy().flatten())
        return np.array(embeddings)

    def embed_query(self, text):
        inputs = self.tokenizer(text, padding=True, truncation=True, return_tensors="pt")
        embeddings = self.model(**inputs)['pooler_output']
        return embeddings.detach().numpy()

# Create an instance of the custom embedding class
embeddings = HuggingFaceEmbeddings(model_name)

# Generate and save embeddings
document_embeddings = embeddings.embed_documents([doc.page_content for doc in documents])
embeddings_file = EMBEDDINGS_DIR / "embedding-test.npy"
with open(embeddings_file, "wb") as f:
    np.save(f, document_embeddings)

print("Embeddings generated and saved successfully.")

if __name__ == "__main__":
    pass
