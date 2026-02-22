from flask import Flask, request, render_template
import numpy as np
import pandas as pd
import faiss
import torch
from transformers import BertTokenizer, BertModel, RobertaTokenizer, RobertaModel

from config import DATA_DIR, EMBEDDINGS_DIR, DEBUG, PORT

app = Flask(__name__, template_folder='templates')

# Load the cleaned dataset and embeddings
dataset_path = DATA_DIR / "flipkart_com-ecommerce_sample_footwear.csv"
df = pd.read_csv(dataset_path)
print(df['product_name'])

bert_embeddings = np.load(EMBEDDINGS_DIR / "embeddings-version2-footwear.npy")
roberta_embeddings = np.load(EMBEDDINGS_DIR / "embeddings-roberta-footwear.npy")
image_embeddings = np.load(EMBEDDINGS_DIR / "embeddings_matrix_image1.npy")

# Reshape embeddings if they are 3D
if bert_embeddings.ndim == 3:
    bert_embeddings = bert_embeddings.mean(axis=1)
if roberta_embeddings.ndim == 3:
    roberta_embeddings = roberta_embeddings.mean(axis=1)

# Initialize FAISS indices
index_bert = faiss.IndexFlatL2(bert_embeddings.shape[1])
index_bert.add(bert_embeddings)
index_roberta = faiss.IndexFlatL2(roberta_embeddings.shape[1])
index_roberta.add(roberta_embeddings)
index_images = faiss.IndexFlatL2(image_embeddings.shape[1])
index_images.add(image_embeddings)

# Load tokenizers and models
tokenizer_bert = BertTokenizer.from_pretrained('bert-base-uncased')
model_bert = BertModel.from_pretrained('bert-base-uncased')
tokenizer_roberta = RobertaTokenizer.from_pretrained('roberta-base')
model_roberta = RobertaModel.from_pretrained('roberta-base')

def get_embeddings(text, tokenizer, model):
    inputs = tokenizer(text, return_tensors='pt', truncation=True, max_length=512)
    with torch.no_grad():
        outputs = model(**inputs)
    embeddings = outputs.last_hidden_state.mean(dim=1).squeeze()
    norm = torch.norm(embeddings, p=2, dim=-1, keepdim=True)
    normalized_embeddings = embeddings.div(norm)
    return normalized_embeddings.cpu().numpy()

@app.route('/', methods=['GET', 'POST'])
def index():
    if request.method == 'POST':
        query = request.form.get('search_query')
        search_option = request.form.get('search_option')

        tokenizer, model, index_faiss = (
            tokenizer_bert, model_bert, index_bert
        ) if 'bert' in search_option else (
            tokenizer_roberta, model_roberta, index_roberta
        )

        query_embedding = get_embeddings(query, tokenizer, model)
        D, I = index_faiss.search(query_embedding.reshape(1, -1), 5)

        results = []
        for idx in I[0]:
            if idx < len(df):
                # Add text result
                text_result = df.iloc[idx].to_dict()
                text_result['result_type'] = 'text'
                results.append(text_result)

                # If '+image' is in search option, append corresponding image result
                if '+image' in search_option and idx < len(image_embeddings):
                    D_img, I_img = index_images.search(image_embeddings[idx:idx+1], 1)
                    image_idx = I_img[0][0]
                    if image_idx < len(df):
                        image_result = df.iloc[image_idx].to_dict()
                        image_result['result_type'] = 'image'
                        results.append(image_result)

        return render_template('results.html', results=results, query=query)
    else:
        return render_template('index.html')

if __name__ == '__main__':
    app.run(debug=DEBUG, port=PORT)
