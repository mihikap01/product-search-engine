# Product Search Engine

## What This Does

A semantic product search engine that uses BERT and RoBERTa transformer embeddings with FAISS vector similarity to search a Flipkart e-commerce catalog of approximately 3,000 footwear products. Instead of keyword matching, the engine encodes product descriptions and user queries into dense 768-dimensional vectors and retrieves the most semantically similar products in sub-millisecond time. The project also includes a conversational chatbot powered by LangChain with support for HuggingFace or OpenAI backends.

## How It Works

The system is built around a two-phase architecture: offline embedding generation and online similarity search.

**Offline Phase -- Embedding Generation**

Product names and descriptions from the Flipkart CSV catalog are encoded into 768-dimensional dense vectors using two transformer models:

- **BERT** (`bert-base-uncased`): Tokenizes product text, passes it through the BERT encoder, and extracts the `[CLS]` token representation as the product embedding.
- **RoBERTa** (`roberta-base`): Same process using the RoBERTa architecture, which uses dynamic masking and byte-pair encoding for potentially better semantic capture.
- **Image embeddings**: Product images are separately encoded into embedding vectors for visual similarity search.

All embeddings are saved as `.npy` files and loaded into three separate FAISS `IndexFlatL2` indices (BERT, RoBERTa, and image).

**Online Phase -- Query and Retrieval**

1. The user submits a natural language query (e.g., "comfortable running shoes") and selects a search mode (BERT, RoBERTa, or combined).
2. The query is tokenized and encoded using the same transformer model to produce a query embedding.
3. FAISS performs an L2 nearest-neighbor search against the precomputed index and returns the top 5 most similar products.
4. In combined ("+image") mode, both text-matched and image-matched products are returned for each result.

**Chatbot**

The chatbot uses a LangChain `ConversationalRetrievalChain` backed by the FAISS vector store. It supports two embedding backends:

- **HuggingFace**: Uses `sentence-transformers` models locally with no API key required.
- **OpenAI**: Uses OpenAI embedding and chat models when `OPENAI_API_KEY` is configured.

The chatbot maintains conversation history and can answer multi-turn questions about products in the catalog.

## Sample Output

**Web Search**

```
Query: "comfortable running shoes"
Search option: BERT

Results:
1. Nike Air Zoom Pegasus - Running Shoes - $89.99
2. Adidas Ultraboost 21 - Sports Running Shoes - $112.00
3. Puma Velocity Nitro - Lightweight Running - $75.50
4. Reebok Floatride Energy - Cushioned Running - $92.00
5. New Balance Fresh Foam - Comfortable Running - $84.99
```

**Chatbot**

```
User: What running shoes do you have under $100?
Bot: Based on the catalog, here are running shoes under $100:
     - Nike Air Zoom Pegasus ($89.99)
     - Puma Velocity Nitro ($75.50)
     - New Balance Fresh Foam ($84.99)
```

## Quick Start

```bash
# Install dependencies and set up the environment
./setup.sh

# Run the search engine
python app.py

# Run the chatbot (optional)
python chatbot/flask_chatbot.py
```

The search engine will be available at `http://localhost:5000` by default.

### Prerequisites

- Python 3.8+
- pip

## Configuration

Configuration is managed through `config.py` and environment variables loaded from a `.env` file.

| Variable         | Description                            | Default   |
|------------------|----------------------------------------|-----------|
| `FLASK_DEBUG`    | Enable Flask debug mode                | `False`   |
| `PORT`           | Port for the Flask app                 | `5000`    |
| `OPENAI_API_KEY` | OpenAI API key (optional, for chatbot) | --        |

The chatbot supports two backends. Set `OPENAI_API_KEY` to use OpenAI models, or leave it unset to default to HuggingFace sentence-transformers.

### Dependencies

Key libraries: flask, numpy, pandas, faiss-cpu, torch, transformers, langchain, openai, python-dotenv

All dependencies are listed in `requirements.txt`.

## Project Structure

```
product-search-engine/
├── config.py                        # DATA_DIR, EMBEDDINGS_DIR, OPENAI_API_KEY, DEBUG, PORT
├── data/                            # Flipkart product catalog CSVs
├── embeddings/                      # Precomputed .npy embedding files
├── app.py                           # Flask search engine (BERT + RoBERTa + FAISS)
├── templates/
│   ├── index.html                   # Search form
│   └── results.html                 # Search results display
├── chatbot/
│   ├── chatbot.py                   # Generate embeddings (HuggingFace sentence-transformers)
│   ├── flask_chatbot.py             # Conversational chatbot Flask app
│   └── templates/index.html         # Chatbot interface
├── utils/
│   └── filter_dataset.py            # Dataset cleaning and filtering
├── requirements.txt
└── setup.sh
```

### Key Directories

- **data/** -- Flipkart product catalog CSV files containing product names, descriptions, prices, and image URLs. Used as the search corpus.
- **embeddings/** -- Precomputed `.npy` embedding files for the product catalog. Generated during the offline embedding phase and loaded into FAISS indices at runtime.
- **chatbot/** -- Standalone chatbot application with its own Flask server and templates. Uses LangChain for conversational retrieval over the product catalog.
- **utils/** -- Data preprocessing utilities for cleaning and subsetting the product catalog.
- **templates/** -- HTML templates for the main search form and results display with product cards.
