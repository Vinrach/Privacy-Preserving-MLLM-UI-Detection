# RAG Element Extraction with MLLM

A complete Retrieval-Augmented Generation (RAG) system for extracting UI elements from HTML with Multi-Modal Large Language Model (MLLM) analysis and CSS selector generation.

## Overview

This project implements an RAG pipeline that:

1. **Extracts and Preprocesses**: Parses HTML files and extracts clickable elements (inputs, buttons, links, etc.) into structured JSON format
2. **Embeds Elements**: Creates vector embeddings for both page names and individual elements using sentence transformers
3. **Builds Index**: Constructs a FAISS index for fast similarity search across all elements
4. **Retrieves Relevant Elements**: Uses semantic similarity to find the most relevant page and elements for a user query
5. **Analyzes with MLLM**: Sends matched elements to Qwen model for CSS selector generation and detailed analysis

## Key Components

### 1. **embeddings/embedder.py**
- `ElementEmbedder`: Converts HTML elements and queries to vector embeddings
- Handles multiple element categories (inputs, buttons, links, etc.)
- Uses SentenceTransformers for semantic embeddings

### 2. **retriever/retriever.py**
- `ElementRetriever`: Manages FAISS index and element retrieval
- Two-level retrieval:
  - **Page-level**: Find best matching HTML page
  - **Element-level**: Find specific elements within the page
- Keyword-based page matching for improved accuracy

### 3. **llm/qwen_client.py**
- `QwenClient`: Interface to Qwen MLLM API
- Generates detailed prompts with element context
- Produces JSON with CSS selectors and element analysis

### 4. **main.py**
- Complete end-to-end RAG pipeline
- Two modes:
  - `--build`: Initialize knowledge base from JSON files
  - Query mode: Process user queries through the pipeline


## Data Flow Example

```
Input Query:
"From Login page please provide information about 'password'"

↓

Page Matching:
Identified: LoginPage_outerHTML_EN_LC5.5.0

↓

Query Embedding:
"From Login page please provide information about 'password'" 
→ [0.123, -0.456, 0.789, ..., 0.234] (384-dim vector)

↓

Element Retrieval (FAISS):
Top match: password input field (distance: 0.234)

↓

Element Context:
{
  "id": "password",
  "type": "password",
  "name": "password",
  "label_text": "Password",
  "placeholder": " ",
  "html": "<input ... />"
}

↓

MLLM Analysis:
Input → Qwen Model → CSS Selectors + Analysis

↓

Output:
{
  "elements": [{
    "type": "input",
    "text": "Password",
    "css_selector_by_id": "#password",
    "css_selector_by_attribute": "input[name=\"password\"]",
    "css_selector_by_semantic_contextual": null
  }]
}
```

## Configuration

### Embedding Model
- Default: `all-MiniLM-L6-v2` (sentence-transformers)
- Produces 384-dimensional embeddings
- Fast, lightweight, good for semantic similarity

### FAISS Index
- Index Type: `IndexFlatL2` (Euclidean distance)
- Suitable for medium-scale datasets (< 1M embeddings)

### MLLM Model
- Default: `qwen2.5-vl-7b-cpu`
- API Endpoint: `http://localhost:8000/v1/chat/completions`
- Temperature: 0.0 (deterministic output)

## Dependencies

- `beautifulsoup4`: HTML parsing
- `sentence-transformers`: Semantic embeddings
- `faiss-cpu`: Vector similarity search
- `numpy`: Numerical computing
- `requests`: HTTP API calls
- `lxml`: XML/HTML processing

## References

- [FAISS Documentation](https://github.com/facebookresearch/faiss)
- [Sentence Transformers](https://www.sbert.net/)
- [Qwen Models](https://github.com/QwenLM/Qwen)

## License

Internal Research Project - SYNCPILOT Deutschland GmbH & Co.KG

## Author

RAG Element Extraction System for Master Thesis
