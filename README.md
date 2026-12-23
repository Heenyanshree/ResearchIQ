# ResearchIQ — AI-Powered Research Assistant

ResearchIQ is an AI-powered research assistant that allows users to upload PDF documents, retrieve relevant information using semantic search, and generate context-aware answers using Retrieval-Augmented Generation (RAG).

The application combines document processing, vector embeddings, similarity search, and a Large Language Model (LLM) to make research documents easier to explore.

## Features

- PDF document upload and text extraction.
- Text cleaning and chunking.
- Semantic embeddings using Sentence Transformers.
- Vector similarity search using FAISS.
- Retrieval-Augmented Generation (RAG).
- AI-generated answers using Google Gemini.
- Source references with PDF filenames and page numbers.
- Persistent vector storage.
- REST API built with FastAPI.
- Docker support.
- Automated tests with pytest.

## Technology Stack

| Component | Technology |
|---|---|
| Language | Python |
| Backend | FastAPI |
| PDF Processing | PyMuPDF |
| Embeddings | Sentence Transformers |
| Embedding Model | all-MiniLM-L6-v2 |
| Vector Database | FAISS |
| LLM | Google Gemini |
| Numerical Processing | NumPy |
| Testing | pytest |
| Code Coverage | pytest-cov |
| Containerization | Docker |

## Architecture

```text
                 PDF Upload
                     |
                     v
              FastAPI Backend
                     |
                     v
              PDF Text Extraction
                  (PyMuPDF)
                     |
                     v
               Text Chunking
             (500 / 50 overlap)
                     |
                     v
             Sentence Transformers
              (384-dimensional)
                     |
                     v
                FAISS Index
                     |
                     v
              Semantic Retrieval
                     |
                     v
              Retrieved Context
                     |
                     v
               Gemini LLM
                     |
                     v
             Contextual Answer
              + Source References
```

## Project Structure

```text
ResearchIQ/
│
├── app/
│   ├── core/
│   ├── services/
│   │   ├── embeddings.py
│   │   ├── llm.py
│   │   ├── rag.py
│   │   ├── text_processing.py
│   │   └── vector_store.py
│   ├── utils/
│   └── main.py
│
├── tests/
│   ├── test_api.py
│   ├── test_embeddings.py
│   ├── test_llm.py
│   ├── test_rag.py
│   ├── test_text_processing.py
│   └── test_vector_store.py
│
├── data/
├── Dockerfile
├── .dockerignore
├── .gitignore
├── requirements.txt
└── README.md
```

## Getting Started

### 1. Clone the repository

```bash
git clone <YOUR_GITHUB_REPOSITORY_URL>
cd ResearchIQ
```

### 2. Create a virtual environment

```bash
python3 -m venv .venv
source .venv/bin/activate
```

### 3. Install dependencies

```bash
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

### 4. Configure the Gemini API key

Create a `.env` file in the project root:

```env
GEMINI_API_KEY=your_gemini_api_key
```

Never commit your `.env` file or expose your API key publicly.

### 5. Run the application

```bash
uvicorn app.main:app --reload
```

The API will be available at:

`http://localhost:8000`

Interactive API documentation:

`http://localhost:8000/docs`

## API Endpoints

| Method | Endpoint | Description |
|---|---|---|
| GET | `/` | Application welcome and status |
| GET | `/health` | Health check |
| POST | `/upload-pdf` | Upload and process a PDF |
| POST | `/search-pdf` | Search relevant PDF chunks |
| POST | `/ask` | Ask questions using RAG |

### Upload a PDF

```bash
curl -X POST \
  -F "file=@sample.pdf" \
  http://localhost:8000/upload-pdf
```

### Search PDF content

```bash
curl -G \
  --data-urlencode "query=What is the main topic?" \
  --data-urlencode "top_k=3" \
  http://localhost:8000/search-pdf
```

An optional `filename` parameter can restrict the search to a particular indexed PDF.

### Ask a question

```bash
curl -G \
  --data-urlencode "question=What are the key findings?" \
  --data-urlencode "top_k=3" \
  http://localhost:8000/ask
```

The response includes the generated answer and available source references.

## Docker Setup

### Build the Docker image

```bash
docker build -t researchiq:1.0 .
```

### Run the container

```bash
docker run --rm \
  -p 8000:8000 \
  --env-file .env \
  -v researchiq-data:/app/data \
  researchiq:1.0
```

The named Docker volume preserves application data across container runs.

## Running Tests

Install testing dependencies:

```bash
python -m pip install pytest pytest-cov
```

Run the test suite:

```bash
python -m pytest
```

Run tests with code coverage:

```bash
python -m pytest --cov=app --cov-report=term
```

### Latest Verified Test Results

| Metric | Result |
|---|---:|
| Total tests | 59 |
| Passed | 59 |
| Failed | 0 |
| Code coverage | 99% |
| Statements | 242 |
| Missed statements | 1 |

Test environment: Python 3.14.4.

## How RAG Works

1. Users upload PDF documents through the FastAPI endpoint.
2. PyMuPDF extracts the document text.
3. Text is divided into chunks of 500 characters with 50 characters of overlap.
4. Sentence Transformers generates normalized 384-dimensional embeddings.
5. FAISS stores and retrieves vectors using similarity search.
6. Relevant document chunks are added to a prompt.
7. Google Gemini generates an answer using the retrieved PDF context.
8. ResearchIQ returns the answer with source references.

## Future Improvements

- Cloud deployment on AWS and Google Cloud.
- Authentication and user management.
- Support for additional document formats.
- Improved retrieval evaluation and relevance tuning.
- Frontend interface.
- Production monitoring and logging.

## Project Goal

ResearchIQ demonstrates practical implementation of Generative AI, Retrieval-Augmented Generation, semantic search, vector databases, API development, testing, and containerization.

It is designed as a hands-on AI engineering portfolio project.