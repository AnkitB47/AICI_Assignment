# AICI Challenge: Conversational Q&A Hybrid RAG System

A modular end-to-end Hybrid RAG system that answers questions by jointly reasoning over:
- **Persistent textual knowledge** from the "Permitted Development Rights" PDF
- **Ephemeral, session-specific structured drawing data** provided as JSON

## Architecture

```
┌─────────────┐     ┌─────────────┐     ┌─────────────┐
│  Frontend   │────▶│   Backend   │────▶│   Agent     │
│  (React)    │     │  (FastAPI)  │     │ (LangChain) │
│  Port 3000  │     │  Port 8000  │     │  Port 8001  │
└─────────────┘     └─────────────┘     └─────────────┘
                           │                    │
                           │                    ▼
                    In-memory Sessions    ┌─────────────┐
                    (Ephemeral JSON)      │   FAISS     │
                                          │ VectorStore │
                                          └─────────────┘
```

## Key Features

- **Hybrid RAG**: Combines PDF document retrieval with session objects in a single LLM call
- **Session Management**: Ephemeral JSON objects stored in-memory per user (never in vector DB)
- **JWT Authentication**: Secure user registration and login
- **Structured Responses**: Returns evidence from both sources with assumptions and warnings
- **FAKE_LLM Mode**: Deterministic responses for testing without API calls

## Quick Start

### 1. Prerequisites
- Docker and Docker Compose
- OpenAI API key (for real LLM mode)

### 2. Setup

```bash
# Clone the repository
cd AICI_Assignment


# Make a new .env file and set OPENAI_API_KEY, JWT_SECRET, and any other required variables such as FAKE_LLM=false for production and true for testing.

# Place your PDF in data/pdfs/
# The PDF should be named "Permitted Development Rights" or similar
mkdir -p data/pdfs
# Copy your PDF: cp /path/to/permitted_development_rights.pdf data/pdfs/
```

### 3. Run with Docker

```bash
# Build and start all services
docker compose up --build

# Wait for services to be healthy (check logs)
# First run will build the vector index from the PDF

# Access the application
# Frontend: http://localhost:3000
# Backend API: http://localhost:8000
# Agent API: http://localhost:8001
```

### 4. Verify Indexing

```bash
# Check agent health and index status
curl http://localhost:8001/health
# Should show: "indexed_ok": true, "chunk_count": > 0

# To clear and rebuild vectorstore:
docker compose down -v  # Removes vectorstore volume
docker compose up --build  # Rebuilds index from PDF

# Trigger manual re-indexing (without restarting):
curl -X POST http://localhost:8001/agent/index
```

### 5. Use the Application

1. Open http://localhost:3000
2. Register a new user (any username/password)
3. Paste your JSON objects in the left panel
4. Click "Update Objects"
5. Enter a question in the right panel
6. Click "Ask" and view the answer with evidence

## API Endpoints

### Backend (Port 8000)

| Method | Endpoint | Description |
|--------|----------|-------------|
| POST | `/auth/register` | Register new user |
| POST | `/auth/login` | Login (form data) |
| POST | `/auth/login/json` | Login (JSON body) |
| GET | `/session` | Get current session state |
| PUT | `/session/objects` | Update ephemeral objects |
| POST | `/ask` | Ask a question |
| GET | `/health` | Health check |

### Agent (Port 8001)

| Method | Endpoint | Description |
|--------|----------|-------------|
| POST | `/agent/answer` | Process question with hybrid RAG |
| POST | `/agent/index` | Trigger PDF re-indexing |
| GET | `/health` | Health check |

## Example Questions

### Pure Objects Questions
```
How many objects are in layer 'Walls'?
List all unique layers.
What is the area of the Plot Boundary?
Are there any closed polylines?
```

### Pure Document Questions
```
What is the max rear extension depth for a detached house under Class A?
What are the conditions for permitted development?
Define "principal elevation" according to the document.
```

### Hybrid Questions (Both Sources)
```
Given my drawing has two Highway lines and a Plot Boundary, does anything suggest frontage constraints? Summarize relevant rules and what you can infer from objects.

Based on my Plot Boundary area, am I within the 50% garden coverage limit mentioned in the documents?

Cross-check whether any objects appear forward of a principal elevation (if objects indicate highway + boundary), and explain assumptions.
```

## Sample JSON Objects

```json
[
  {
    "type": "POLYLINE",
    "layer": "Walls",
    "points": [[0, 0], [10, 0], [10, 8], [0, 8], [0, 0]]
  },
  {
    "type": "POLYLINE",
    "layer": "Plot Boundary",
    "points": [[-5, -5], [20, -5], [20, 15], [-5, 15], [-5, -5]]
  },
  {
    "type": "LINE",
    "layer": "Highway",
    "points": [[-10, -5], [30, -5]]
  }
]
```

## Running Tests

```bash
# Install test dependencies
pip install pytest pytest-asyncio httpx

# Run tests with FAKE_LLM mode
cd AICI_Assignment
FAKE_LLM=true pytest tests/ -v
```

### Test Coverage

| Test File | Description |
|-----------|-------------|
| `test_sessions.py` | Session update and object summary |
| `test_hybrid.py` | Hybrid RAG uses both sources |
| `test_validation.py` | Input validation and auth |

## Development

### Local Development (Without Docker)

```bash
# Backend
cd backend
pip install -r requirements.txt
uvicorn app.main:app --reload --port 8000

# Agent (new terminal)
cd agent
pip install -r requirements.txt
uvicorn app.server:app --reload --port 8001

# Frontend (new terminal)
cd frontend
npm install
npm run dev
```

### Environment Variables

| Variable | Description | Default |
|----------|-------------|---------|
| `OPENAI_API_KEY` | OpenAI API key | Required |
| `JWT_SECRET` | JWT signing secret | `dev-secret-key...` |
| `FAKE_LLM` | Use fake LLM for testing | `false` |
| `OPENAI_MODEL` | OpenAI model to use | `gpt-4o-mini` |

## Project Structure

```
AICI_Assignment/
├── frontend/           # React + Vite frontend
│   ├── src/
│   │   ├── App.jsx    # Main application component
│   │   └── index.css  # Styles
│   ├── Dockerfile
│   └── package.json
├── backend/            # FastAPI backend
│   ├── app/
│   │   ├── main.py    # FastAPI app
│   │   ├── auth.py    # JWT authentication
│   │   ├── sessions.py # Session management
│   │   ├── routes.py  # API routes
│   │   └── models.py  # Pydantic models
│   ├── Dockerfile
│   └── requirements.txt
├── agent/              # LangChain RAG agent
│   ├── app/
│   │   ├── server.py  # FastAPI server
│   │   ├── indexing.py # PDF processing
│   │   ├── retrieval.py # Vector search
│   │   ├── prompting.py # LLM prompts
│   │   └── models.py  # Response models
│   ├── Dockerfile
│   └── requirements.txt
├── data/
│   ├── pdfs/          # Place PDF here
│   └── vectorstore/   # FAISS index (auto-created)
├── tests/             # Pytest test suite
├── docker-compose.yml
├── .env.example
└── README.md
```

## How It Works

1. **PDF Indexing**: On startup, the agent loads the PDF, chunks it preserving legal structure (Class A, B, etc.), and embeds into FAISS.

2. **Session Objects**: When you update objects, the backend computes a summary (counts, layers, bounding boxes, polygon areas) and stores in-memory.

3. **Hybrid Query**: When you ask a question:
   - Backend forwards question + objects to Agent
   - Agent retrieves relevant PDF chunks (MMR for diversity)
   - Agent constructs prompt with both sources
   - LLM reasons over combined context
   - Response includes evidence from both sources

4. **Session Updates**: Objects are session-specific and ephemeral. Updating objects immediately affects subsequent queries.

## License

## Evaluation Use Only (License Notice)

This repository is provided **solely for evaluation purposes** as part of an assessment. Use, copying, and execution are permitted only to review the submission.
**Redistribution, commercial use, derivative reuse, and AI/ML training on this code or outputs are prohibited.**
See `LICENSE` for full terms.

