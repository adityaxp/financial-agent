# Financial Agent

A multi-agent system for financial analysis and document retrieval, powered by LLMs and equipped with financial tools via Model Context Protocol (MCP).

## Overview

This project implements a sophisticated financial analysis platform featuring:

- **Multi-Agent Architecture**: Specialized agents for analysis, risk assessment, critique, and RAG-based retrieval
- **Financial MCP Server**: Provides tools for financial calculations, trends, forecasts, and visualizations
- **Hybrid Search**: Combines BM25 and vector-based semantic search for document retrieval
- **Graph-Based Orchestration**: Supervisor-coordinated agent workflow using LangGraph
- **API Server**: RESTful endpoints for chat, agent management, document handling, and evaluations

## Installation

### Prerequisites

- Python 3.11 or higher
- pip or conda

### Setup

1. **Clone the repository**:
   ```bash
   git clone https://github.com/adityaxp/financial-agent
   ```

2. **Create a virtual environment** (recommended):
   ```bash
   python -m venv venv
   source venv/bin/activate 
   ```

3. **Install dependencies**:
   ```bash
   pip install -r requirements.txt
   ```

4. **Configure environment variables**:
   Create a `.env` file in the project root with required API keys and settings:
   ```bash
   LLM_API_KEY=your_api_key_here
   MCP_HOST=localhost
   MCP_PORT=5000
   ```

## Usage

### Running the Application

```bash
uvicorn main:app --reload
```



### API Endpoints

#### Chat Endpoint
```bash
POST /api/chat
Content-Type: application/json

{
  "message": "Analyze the financial trends for Q3 2024",
  "context": {}
}
```

#### Agent Management
```bash
GET /api/agents           # List available agents
POST /api/agents          # Create/configure agent
GET /api/agents/{id}      # Get agent details
```

#### Document Management
```bash
POST /api/documents       # Upload document
GET /api/documents        # List documents
GET /api/documents/{id}   # Get document details
DELETE /api/documents/{id} # Delete document
```

#### Evaluations
```bash
POST /api/evaluations     # Create evaluation
GET /api/evaluations      # List evaluations
GET /api/evaluations/{id} # Get evaluation details
```

## Architecture

### Agent Workflow

1. **Supervisor**: Coordinates all agents based on user input
2. **Analyst Agent**: Performs financial analysis on retrieved documents
3. **RAG Agent**: Retrieves relevant financial documents using hybrid search
4. **Risk Agent**: Assesses financial risks and implications
5. **Critic Agent**: Reviews and validates agent outputs

### Retrieval System

- **Hybrid Search**: Combines BM25 (keyword-based) and semantic search (vector-based)
- **Multiple Chunking Strategies**: Agentic, recursive, section-based, and semantic chunking
- **Vector Store**: Chroma database for semantic similarity search

### Financial MCP Tools

- **Forecast Tool**: Generate financial forecasts
- **Ratio Tool**: Calculate financial ratios
- **Trend Tool**: Analyze financial trends
- **Chart Tool**: Generate visualization charts

## Configuration

Edit `core/config.py` to customize:

- LLM model selection and parameters
- API server settings
- MCP server configuration
- Retrieval and chunking strategies
- Logging preferences

## Logging

Logs are stored in the `logs/` directory. Configure logging in `core/logger.py`:

```python
from core.logger import get_logger

logger = get_logger(__name__)
logger.info("Your message here")
```
