# Pharma Innovation Agents - React UI Integration

This document describes the integration between the React UI and the FastAPI backend.

## Architecture Overview

The system consists of:

- **Backend**: FastAPI application with LangGraph orchestration
- **Frontend**: React + TypeScript + Vite application
- **Database**: Qdrant vector database
- **LLM**: Ollama with Llama3.1 model

## Integration Changes Made

### 1. Docker Configuration

- Created `ui/Dockerfile` for containerized React app deployment
- Created `ui/nginx.conf` for nginx configuration with client-side routing
- Updated `docker-compose.yml` to properly configure UI service

### 2. API Integration

- Updated API types in `ui/src/types/api.ts` to match backend response format
- Modified `ui/src/api/services.ts` to use FormData for backend compatibility
- Added CORS middleware to FastAPI backend in `backend/app/api.py`

### 3. Environment Configuration

- Set `VITE_API_URL=http://localhost:8000` in docker-compose for UI service
- Added CORS origins for localhost:8501, ui:8501, and localhost:3000

## Running the Application

### Using Docker Compose (Recommended)

```bash
# Start all services
docker-compose up --build

# Access the application
# UI: http://localhost:8501
# API: http://localhost:8000
# API Docs: http://localhost:8000/docs
```

### Development Mode

```bash
# Backend
cd backend
pip install -r requirements.txt
uvicorn app.api:api --host 0.0.0.0 --port 8000 --reload

# Frontend
cd ui
npm install
npm run dev
```

## API Endpoints

- `GET /health` - Health check
- `POST /run` - Execute pharma innovation query
- `GET /download/pdf` - Download PDF report
- `GET /download/xlsx` - Download Excel report

## Key Features

- **Query Builder**: Interactive form for pharma innovation queries
- **Results Dashboard**: Multi-tab interface showing different data sources
- **Download Reports**: PDF and Excel report generation
- **Real-time Updates**: Live status updates during query execution
- **Responsive Design**: Mobile-friendly interface

## Troubleshooting

### Common Issues

1. **CORS Errors**: Ensure backend CORS middleware is properly configured
2. **API Connection**: Check that VITE_API_URL points to correct backend URL
3. **Build Errors**: Ensure all dependencies are installed (`npm install`)

### Logs

```bash
# View all service logs
docker-compose logs -f

# View specific service logs
docker-compose logs -f ui
docker-compose logs -f api
```
