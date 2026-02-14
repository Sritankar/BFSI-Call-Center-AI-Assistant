"""
FastAPI REST API for BFSI AI Assistant
Provides HTTP endpoint for production deployment
"""

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
from typing import Optional
import uvicorn
from loguru import logger

from orchestrator import BFSIAssistant


# Request/Response Models
class QueryRequest(BaseModel):
    query: str = Field(..., min_length=1, max_length=500, description="User query")
    session_id: Optional[str] = Field(None, description="Session ID for tracking")


class QueryResponse(BaseModel):
    response: str = Field(..., description="Assistant's response")
    tier_used: str = Field(..., description="Which tier generated the response")
    confidence: float = Field(..., description="Confidence score (0-1)")
    safe: bool = Field(..., description="Whether response passed safety checks")
    session_id: Optional[str] = Field(None, description="Session ID")


class HealthResponse(BaseModel):
    status: str
    message: str


# Initialize FastAPI app
app = FastAPI(
    title="BFSI AI Assistant API",
    description="AI-powered call center assistant for Banking, Financial Services, and Insurance",
    version="1.0.0"
)

# Add CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # Configure appropriately for production
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Initialize assistant (singleton)
assistant = None


@app.on_event("startup")
async def startup_event():
    """Initialize the assistant on startup."""
    global assistant
    logger.info("Initializing BFSI AI Assistant...")
    try:
        assistant = BFSIAssistant()
        logger.info("Assistant initialized successfully")
    except Exception as e:
        logger.error(f"Failed to initialize assistant: {e}")
        raise


@app.get("/", response_model=HealthResponse)
async def root():
    """Root endpoint."""
    return {
        "status": "online",
        "message": "BFSI AI Assistant API is running"
    }


@app.get("/health", response_model=HealthResponse)
async def health_check():
    """Health check endpoint."""
    if assistant is None:
        raise HTTPException(status_code=503, detail="Assistant not initialized")
    
    return {
        "status": "healthy",
        "message": "All systems operational"
    }


@app.post("/query", response_model=QueryResponse)
async def process_query(request: QueryRequest):
    """
    Process a user query and return response.
    
    Args:
        request: Query request with user input
        
    Returns:
        Query response with assistant's answer
    """
    if assistant is None:
        raise HTTPException(status_code=503, detail="Assistant not initialized")
    
    try:
        logger.info(f"API request: {request.query[:50]}...")
        
        # Process query through assistant
        result = assistant.process_query(request.query)
        
        # Build response
        response = QueryResponse(
            response=result['response'],
            tier_used=result['tier_used'],
            confidence=result['confidence'],
            safe=result['safe'],
            session_id=request.session_id
        )
        
        logger.info(f"API response: {result['tier_used']} (confidence: {result['confidence']:.2f})")
        return response
    
    except Exception as e:
        logger.error(f"Error processing query: {e}")
        raise HTTPException(status_code=500, detail=f"Error processing query: {str(e)}")


@app.post("/index-knowledge-base")
async def index_knowledge_base():
    """
    Reindex the knowledge base.
    Should be called after updating knowledge base documents.
    """
    if assistant is None:
        raise HTTPException(status_code=503, detail="Assistant not initialized")
    
    try:
        logger.info("Reindexing knowledge base...")
        assistant.rag.index_knowledge_base()
        return {"status": "success", "message": "Knowledge base reindexed successfully"}
    
    except Exception as e:
        logger.error(f"Error indexing knowledge base: {e}")
        raise HTTPException(status_code=500, detail=f"Error indexing: {str(e)}")


if __name__ == "__main__":
    # Run the API server
    uvicorn.run(
        "api_server:app",
        host="0.0.0.0",
        port=8000,
        reload=False,
        log_level="info"
    )
