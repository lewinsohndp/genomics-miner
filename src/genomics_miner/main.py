"""FastAPI application entry point."""

from contextlib import asynccontextmanager

import uvicorn
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from genomics_miner.api.routes import router
from genomics_miner.config import settings


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Lifespan context manager for startup and shutdown events."""
    # Startup
    print("Starting Genomics Miner API...")
    print(f"Search LLM: {settings.search_llm_provider}/{settings.search_llm_model}")
    print(f"Screen LLM: {settings.screen_llm_provider}/{settings.screen_llm_model}")
    print(f"Rank LLM: {settings.rank_llm_provider}/{settings.rank_llm_model}")
    yield
    # Shutdown
    print("Shutting down Genomics Miner API...")


app = FastAPI(
    title="Genomics Dataset Miner API",
    description="LLM-powered discovery and ranking of single-cell genomics datasets",
    version="0.1.0",
    lifespan=lifespan,
)

# Add CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Include API routes
app.include_router(router, prefix="/api/v1")


@app.get("/")
async def root():
    """Root endpoint."""
    return {
        "message": "Genomics Dataset Miner API",
        "version": "0.1.0",
        "docs": "/docs",
    }


def run():
    """Run the FastAPI server."""
    uvicorn.run(
        "genomics_miner.main:app",
        host="0.0.0.0",
        port=8000,
        reload=True,
    )


if __name__ == "__main__":
    run()
