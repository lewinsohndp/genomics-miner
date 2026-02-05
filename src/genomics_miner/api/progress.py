"""Progress tracking for search operations."""

import time
from typing import Any, Callable, Optional
from uuid import uuid4

# In-memory progress store (in production, use Redis or similar)
_progress_store: dict[str, dict[str, Any]] = {}


class ProgressTracker:
    """Tracks progress of search operations."""

    def __init__(self, search_id: Optional[str] = None):
        """Initialize progress tracker with optional search ID."""
        self.search_id = search_id or str(uuid4())
        self.start_time = time.time()
        self._initialize_progress()

    def _initialize_progress(self):
        """Initialize progress state."""
        _progress_store[self.search_id] = {
            "stage": "initializing",
            "message": "Starting search...",
            "progress": 0.0,
            "details": {},
            "start_time": self.start_time,
            "current_time": self.start_time,
        }

    def update(
        self,
        stage: str,
        message: str,
        progress: float,
        details: Optional[dict[str, Any]] = None,
    ):
        """Update progress."""
        _progress_store[self.search_id].update(
            {
                "stage": stage,
                "message": message,
                "progress": min(100.0, max(0.0, progress)),
                "details": details or {},
                "current_time": time.time(),
            }
        )

    def get_progress(self) -> dict[str, Any]:
        """Get current progress."""
        if self.search_id not in _progress_store:
            return {
                "stage": "unknown",
                "message": "Progress not found",
                "progress": 0.0,
                "details": {},
            }
        
        progress = _progress_store[self.search_id].copy()
        elapsed = progress["current_time"] - progress["start_time"]
        progress["elapsed_seconds"] = elapsed
        return progress

    def complete(self, message: str = "Search completed"):
        """Mark progress as complete."""
        self.update("completed", message, 100.0)

    def error(self, error_message: str):
        """Mark progress as error."""
        self.update("error", f"Error: {error_message}", 0.0)


def get_progress(search_id: str) -> Optional[dict[str, Any]]:
    """Get progress for a search ID."""
    if search_id not in _progress_store:
        return None
    
    progress = _progress_store[search_id].copy()
    elapsed = progress["current_time"] - progress["start_time"]
    progress["elapsed_seconds"] = elapsed
    return progress


def cleanup_progress(search_id: str):
    """Remove progress entry (cleanup after completion)."""
    _progress_store.pop(search_id, None)
