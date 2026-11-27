"""DK Music Studio — Server Entrypoint."""
import uvicorn

from backend.app import app

if __name__ == "__main__":
    uvicorn.run(app, host="127.0.0.1", port=7860, log_level="info")
