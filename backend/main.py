"""
main.py — FastAPI Application Entry Point
==========================================
This is the starting point of our backend application.

When you run: uvicorn main:app --reload
Python reads this file first. It:
1. Creates the FastAPI application
2. Configures CORS (who can talk to our API)
3. Creates database tables (if they don't exist)
4. Registers all the routers (auth, cases, upload)
5. Sets up the health check endpoint

Think of this file as the "main door" to our backend.
"""

import os
from contextlib import asynccontextmanager
from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles

from app.core.config import settings
from app.core.database import create_all_tables
from app.routers import auth, cases, segmentation, upload


# ---- Startup / Shutdown Lifecycle ----
@asynccontextmanager
async def lifespan(app: FastAPI):
    """
    Code inside the 'async with' block runs at startup.
    Code after 'yield' runs at shutdown.
    """
    print(f"Starting {settings.APP_NAME} v{settings.APP_VERSION}")

    # Create the database tables (users, imaging_cases, analysis_results)
    # This is safe to run every time — it only creates tables if they don't exist
    print("Initializing database tables...")
    create_all_tables()
    print("Database ready.")

    # Create the uploads directory if it doesn't exist
    upload_dir = settings.get_upload_path()
    os.makedirs(upload_dir, exist_ok=True)
    os.makedirs(os.path.join(os.path.dirname(upload_dir), "processed"), exist_ok=True)
    print(f"Upload directory ready: {upload_dir}")

    yield  # Application runs here

    print("Shutting down application.")


# ---- Create the FastAPI Application ----
app = FastAPI(
    title=settings.APP_NAME,
    version=settings.APP_VERSION,
    description="""
## Artery Segmentation and Stenosis Detection API

A medical image analysis system for artery segmentation and stenosis detection.

### Features
- ✅ User registration and authentication (JWT)
- ✅ Medical image upload
- ✅ Case management
- ✅ Basic image preprocessing pipeline
- ✅ Optional artery segmentation inference (requires a trained checkpoint)
- 🔲 Stenosis detection (Milestone 3+)

### Authentication
Most endpoints require a JWT token. Use `/api/auth/login` to get a token,
then include it in the `Authorization: Bearer <token>` header.
    """,
    lifespan=lifespan,
    docs_url="/docs",       # Swagger UI — visit /docs
    redoc_url="/redoc",     # ReDoc — alternative API documentation
)


# ---- CORS Configuration ----
# CORS = Cross-Origin Resource Sharing
# This allows our React frontend (running on port 5173) to communicate
# with our FastAPI backend (running on its configured port).
# Without this, the browser would block the requests for security reasons.
app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        settings.FRONTEND_URL,       # http://localhost:5173 (React dev server)
        "http://localhost:3000",     # Alternative React port
        "http://127.0.0.1:5173",
        "http://127.0.0.1:3000",
    ],
    allow_credentials=True,          # Allow cookies and auth headers
    allow_methods=["*"],             # Allow GET, POST, PUT, DELETE, PATCH, OPTIONS
    allow_headers=["*"],             # Allow Authorization, Content-Type, etc.
)


# ---- Register All Routers ----
# Each router handles a group of related endpoints
app.include_router(auth.router)     # /api/auth/register, /api/auth/login, etc.
app.include_router(cases.router)    # /api/cases, /api/cases/{id}, etc.
app.include_router(upload.router)   # /api/upload/case
app.include_router(segmentation.router)  # /api/segmentation/predict


# ---- Serve Uploaded Files Statically ----
# This allows the frontend to display uploaded images
# Access them at: /uploads/filename.png
uploads_path = settings.get_upload_path()
if os.path.exists(uploads_path):
    app.mount("/uploads", StaticFiles(directory=uploads_path), name="uploads")


# ---- Health Check Endpoint ----
@app.get("/health", tags=["Health"])
def health_check():
    """
    Simple health check endpoint.
    Returns 200 OK if the API is running.
    Test it by visiting: /health
    """
    return {
        "status": "ok",
        "version": settings.APP_VERSION,
        "message": f"{settings.APP_NAME} is running successfully."
    }


@app.get("/", tags=["Root"])
def root(request: Request):
    """Root endpoint — redirects to documentation."""
    base_url = str(request.base_url).rstrip("/")
    return {
        "message": f"Welcome to {settings.APP_NAME}",
        "version": settings.APP_VERSION,
        "documentation": f"{base_url}/docs",
        "health": f"{base_url}/health"
    }
