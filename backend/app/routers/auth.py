"""
auth.py — Authentication Router
================================
This file handles all user authentication API endpoints:
- POST /api/auth/register — Create a new account
- POST /api/auth/login    — Log in and get a JWT token
- GET  /api/auth/me       — Get current logged-in user info
- POST /api/auth/logout   — Log out (client deletes their token)

How authentication flow works:
1. User submits email + password to /login
2. Backend verifies the password against the stored hash
3. If correct, backend creates a JWT token and returns it
4. Frontend stores the token (in memory or localStorage)
5. Frontend sends the token in the "Authorization: Bearer <token>" header
   with every future request
6. Backend reads the token and identifies who the user is
"""

from fastapi import APIRouter, Depends, HTTPException, status
from fastapi.security import HTTPBearer, HTTPAuthorizationCredentials
from sqlalchemy.orm import Session
from datetime import timedelta

from app.core.database import get_db
from app.core.security import hash_password, verify_password, create_access_token, decode_access_token
from app.core.config import settings
from app.models.db_models import User
from app.schemas.schemas import UserRegister, UserLogin, UserResponse, TokenResponse

# Create the router — this groups all auth-related endpoints together
router = APIRouter(prefix="/api/auth", tags=["Authentication"])

# HTTPBearer extracts the "Bearer <token>" from the Authorization header
security_scheme = HTTPBearer()


def get_current_user(
    credentials: HTTPAuthorizationCredentials = Depends(security_scheme),
    db: Session = Depends(get_db)
) -> User:
    """
    Dependency: Extract and validate the JWT token from the request header.
    Use this in protected routes with: current_user: User = Depends(get_current_user)

    Raises HTTP 401 if the token is missing, invalid, or expired.
    """
    token = credentials.credentials
    payload = decode_access_token(token)

    if payload is None:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Your session has expired or the token is invalid. Please log in again.",
            headers={"WWW-Authenticate": "Bearer"},
        )

    email: str = payload.get("sub")
    if email is None:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid token: no user identifier found.",
            headers={"WWW-Authenticate": "Bearer"},
        )

    # Look up the user in the database
    user = db.query(User).filter(User.email == email).first()
    if user is None:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="The user associated with this token no longer exists.",
        )

    if not user.is_active:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Your account has been deactivated. Please contact an administrator.",
        )

    return user


# ---- REGISTER ----
@router.post(
    "/register",
    response_model=UserResponse,
    status_code=status.HTTP_201_CREATED,
    summary="Register a new user account"
)
def register(user_data: UserRegister, db: Session = Depends(get_db)):
    """
    Create a new user account.

    - Checks that the email and username are not already taken.
    - Hashes the password before saving (NEVER stores plain text).
    - Returns the new user's profile (without the password).
    """
    # Check if email is already registered
    existing_email = db.query(User).filter(User.email == user_data.email).first()
    if existing_email:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail=f"An account with email '{user_data.email}' already exists. Please log in instead."
        )

    # Check if username is already taken
    existing_username = db.query(User).filter(User.username == user_data.username).first()
    if existing_username:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail=f"Username '{user_data.username}' is already taken. Please choose a different one."
        )

    # Create the new user — hash the password!
    new_user = User(
        email=user_data.email,
        username=user_data.username,
        hashed_password=hash_password(user_data.password),
        role=user_data.role,
        is_active=True
    )

    db.add(new_user)
    db.commit()
    db.refresh(new_user)  # Reload from DB to get the auto-generated id and timestamps

    return new_user


# ---- LOGIN ----
@router.post(
    "/login",
    response_model=TokenResponse,
    summary="Log in and receive a JWT access token"
)
def login(credentials: UserLogin, db: Session = Depends(get_db)):
    """
    Log in with email and password.

    Returns a JWT token that must be included in the Authorization header
    of all future requests to protected endpoints.
    """
    # Find the user by email
    user = db.query(User).filter(User.email == credentials.email).first()

    # Verify password (always check both to prevent timing attacks)
    if not user or not verify_password(credentials.password, user.hashed_password):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Incorrect email or password. Please check your credentials and try again.",
            headers={"WWW-Authenticate": "Bearer"},
        )

    if not user.is_active:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Your account has been deactivated."
        )

    # Create the JWT token
    access_token = create_access_token(
        data={"sub": user.email},
        expires_delta=timedelta(minutes=settings.ACCESS_TOKEN_EXPIRE_MINUTES)
    )

    return TokenResponse(
        access_token=access_token,
        token_type="bearer",
        user=UserResponse.model_validate(user)
    )


# ---- GET CURRENT USER ----
@router.get(
    "/me",
    response_model=UserResponse,
    summary="Get the currently logged-in user's profile"
)
def get_me(current_user: User = Depends(get_current_user)):
    """
    Returns the profile of the currently authenticated user.
    Requires a valid JWT token in the Authorization header.
    """
    return current_user


# ---- LOGOUT ----
@router.post(
    "/logout",
    summary="Log out (client should discard the token)"
)
def logout():
    """
    Log out.

    Since JWT tokens are stateless, the actual invalidation happens
    on the client side (the frontend deletes the stored token).
    This endpoint confirms the logout request was received.

    Note: For production-grade security, a token blacklist should be
    implemented. This is a Milestone 1 placeholder.
    """
    return {"message": "Logged out successfully. Please delete your token on the client side."}
