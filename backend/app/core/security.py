"""
security.py — Password Hashing and JWT Token Management
=========================================================
This file handles two critical security tasks:

1. PASSWORD HASHING
   When a user registers, we NEVER save their actual password.
   We run it through bcrypt (a one-way mathematical function) to create
   a "hash" — a scrambled version that cannot be reversed back to the
   original password. When they log in, we hash what they typed and
   compare it to the stored hash.

2. JWT TOKENS (JSON Web Tokens)
   After a user logs in, we give them a "token" — a digitally signed
   string that proves they are logged in. The frontend stores this token
   and sends it with every API request. The backend checks the token's
   signature to verify it's genuine and hasn't been tampered with.
   This is like a stamped ticket that gets checked at the door.
"""

from datetime import datetime, timedelta, timezone
from typing import Optional

import bcrypt
from jose import JWTError, jwt

from app.core.config import settings


# ---- Password Hashing ----
# Use the bcrypt library directly so we do not depend on Passlib's backend
# compatibility quirks across bcrypt releases.
def hash_password(plain_password: str) -> str:
    """
    Convert a plain-text password into a bcrypt hash.
    Example: "mypassword123" → "$2b$12$..."
    The hash is different every time due to a random 'salt'.
    """
    password_bytes = plain_password.encode("utf-8")
    salt = bcrypt.gensalt(rounds=12)
    return bcrypt.hashpw(password_bytes, salt).decode("utf-8")


def verify_password(plain_password: str, hashed_password: str) -> bool:
    """
    Check if the typed password matches the stored hash.
    Returns True if they match, False otherwise.
    We NEVER decrypt — we re-hash and compare.
    """
    try:
        return bcrypt.checkpw(
            plain_password.encode("utf-8"),
            hashed_password.encode("utf-8")
        )
    except ValueError:
        return False


# ---- JWT Token Creation ----
def create_access_token(data: dict, expires_delta: Optional[timedelta] = None) -> str:
    """
    Create a JWT login token.

    The token contains:
    - 'sub': the user's email (the subject of the token)
    - 'exp': an expiry timestamp (token becomes invalid after this)

    The token is signed with our SECRET_KEY so the backend can verify
    it hasn't been modified by anyone.

    Args:
        data: A dictionary, typically {"sub": user_email}
        expires_delta: How long until the token expires (default: 30 minutes)

    Returns:
        A JWT string like "eyJhbGci..."
    """
    to_encode = data.copy()

    if expires_delta:
        expire = datetime.now(timezone.utc) + expires_delta
    else:
        expire = datetime.now(timezone.utc) + timedelta(
            minutes=settings.ACCESS_TOKEN_EXPIRE_MINUTES
        )

    to_encode.update({"exp": expire})

    # Sign the token with our secret key
    encoded_jwt = jwt.encode(
        to_encode,
        settings.SECRET_KEY,
        algorithm=settings.ALGORITHM
    )
    return encoded_jwt


def decode_access_token(token: str) -> Optional[dict]:
    """
    Decode and verify a JWT token.

    If the token is valid and not expired, returns the payload dictionary.
    If the token is invalid, expired, or tampered with, returns None.

    Args:
        token: The JWT string received from the frontend

    Returns:
        Dictionary with token claims (e.g., {"sub": "user@email.com"})
        or None if the token is invalid.
    """
    try:
        payload = jwt.decode(
            token,
            settings.SECRET_KEY,
            algorithms=[settings.ALGORITHM]
        )
        return payload
    except JWTError:
        return None
