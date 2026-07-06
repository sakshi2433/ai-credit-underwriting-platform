# api/auth.py
"""
Layer 5: JWT Authentication + Role-Based Access Control

Why authentication matters in a credit underwriting system:
  Loan data is among the most sensitive PII a company holds.
  Without auth, anyone with the API URL can:
    - Score unlimited applicants (model extraction attack)
    - Read audit logs (GDPR/DPDP violation)
    - Override decisions (fraud)

Four roles, each with different access:
  APPLICANT    — submit own application, view own status and explanation
  LOAN_OFFICER — view assigned applications, submit manual review decisions
  RISK_ANALYST — read-only access to all data, metrics, drift reports
  ADMIN        — full access including model management and user admin

Design: stateless JWT (no session store needed).
  The token carries the role — no DB lookup on every request.
  Expiry enforced client-side and server-side.
  In production: refresh tokens + Redis token blacklist for logout.
"""

import os
import json
from datetime import datetime, timedelta, timezone
from typing import Optional
from enum import Enum

from fastapi import Depends, HTTPException, status
from fastapi.security import HTTPBearer, HTTPAuthorizationCredentials
import jwt
from passlib.context import CryptContext
from pydantic import BaseModel

# ── Config ────────────────────────────────────────────────────────────────────
# In production: load from environment variables / secrets manager.
# Never hardcode secrets in source — these are dev defaults only.

SECRET_KEY = os.getenv("JWT_SECRET_KEY", "dev-secret-change-in-production")
ALGORITHM = "HS256"
ACCESS_TOKEN_EXPIRE_MINUTES = int(os.getenv("JWT_EXPIRE_MINUTES", "60"))

pwd_context = CryptContext(schemes=["bcrypt"], deprecated="auto")
bearer_scheme = HTTPBearer()


# ── Roles ─────────────────────────────────────────────────────────────────────

class Role(str, Enum):
    APPLICANT    = "applicant"
    LOAN_OFFICER = "loan_officer"
    RISK_ANALYST = "risk_analyst"
    ADMIN        = "admin"


# Role hierarchy: what each role can do
# Format: {role: set of permitted actions}
ROLE_PERMISSIONS: dict[str, set[str]] = {
    Role.APPLICANT: {
        "application:submit",       # POST /apply
        "application:view_own",     # GET /application/{id} — own only
        "explanation:view_own",     # GET /explanation/{id} — own only
    },
    Role.LOAN_OFFICER: {
        "application:view_all",     # GET /application/{id} — any
        "application:list",         # GET /applications
        "explanation:view_all",     # GET /explanation/{id} — any
        "review:submit",            # POST /manual-review
        "review:view",              # GET /manual-review/{id}
    },
    Role.RISK_ANALYST: {
        "application:view_all",
        "application:list",
        "explanation:view_all",
        "audit:view",               # GET /audit/{id}
        "metrics:view",             # GET /metrics
        "drift:view",               # GET /drift
        "review:view",
    },
    Role.ADMIN: {
        "application:view_all",
        "application:list",
        "explanation:view_all",
        "audit:view",
        "audit:export",             # GET /audit/export
        "metrics:view",
        "drift:view",
        "drift:configure",          # POST /drift/config
        "review:submit",
        "review:view",
        "model:view",               # GET /model/versions
        "model:promote",            # POST /model/promote
        "user:manage",              # POST /users, DELETE /users/{id}
        "rules:configure",          # POST /rules/config
    },
}


# ── Token schemas ─────────────────────────────────────────────────────────────

class TokenData(BaseModel):
    user_id: str
    role: Role
    email: str
    exp: Optional[datetime] = None


class UserInDB(BaseModel):
    user_id: str
    email: str
    role: Role
    hashed_password: str
    is_active: bool = True


class LoginRequest(BaseModel):
    email: str
    password: str


class TokenResponse(BaseModel):
    access_token: str
    token_type: str = "bearer"
    role: str
    expires_in: int


# ── Simulated user store ──────────────────────────────────────────────────────
# In production: SQLAlchemy Users table (see db/models.py).
# Passwords shown here are bcrypt hashes of "password123" for dev.

_FAKE_USERS_DB: dict[str, UserInDB] = {
    "applicant@example.com": UserInDB(
        user_id="USR001",
        email="applicant@example.com",
        role=Role.APPLICANT,
        hashed_password=pwd_context.hash("password123"),
    ),
    "officer@example.com": UserInDB(
        user_id="USR002",
        email="officer@example.com",
        role=Role.LOAN_OFFICER,
        hashed_password=pwd_context.hash("password123"),
    ),
    "analyst@example.com": UserInDB(
        user_id="USR003",
        email="analyst@example.com",
        role=Role.RISK_ANALYST,
        hashed_password=pwd_context.hash("password123"),
    ),
    "admin@example.com": UserInDB(
        user_id="USR004",
        email="admin@example.com",
        role=Role.ADMIN,
        hashed_password=pwd_context.hash("password123"),
    ),
}


# ── Token creation ────────────────────────────────────────────────────────────

def create_access_token(user: UserInDB) -> str:
    """
    Create a signed JWT containing user_id, email, and role.

    Why include role in the token?
      Avoids a DB lookup on every request. The role is signed into the
      token so it cannot be tampered with. If a user's role changes,
      their current tokens remain valid until expiry — acceptable for
      60-minute tokens. For instant revocation, add a Redis blacklist.
    """
    expire = datetime.now(timezone.utc) + timedelta(minutes=ACCESS_TOKEN_EXPIRE_MINUTES)
    payload = {
        "sub":     user.user_id,
        "email":   user.email,
        "role":    user.role.value,
        "exp":     expire,
        "iat":     datetime.now(timezone.utc),
    }
    return jwt.encode(payload, SECRET_KEY, algorithm=ALGORITHM)


def decode_token(token: str) -> TokenData:
    """
    Decode and validate a JWT. Raises HTTPException on any failure.

    Failure modes handled:
      - Expired token       → 401 with clear message (client should refresh)
      - Invalid signature   → 401 (tampered token)
      - Missing fields      → 401 (malformed token)
      - Unknown role        → 401 (shouldn't happen but defensive)
    """
    credentials_exception = HTTPException(
        status_code=status.HTTP_401_UNAUTHORIZED,
        detail="Invalid or expired token. Please log in again.",
        headers={"WWW-Authenticate": "Bearer"},
    )
    try:
        payload = jwt.decode(token, SECRET_KEY, algorithms=[ALGORITHM])
        user_id: str = payload.get("sub")
        email: str = payload.get("email")
        role_str: str = payload.get("role")

        if not user_id or not role_str:
            raise credentials_exception

        role = Role(role_str)
        return TokenData(user_id=user_id, role=role, email=email)

    except jwt.ExpiredSignatureError:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Token has expired. Please log in again.",
            headers={"WWW-Authenticate": "Bearer"},
        )
    except (jwt.InvalidTokenError, ValueError):
        raise credentials_exception


# ── FastAPI dependencies ──────────────────────────────────────────────────────

def get_current_user(
    credentials: HTTPAuthorizationCredentials = Depends(bearer_scheme),
) -> TokenData:
    """
    FastAPI dependency: extracts and validates the Bearer token.
    Inject into any route that requires authentication.

    Usage:
        @app.get("/score")
        def score(user: TokenData = Depends(get_current_user)):
            ...
    """
    return decode_token(credentials.credentials)


def require_permission(action: str):
    """
    FastAPI dependency factory: checks that the current user's role
    has permission to perform the given action.

    Usage:
        @app.post("/manual-review")
        def submit_review(
            body: ReviewRequest,
            user: TokenData = Depends(require_permission("review:submit")),
        ):
            ...

    Why a factory instead of a decorator?
      FastAPI's dependency injection system works best with callables.
      The factory pattern lets us pass the action string at route definition
      time while still using Depends() cleanly.
    """
    def _check(user: TokenData = Depends(get_current_user)) -> TokenData:
        permitted = ROLE_PERMISSIONS.get(user.role, set())
        if action not in permitted:
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail=(
                    f"Role '{user.role.value}' does not have permission "
                    f"to perform '{action}'. Contact your administrator."
                ),
            )
        return user
    return _check


def require_role(*roles: Role):
    """
    FastAPI dependency: restricts a route to specific roles.
    Use when the action check is too granular — e.g. admin-only endpoints.

    Usage:
        @app.post("/rules/config")
        def configure_rules(user: TokenData = Depends(require_role(Role.ADMIN))):
            ...
    """
    def _check(user: TokenData = Depends(get_current_user)) -> TokenData:
        if user.role not in roles:
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail=(
                    f"This endpoint requires one of: "
                    f"{[r.value for r in roles]}. "
                    f"Your role is '{user.role.value}'."
                ),
            )
        return user
    return _check


def require_own_resource(applicant_id_param: str = "applicant_id"):
    """
    FastAPI dependency: applicants can only access their own records.
    Officers, analysts, and admins can access any record.

    Why this pattern?
      An applicant logging into the portal should see only their own
      application status. Without this check, knowing another applicant's
      ID would expose their credit score and SHAP explanation — a DPDP
      violation.
    """
    def _check(
        applicant_id: str,
        user: TokenData = Depends(get_current_user),
    ) -> TokenData:
        if user.role == Role.APPLICANT:
            # Applicant IDs are tied to user accounts in production.
            # Here we check by convention: APP + user_id suffix.
            # In production: query DB for applicant_id owned by user.user_id.
            if not applicant_id.endswith(user.user_id[-3:]):
                raise HTTPException(
                    status_code=status.HTTP_403_FORBIDDEN,
                    detail="You can only access your own application records.",
                )
        return user
    return _check


# ── Login endpoint logic ──────────────────────────────────────────────────────
# Called from api/main.py — kept here to co-locate auth logic.

def authenticate_user(email: str, password: str) -> Optional[UserInDB]:
    """
    Verify email + password against the user store.
    Returns None if credentials are invalid (never reveal which field failed).

    Why constant-time comparison?
      pwd_context.verify uses bcrypt which is inherently slow and
      constant-time. Never use plain == for password comparison.
    """
    user = _FAKE_USERS_DB.get(email)
    if not user:
        # Still run verify to prevent timing attacks that reveal
        # whether the email exists
        pwd_context.verify("dummy", pwd_context.hash("dummy"))
        return None
    if not user.is_active:
        return None
    if not pwd_context.verify(password, user.hashed_password):
        return None
    return user


def login(request: LoginRequest) -> TokenResponse:
    user = authenticate_user(request.email, request.password)
    if not user:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Incorrect email or password.",
            headers={"WWW-Authenticate": "Bearer"},
        )
    token = create_access_token(user)
    return TokenResponse(
        access_token=token,
        role=user.role.value,
        expires_in=ACCESS_TOKEN_EXPIRE_MINUTES * 60,
    )


# ── Dev utility ───────────────────────────────────────────────────────────────

if __name__ == "__main__":
    print("── Auth module smoke test ──\n")

    # Test login for each role
    for email in _FAKE_USERS_DB:
        req = LoginRequest(email=email, password="password123")
        resp = login(req)
        decoded = decode_token(resp.access_token)
        print(f"{email}")
        print(f"  Role:    {decoded.role.value}")
        print(f"  User ID: {decoded.user_id}")
        perms = ROLE_PERMISSIONS[decoded.role]
        print(f"  Permissions ({len(perms)}): {sorted(perms)}\n")

    # Test bad password
    try:
        login(LoginRequest(email="admin@example.com", password="wrong"))
    except HTTPException as e:
        print(f"Bad password → {e.status_code}: {e.detail}")

    # Test permission check simulation
    token_data = TokenData(
        user_id="USR001",
        role=Role.APPLICANT,
        email="applicant@example.com",
    )
    permitted = ROLE_PERMISSIONS[Role.APPLICANT]
    blocked = "audit:view"
    print(f"\nApplicant can 'audit:view'? {blocked in permitted}")
    print(f"Applicant can 'application:submit'? {'application:submit' in permitted}")