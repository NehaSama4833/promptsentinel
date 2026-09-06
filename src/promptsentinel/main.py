from fastapi import FastAPI

from promptsentinel.api.routes_audit import router as audit_router
from promptsentinel.api.routes_health import router as health_router
from promptsentinel.api.routes_policy import router as policy_router
from promptsentinel.api.routes_proxy import router as proxy_router
from promptsentinel.config import settings

app = FastAPI(
    title=settings.app_name,
    description="Reverse-proxy security layer (WAF) for LLM applications",
    version="0.1.0",
)

app.include_router(health_router)
app.include_router(proxy_router)
app.include_router(policy_router)
app.include_router(audit_router)
