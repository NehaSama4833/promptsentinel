from fastapi import APIRouter

router = APIRouter()


@router.get("/health")
def health() -> dict:
    """Liveness check. No dependency calls here on purpose -
    a heavier /health/ready endpoint can check OpenSearch/Dynamo later."""
    return {"status": "ok", "service": "promptsentinel"}
