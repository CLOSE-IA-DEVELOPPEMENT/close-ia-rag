from contextlib import asynccontextmanager
import asyncio
import logging

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.api.routes_ar import router as ar_router
from app.api.routes_chat import router as chat_router
from app.api.routes_ingest import router as ingest_router
from app.api.routes_locate import router as locate_router
from app.api.routes_search import router as search_router
from app.core.config import get_settings
from app.pipeline.retrieval import initialize_database


class EurekaRegistration:
    APPLICATION_NAME = "CLOSEIA-RAG"

    def __init__(self) -> None:
        settings = get_settings()
        self.url = settings.eureka_url.rstrip("/")
        self.host = settings.eureka_instance_host
        self.port = settings.port
        self.instance_id = f"{self.host}:{self.APPLICATION_NAME}:{self.port}"
        self.apps_url = f"{self.url}/apps/{self.APPLICATION_NAME}"
        self.instance_url = f"{self.apps_url}/{self.instance_id}"

    @property
    def instance(self) -> dict:
        base_url = f"http://{self.host}:{self.port}"
        return {
            "instance": {
                "instanceId": self.instance_id,
                "hostName": self.host,
                "app": self.APPLICATION_NAME,
                "ipAddr": self.host,
                "status": "UP",
                "port": {"$": self.port, "@enabled": True},
                "securePort": {"$": 443, "@enabled": False},
                "countryId": 1,
                "dataCenterInfo": {
                    "@class": "com.netflix.appinfo.InstanceInfo$DefaultDataCenterInfo",
                    "name": "MyOwn",
                },
                "leaseInfo": {
                    "renewalIntervalInSecs": 30,
                    "durationInSecs": 90,
                },
                "homePageUrl": f"{base_url}/",
                "statusPageUrl": f"{base_url}/health",
                "healthCheckUrl": f"{base_url}/health",
                "vipAddress": "closeia-rag",
                "secureVipAddress": "closeia-rag",
            }
        }


eureka = EurekaRegistration()
logger = logging.getLogger("closeia-rag.eureka")


@asynccontextmanager
async def lifespan(application: FastAPI):
    initialize_database()
    await register_eureka()
    heartbeat_task = asyncio.create_task(eureka_heartbeat_loop())
    try:
        yield
    finally:
        heartbeat_task.cancel()
        await asyncio.gather(heartbeat_task, return_exceptions=True)
        await deregister_eureka()


async def register_eureka() -> None:
    try:
        import httpx
        async with httpx.AsyncClient(timeout=3) as client:
            response = await client.post(
                eureka.apps_url,
                json=eureka.instance,
                headers={"Accept": "application/json", "Content-Type": "application/json"},
            )
            response.raise_for_status()
    except Exception as error:
        logger.warning("Eureka registration failed; will retry: %s", error)


async def eureka_heartbeat_loop() -> None:
    import httpx

    while True:
        await asyncio.sleep(30)
        try:
            async with httpx.AsyncClient(timeout=3) as client:
                response = await client.put(eureka.instance_url)
                if response.status_code == 404:
                    await register_eureka()
                else:
                    response.raise_for_status()
        except Exception as error:
            logger.warning("Eureka heartbeat failed; will retry: %s", error)
            await register_eureka()


async def deregister_eureka() -> None:
    try:
        import httpx
        async with httpx.AsyncClient(timeout=3) as client:
            response = await client.delete(eureka.instance_url)
            if response.status_code not in {200, 202, 204, 404}:
                response.raise_for_status()
    except Exception as error:
        logger.warning("Eureka deregistration failed: %s", error)


settings = get_settings()
app = FastAPI(
    title="CloseIA RAG",
    version="1.0.0",
    lifespan=lifespan,
)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:4200", "http://localhost:8080"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/health")
async def health():
    return {"status": "UP", "service": settings.app_name}


app.include_router(ingest_router, prefix="/v1/rag", tags=["ingestion"])
app.include_router(search_router, prefix="/v1/rag", tags=["search"])
app.include_router(chat_router, prefix="/v1/rag", tags=["chat"])
app.include_router(ar_router, prefix="/v1/rag", tags=["ar"])
app.include_router(locate_router, prefix="/v1/rag", tags=["locate"])
