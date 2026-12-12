from fastapi import FastAPI
from app.api.ask import router as ask_router 


app = FastAPI(title="ai-asistent")


app.include_router(ask_router)