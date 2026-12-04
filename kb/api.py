import logging
import secrets
import sqlite3
from datetime import date
from typing import Annotated

from fastapi import Depends, FastAPI, HTTPException
from fastapi.security import HTTPBasic, HTTPBasicCredentials
from pydantic import BaseModel, StringConstraints

from kb.config import Role, Settings
from kb.models import ModelUnavailable
from kb.rag import UNAVAILABLE, DatedAnswer, Rag, build_rag

logger = logging.getLogger(__name__)
basic_auth = HTTPBasic()
Question = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=1000)]


class AskRequest(BaseModel):
    question: Question
    as_of: date | None = None


class Session(BaseModel):
    role: Role
    offline: bool


def create_app(settings: Settings, rag: Rag | None = None) -> FastAPI:
    app = FastAPI(title="Meridian People Knowledge Base")
    engine = rag if rag is not None else build_rag(settings)

    def role_for(credentials: HTTPBasicCredentials = Depends(basic_auth)) -> Role:
        password = credentials.password.encode()
        if credentials.username == "employee" and secrets.compare_digest(password, settings.employee_password.encode()):
            return "employee"
        if credentials.username == "hr" and secrets.compare_digest(password, settings.hr_password.encode()):
            return "hr"
        raise HTTPException(status_code=401, detail="Invalid demo credentials.", headers={"WWW-Authenticate": "Basic"})

    @app.get("/session")
    def session(role: Role = Depends(role_for)) -> Session:
        return Session(role=role, offline=settings.offline)

    @app.post("/ask")
    def ask(request: AskRequest, role: Role = Depends(role_for)) -> DatedAnswer:
        as_of = request.as_of or date.today()
        try:
            answer = engine.ask(request.question, role, settings.retrieval, as_of).answer
        except (ModelUnavailable, sqlite3.Error) as error:
            logger.warning("Knowledge base request failed (%s).", type(error).__name__)
            raise HTTPException(status_code=503, detail=UNAVAILABLE) from error
        return DatedAnswer(**answer.model_dump(), as_of=as_of)

    return app


def app_factory() -> FastAPI:
    return create_app(Settings.from_env())
