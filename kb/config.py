import os
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from dotenv import load_dotenv

Role = Literal["employee", "hr"]
SearchMode = Literal["dense", "hybrid"]
EMBEDDING_MODEL = "BAAI/bge-small-en-v1.5"
ANSWER_MODEL = "deepseek-flash"


@dataclass(frozen=True)
class Settings:
    db_path: Path
    retrieval: SearchMode
    employee_password: str
    hr_password: str
    offline: bool = False

    @classmethod
    def from_env(cls) -> "Settings":
        load_dotenv()
        retrieval = os.getenv("KB_RETRIEVAL", "dense")
        if retrieval not in ("dense", "hybrid"):
            raise ValueError("KB_RETRIEVAL must be dense or hybrid.")
        offline = os.getenv("KB_OFFLINE_DEMO") == "1"
        return cls(
            Path(os.getenv("KB_DB_PATH", "var/knowledge.sqlite3")),
            retrieval,
            os.getenv("KB_EMPLOYEE_PASSWORD", "employee-demo"),
            os.getenv("KB_HR_PASSWORD", "hr-demo"),
            offline,
        )
