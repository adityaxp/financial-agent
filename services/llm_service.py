
from langchain_openai import ChatOpenAI
from pydantic import SecretStr
from core.config import settings
from core.logger import logger  


class LLMService:
    _instance: "LLMService | None" = None
    llm: ChatOpenAI

    def __new__(cls) -> "LLMService":
        if cls._instance is None:
            cls._instance = super().__new__(cls)

            cls._instance.llm = ChatOpenAI(
                api_key=SecretStr(settings.OPENAI_API_KEY),
                model=settings.OPENAI_MODEL,
                temperature=0,
            )

            logger.info(
                f"Initialized LLM: {settings.OPENAI_MODEL}"
            )

        return cls._instance

    def get_llm(self) -> ChatOpenAI:
        return self.llm