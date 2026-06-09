import re
import uuid
from typing import TypedDict, cast

from langchain_core.documents import Document
from langchain_core.prompts import ChatPromptTemplate
from langchain_openai import ChatOpenAI
from langchain_text_splitters import RecursiveCharacterTextSplitter
from pydantic import BaseModel, Field, SecretStr

from core.config import settings
from core.logger import logger
from retrieval.chunkers.base_chunker import BaseChunker


class ChunkState(TypedDict):
    chunk_id: str
    propositions: list[str]
    pages: list[int]
    title: str
    summary: str
    chunk_index: int


class ChunkMatch(BaseModel):
    chunk_id: str | None = Field(
        default=None,
        description="Existing chunk ID if the proposition belongs to one, otherwise null",
    )


class AgenticChunker(BaseChunker):
    def __init__(
        self,
        api_key: str | None = None,
        model: str | None = None,
        id_truncate_limit: int = 5,
        generate_new_metadata: bool = True,
        verbose: bool = False,
        max_proposition_chars: int = 400,
        max_title_chars: int = 80,
        max_propositions_for_update: int = 5,
        max_chunks_in_outline: int = 20,
        prechunk_size: int | None = 1200,
        prechunk_overlap: int = 150,
    ):
        api_key = api_key or settings.OPENAI_API_KEY
        if not api_key:
            raise ValueError("API Key is required for AgenticChunker")

        self.llm = ChatOpenAI(
            model=model or settings.OPENAI_MODEL,
            api_key=SecretStr(api_key),
            base_url=settings.OPENAI_BASE_URL,
            temperature=0,
            max_completion_tokens=256,
        )
        self.id_truncate_limit = id_truncate_limit
        self.generate_new_metadata = generate_new_metadata
        self.verbose = verbose
        self.max_proposition_chars = max_proposition_chars
        self.max_title_chars = max_title_chars
        self.max_propositions_for_update = max_propositions_for_update
        self.max_chunks_in_outline = max_chunks_in_outline
        self.prechunk_size = prechunk_size
        self.prechunk_overlap = prechunk_overlap
        self.chunks: dict[str, ChunkState] = {}
        self._prechunk_splitter = (
            RecursiveCharacterTextSplitter(
                chunk_size=prechunk_size,
                chunk_overlap=prechunk_overlap,
            )
            if prechunk_size
            else None
        )

    def _truncate(self, text: str, max_chars: int) -> str:
        text = text.strip()
        if len(text) <= max_chars:
            return text
        return text[: max_chars - 3].rstrip() + "..."

    def chunk(self, pages: list[dict]) -> list[Document]:
        self.chunks = {}

        if len(pages) > 10:
            mode = f"prechunk={self.prechunk_size}" if self.prechunk_size else "sentence"
            logger.warning(
                f"Agentic chunking {len(pages)} pages ({mode}) will make many LLM calls. "
                "Consider max_pages for testing or RecursiveChunker for bulk ingestion."
            )

        for page in pages:
            propositions = self._extract_propositions(page["text"])
            for proposition in propositions:
                self._add_proposition(proposition, page["page"])

        return self._to_documents()

    def _extract_propositions(self, text: str) -> list[str]:
        text = text.strip()
        if not text:
            return []

        if self._prechunk_splitter:
            return self._prechunk_splitter.split_text(text)

        parts = re.split(r"(?<=[.!?])\s+|\n+", text)
        return [part.strip() for part in parts if part.strip()]

    def _add_proposition(self, proposition: str, page: int) -> None:
        proposition = self._truncate(proposition, self.max_proposition_chars)

        if self.verbose:
            logger.info(f"Adding proposition: {proposition}")

        if not self.chunks:
            if self.verbose:
                logger.info("No chunks yet, creating a new one")
            self._create_new_chunk(proposition, page)
            return

        chunk_id = self._find_relevant_chunk(proposition)
        if chunk_id:
            if self.verbose:
                chunk = self.chunks[chunk_id]
                logger.info(
                    f"Chunk found ({chunk['chunk_id']}), adding to: {chunk['title']}"
                )
            self._add_proposition_to_chunk(chunk_id, proposition, page)
            return

        if self.verbose:
            logger.info("No matching chunk found, creating a new one")
        self._create_new_chunk(proposition, page)

    def _add_proposition_to_chunk(
        self, chunk_id: str, proposition: str, page: int
    ) -> None:
        chunk = self.chunks[chunk_id]
        chunk["propositions"].append(proposition)
        if page not in chunk["pages"]:
            chunk["pages"].append(page)

        if self.generate_new_metadata:
            chunk["summary"] = self._update_chunk_summary(chunk)
            chunk["title"] = self._update_chunk_title(chunk)

    def _create_new_chunk(self, proposition: str, page: int) -> None:
        new_chunk_id = str(uuid.uuid4())[: self.id_truncate_limit]
        summary = self._get_new_chunk_summary(proposition)
        title = self._get_new_chunk_title(summary)

        self.chunks[new_chunk_id] = {
            "chunk_id": new_chunk_id,
            "propositions": [proposition],
            "pages": [page],
            "title": title,
            "summary": summary,
            "chunk_index": len(self.chunks),
        }

        if self.verbose:
            logger.info(f"Created new chunk ({new_chunk_id}): {title}")

    def _invoke_prompt(self, prompt: ChatPromptTemplate, variables: dict) -> str:
        runnable = prompt | self.llm
        response = runnable.invoke(variables)
        content = response.content
        if isinstance(content, str):
            return content.strip()
        return str(content).strip()

    def _get_new_chunk_summary(self, proposition: str) -> str:
        prompt = ChatPromptTemplate.from_messages(
            [
                (
                    "system",
                    """
                    You are the steward of a group of chunks which represent groups of sentences that talk about a similar topic.
                    Generate a very brief 1-sentence summary that informs viewers what a chunk group is about.

                    A good summary says what the chunk is about and gives clarifying instructions on what to add to the chunk.
                    Summaries should anticipate generalization. If you get a proposition about apples, generalize it to food.
                    If you get a proposition about a month, generalize it to dates and times.

                    Only respond with the new chunk summary, nothing else.
                    """,
                ),
                (
                    "user",
                    "Determine the summary of the new chunk that this proposition will go into:\n{proposition}",
                ),
            ]
        )
        return self._invoke_prompt(prompt, {"proposition": proposition})

    def _get_new_chunk_title(self, summary: str) -> str:
        prompt = ChatPromptTemplate.from_messages(
            [
                (
                    "system",
                    """
                    You are the steward of a group of chunks which represent groups of sentences that talk about a similar topic.
                    Generate a very brief chunk title that informs viewers what a chunk group is about.

                    Titles should anticipate generalization. If the summary is about apples, generalize it to food.
                    If the summary is about a month, generalize it to dates and times.

                    Only respond with the new chunk title, nothing else.
                    """,
                ),
                ("user", "Determine the title of the chunk that this summary belongs to:\n{summary}"),
            ]
        )
        return self._invoke_prompt(prompt, {"summary": summary})

    def _update_chunk_summary(self, chunk: ChunkState) -> str:
        prompt = ChatPromptTemplate.from_messages(
            [
                (
                    "system",
                    """
                    You are the steward of a group of chunks which represent groups of sentences that talk about a similar topic.
                    A new proposition was just added to one of your chunks. Generate a very brief 1-sentence summary that
                    informs viewers what the chunk group is about.

                    Summaries should anticipate generalization. If you get a proposition about apples, generalize it to food.
                    If you get a proposition about a month, generalize it to dates and times.

                    Only respond with the updated chunk summary, nothing else.
                    """,
                ),
                (
                    "user",
                    "Chunk's propositions:\n{proposition}\n\nCurrent chunk summary:\n{current_summary}",
                ),
            ]
        )
        return self._invoke_prompt(
            prompt,
            {
                "proposition": "\n".join(chunk["propositions"]),
                "current_summary": chunk["summary"],
            },
        )

    def _update_chunk_title(self, chunk: ChunkState) -> str:
        prompt = ChatPromptTemplate.from_messages(
            [
                (
                    "system",
                    """
                    You are the steward of a group of chunks which represent groups of sentences that talk about a similar topic.
                    A new proposition was just added to one of your chunks. Generate a very brief updated chunk title that
                    informs viewers what the chunk group is about.

                    Titles should anticipate generalization. If you get a proposition about apples, generalize it to food.
                    If you get a proposition about a month, generalize it to dates and times.

                    Only respond with the updated chunk title, nothing else.
                    """,
                ),
                (
                    "user",
                    "Chunk's propositions:\n{proposition}\n\nChunk summary:\n{current_summary}\n\nCurrent chunk title:\n{current_title}",
                ),
            ]
        )
        return self._invoke_prompt(
            prompt,
            {
                "proposition": "\n".join(chunk["propositions"]),
                "current_summary": chunk["summary"],
                "current_title": chunk["title"],
            },
        )

    def _get_chunk_outline(self) -> str:
        outline = ""
        for chunk in self.chunks.values():
            outline += (
                f"Chunk ({chunk['chunk_id']}): {chunk['title']}\n"
                f"Summary: {chunk['summary']}\n\n"
            )
        return outline

    def _find_relevant_chunk(self, proposition: str) -> str | None:
        prompt = ChatPromptTemplate.from_messages(
            [
                (
                    "system",
                    """
                    Determine whether the proposition should belong to any of the existing chunks.

                    A proposition should belong to a chunk if their meaning, direction, or intention are similar.
                    The goal is to group similar propositions and chunks.

                    If the proposition should join an existing chunk, return that chunk's id.
                    If it should not join an existing chunk, return null.
                    """,
                ),
                (
                    "user",
                    "Current Chunks:\n--Start of current chunks--\n{current_chunk_outline}\n--End of current chunks--",
                ),
                (
                    "user",
                    "Determine if the following statement should belong to one of the chunks outlined:\n{proposition}",
                ),
            ]
        )
        messages = prompt.format_messages(
            current_chunk_outline=self._get_chunk_outline(),
            proposition=proposition,
        )
        structured_llm = self.llm.with_structured_output(ChunkMatch)
        result = cast(ChunkMatch, structured_llm.invoke(messages))

        if result.chunk_id and len(result.chunk_id) == self.id_truncate_limit:
            return result.chunk_id
        return None

    def _to_documents(self) -> list[Document]:
        documents: list[Document] = []

        for chunk in sorted(self.chunks.values(), key=lambda item: item["chunk_index"]):
            documents.append(
                Document(
                    page_content=" ".join(chunk["propositions"]),
                    metadata={
                        "chunk_id": chunk["chunk_id"],
                        "title": chunk["title"],
                        "summary": chunk["summary"],
                        "chunk_index": chunk["chunk_index"],
                        "pages": sorted(chunk["pages"]),
                    },
                )
            )

        return documents
