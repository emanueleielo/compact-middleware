"""Test doubles shared by the middleware tests."""

from __future__ import annotations

from typing import Any

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage
from langchain_core.outputs import ChatGeneration, ChatResult

SUMMARY_TEXT = "<analysis>scratch</analysis>\n<summary>SUMMARY OF EARLIER WORK</summary>"


class ScriptedModel(BaseChatModel):
    """Chat model that replays a script and records every request.

    Each script entry is an ``AIMessage``, an exception instance (raised), or a
    callable taking the request messages and returning one of those. When the
    script is exhausted the model answers with ``default_text``.
    """

    script: list[Any] = []
    calls: list[list[BaseMessage]] = []
    default_text: str = SUMMARY_TEXT
    profile: dict[str, Any] | None = None

    @property
    def _llm_type(self) -> str:
        return "scripted"

    def bind_tools(self, tools: Any, **kwargs: Any) -> ScriptedModel:
        return self

    def _generate(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: Any = None,
        **kwargs: Any,
    ) -> ChatResult:
        self.calls.append(list(messages))
        item: Any = self.script.pop(0) if self.script else AIMessage(content=self.default_text)
        if callable(item) and not isinstance(item, BaseMessage):
            item = item(messages)
        if isinstance(item, BaseException):
            raise item
        return ChatResult(generations=[ChatGeneration(message=item)])


class MemoryBackend:
    """Minimal in-memory stand-in for a DeepAgents backend."""

    def __init__(self, files: dict[str, str] | None = None) -> None:
        self.files: dict[str, str] = dict(files or {})

    def read(self, file_path: str, offset: int = 0, limit: int = 2000) -> Any:
        from types import SimpleNamespace

        if file_path not in self.files:
            return SimpleNamespace(error=f"File '{file_path}' not found", file_data=None)
        return SimpleNamespace(
            error=None, file_data={"content": self.files[file_path], "encoding": "utf-8"}
        )

    async def aread(self, file_path: str, offset: int = 0, limit: int = 2000) -> Any:
        return self.read(file_path, offset, limit)

    def download_files(self, paths: list[str]) -> list[Any]:
        from types import SimpleNamespace

        out = []
        for p in paths:
            if p in self.files:
                out.append(SimpleNamespace(path=p, content=self.files[p].encode(), error=None))
            else:
                out.append(SimpleNamespace(path=p, content=None, error="file_not_found"))
        return out

    async def adownload_files(self, paths: list[str]) -> list[Any]:
        return self.download_files(paths)

    def write(self, file_path: str, content: str) -> Any:
        from types import SimpleNamespace

        self.files[file_path] = content
        return SimpleNamespace(error=None, path=file_path)

    async def awrite(self, file_path: str, content: str) -> Any:
        return self.write(file_path, content)

    def edit(self, file_path: str, old: str, new: str) -> Any:
        from types import SimpleNamespace

        self.files[file_path] = self.files[file_path].replace(old, new, 1)
        return SimpleNamespace(error=None, path=file_path)

    async def aedit(self, file_path: str, old: str, new: str) -> Any:
        return self.edit(file_path, old, new)
