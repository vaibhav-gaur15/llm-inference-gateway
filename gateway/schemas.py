from typing import Literal

from pydantic import BaseModel, ConfigDict, Field


class Message(BaseModel):
    role: Literal["system", "user", "assistant", "tool"]
    content: str


class ChatRequest(BaseModel):
    """The subset of the OpenAI chat-completions request the gateway reads. Other fields pass through."""

    model_config = ConfigDict(extra="allow")

    model: str
    messages: list[Message] = Field(min_length=1)
    max_tokens: int | None = Field(default=None, ge=1, le=8192)
    stream: bool = False


def estimate_prompt_tokens(messages: list[Message]) -> int:
    """~4 characters per token plus chat framing. A real deployment would use the model's own tokenizer;
    the estimate only sizes the budget reservation, and the replica's reported usage settles it."""
    return sum(len(m.content) // 4 + 4 for m in messages)
