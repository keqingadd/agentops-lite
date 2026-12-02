"""会话记忆：保留最近 N 轮，超了就丢掉最老的并在开头留一句提示。

多轮任务里最容易踩的坑是"上一轮的工具结果没进上下文"，所以这里存的是
完整的 (question, answer) 对，而不是只存用户说了什么。
"""
from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class Turn:
    question: str
    answer: str
    tools: list[str] = field(default_factory=list)


class SessionMemory:
    def __init__(self, max_turns: int = 8):
        self.max_turns = max_turns
        self.turns: list[Turn] = []

    def add(self, question: str, answer: str, tools: list[str] | None = None) -> None:
        self.turns.append(Turn(question=question, answer=answer, tools=list(tools or [])))
        if len(self.turns) > self.max_turns:
            self.turns = self.turns[-self.max_turns :]

    def messages(self) -> list[dict]:
        out: list[dict] = []
        if self.turns and len(self.turns) >= self.max_turns:
            out.append({"role": "system", "content": "（更早的对话已省略，只保留最近几轮。）"})
        for t in self.turns:
            out.append({"role": "user", "content": t.question})
            out.append({"role": "assistant", "content": t.answer})
        return out

    def clear(self) -> None:
        self.turns.clear()

    def __len__(self) -> int:
        return len(self.turns)
