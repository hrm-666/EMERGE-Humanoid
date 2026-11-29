"""Render the current task notes independently of the conversation summary."""

from typing import TypedDict


TASK_MEMORY_KEY = "task_memory"


class TaskNote(TypedDict):
    id: str
    kind: str
    text: str
    evidence_path: str | None


def render_task_memory(notes: list[TaskNote]) -> str:
    lines = ["[Task memory] Current notes for this session. Use fresh observations for live state."]
    for note in notes:
        evidence = f" (image: {note['evidence_path']})" if note["evidence_path"] else ""
        lines.append(f"- {note['id']} [{note['kind']}] {note['text']}{evidence}")
    return "\n".join(lines) if notes else lines[0] + "\nNo notes."
