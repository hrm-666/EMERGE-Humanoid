"""Tools for the main agent to maintain notes in its current session."""

from contextvars import ContextVar
from uuid import uuid4

from Emerge.agent.tools.filesystem import _resolve_path
from Emerge.base import Tool
from Emerge.session.manager import Session, SessionManager
from Emerge.session.task_memory import TASK_MEMORY_KEY, TaskNote, render_task_memory


active_memory_session: ContextVar[Session] = ContextVar("active_memory_session")

_TEXT = {"type": "string", "minLength": 1, "maxLength": 400}
_ID = {"type": "string", "description": "The ID shown in the current task notes."}
_MAX_NOTES = 12


class _TaskMemoryTool(Tool):
    def __init__(self, sessions: SessionManager):
        self.sessions = sessions

    def _save(self, session: Session, notes: list[TaskNote]) -> str:
        updated = {**session.metadata, TASK_MEMORY_KEY: notes}
        previous = session.metadata
        session.metadata = updated
        try:
            self.sessions.save(session)
        except Exception:
            session.metadata = previous
            raise
        return render_task_memory(notes)


class AddMemoryTool(_TaskMemoryTool):
    name = "add_memory"
    description = (
        "Save one short, self-contained note when a discovery will help with a later subtask, retry, "
        "or continuation in this session. Notes survive conversation summarization.\n"
        "Use 'task' to record a hard-to-find object or destination when you spot it, even if you need "
        "it later. Give a recognizable landmark and recheck the location before acting. In multi-item "
        "tasks, keep a compact checkpoint of confirmed completions and what remains alongside the plan. "
        "Distinguish picking up an item from completing its placement.\n"
        "Use 'experience' after a meaningful attempt reveals what worked or failed and why. Record the "
        "observed effect and what to repeat or change next time.\n"
        "Link a workspace image if it captures useful evidence that may be hidden later. Keep routine "
        "observations in the visual record. Use edit_memory when an existing note changes."
    )
    parameters = {
        "type": "object",
        "properties": {
            "kind": {"type": "string", "enum": ["task", "experience"]},
            "text": _TEXT,
            "evidence_path": {"type": "string", "minLength": 1, "maxLength": 300},
        },
        "required": ["kind", "text"],
        "additionalProperties": False,
    }

    async def execute(self, kind: str, text: str, evidence_path: str | None = None) -> str:
        session = active_memory_session.get()
        notes = session.task_memory
        if len(notes) >= _MAX_NOTES:
            return f"Error: Task memory holds at most {_MAX_NOTES} notes. Edit or delete an existing note."
        if not text.strip():
            return "Error: The note text is empty."
        if evidence_path is not None:
            workspace = self.sessions.workspace.resolve()
            path = _resolve_path(evidence_path, workspace, workspace)
            if not path.is_file():
                return "Error: The evidence file does not exist."
            evidence_path = path.relative_to(workspace).as_posix()
        note = TaskNote(id=uuid4().hex, kind=kind, text=text.strip(), evidence_path=evidence_path)
        return self._save(session, [*notes, note])


class EditMemoryTool(_TaskMemoryTool):
    name = "edit_memory"
    description = "Replace the text of a task note by ID, keeping its linked evidence."
    parameters = {
        "type": "object",
        "properties": {"note_id": _ID, "text": _TEXT},
        "required": ["note_id", "text"],
        "additionalProperties": False,
    }

    async def execute(self, note_id: str, text: str) -> str:
        if not text.strip():
            return "Error: The note text is empty. Use delete_memory to remove a note."
        session = active_memory_session.get()
        notes = list(session.task_memory)
        for index, note in enumerate(notes):
            if note["id"] == note_id:
                notes[index] = {**note, "text": text.strip()}
                return self._save(session, notes)
        return "Error: No task note with that ID."


class DeleteMemoryTool(_TaskMemoryTool):
    name = "delete_memory"
    description = "Remove an obsolete or incorrect task note by ID. Its evidence file stays on disk."
    parameters = {
        "type": "object",
        "properties": {"note_id": _ID},
        "required": ["note_id"],
        "additionalProperties": False,
    }

    async def execute(self, note_id: str) -> str:
        session = active_memory_session.get()
        notes = session.task_memory
        remaining = [note for note in notes if note["id"] != note_id]
        if len(remaining) == len(notes):
            return "Error: No task note with that ID."
        return self._save(session, remaining)
