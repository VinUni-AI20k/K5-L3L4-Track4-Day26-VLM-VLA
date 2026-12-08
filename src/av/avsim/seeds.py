"""Seeds for individual lab scenarios.

``avsim`` itself never decides *whose* seed to use: callers pass an ``int``. A course derives that int
from a namespace, the day, a session code and a student id with :func:`student_seed`, so every student
gets their own scenario and a grader can regenerate it from the id alone.

    seed = student_seed(9, "S001234", "ABC-2026", namespace="MYCOURSE")
    env = Scenario.make("fusion_night", seed)

The formula (``namespace`` defaults to ``"AVSIM-LAB"``)::

    text = f"{namespace}-D{day}:{session_tag(session_code)}:{student_id}"
    seed = int.from_bytes(hashlib.sha256(text.encode("utf-8")).digest()[:8], "big")
"""
from __future__ import annotations

import hashlib
import re

__all__ = ["session_tag", "student_seed", "DEFAULT_NAMESPACE"]

DEFAULT_NAMESPACE = "AVSIM-LAB"


def session_tag(session_code) -> str:
    """Normalise a session code (strip, upper-case, only ``A-Z 0-9 - _`` allowed).

    Args:
        session_code: For example ``" abc-2026 "``.

    Returns:
        ``"ABC-2026"``.

    Raises:
        ValueError: if the code is empty or has other characters.
    """
    tag = str(session_code).strip().upper()
    if not re.fullmatch(r"[A-Z0-9_-]+", tag):
        raise ValueError(f"bad session code {session_code!r}: use letters, digits, '-' and '_'")
    return tag


def student_seed(day: int, student_id, session_code, namespace: str = DEFAULT_NAMESPACE) -> int:
    """Integer seed of one student for one lab day.

    Args:
        day: Lab day number (for example 9 or 10).
        student_id: Student id string (kept as written, whitespace around it is stripped).
        session_code: Session code (see :func:`session_tag`).
        namespace: Course namespace; different namespaces give unrelated seeds.

    Returns:
        A non-negative 64-bit integer, the first 8 bytes of the SHA-256 of
        ``f"{namespace}-D{day}:{session_tag(session_code)}:{student_id}"``.
    """
    text = f"{namespace}-D{int(day)}:{session_tag(session_code)}:{str(student_id).strip()}"
    return int.from_bytes(hashlib.sha256(text.encode("utf-8")).digest()[:8], "big")
