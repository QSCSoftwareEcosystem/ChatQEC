"""Tell the user which key a hardware question needed, whatever the model wrote.

The tools add ``missing_credentials`` to a failed IBM Quantum or IQM call. The system
prompt asks the model to say so, but a model can still bury or drop it, so the CLI and
the Chat page also show a fixed notice under the answer, built here from the recorded
tool output.
"""

from __future__ import annotations

from collections.abc import Iterable
from typing import Any

from chatqec.conversation.tool_links import _parse

_SERVICE = {"iqm_": "IQM", "ibm_": "IBM Quantum"}
HOW_TO_ADD = (
    "Add them to `.env` (or as Codespaces secrets) and restart ChatQEC; "
    "secrets added to an existing Codespace need a rebuild."
)


def credential_notices(tool_calls: Iterable[Any]) -> list[str]:
    """One sentence per service whose calls lacked credentials, in first-seen order."""
    needed: dict[str, list[str]] = {}
    for call in tool_calls:
        data = _parse(getattr(call, "output", "") or "")
        missing = data.get("missing_credentials")
        if not isinstance(missing, list) or not missing:
            continue
        name = str(getattr(call, "name", ""))
        service = next((s for prefix, s in _SERVICE.items() if name.startswith(prefix)), name)
        items = needed.setdefault(service, [])
        items.extend(str(m) for m in missing if str(m) not in items)
    return [
        f"To get answers from {service}, provide: {', '.join(f'`{m}`' for m in items)}."
        for service, items in needed.items()
    ]


__all__ = ["HOW_TO_ADD", "credential_notices"]
