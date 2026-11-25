"""Name the credentials a failed hardware call was missing, so the user can be told.

A tool that cannot reach IBM Quantum or IQM returns ``ok=False`` with a free-text
``error_message``. That is enough for a person reading logs, but the assistant should be
able to tell the user plainly which key to add. ``annotate`` adds
``missing_credentials``: the environment variables (or setup step) that would make the
call work. It is applied once, where every call returns (the per-call CLI and the MCP
server), so the individual tools stay unchanged.
"""

from __future__ import annotations

import os
from typing import Any

IQM_REQUIRED = ("IQM_TOKEN", "IQM_SERVER_URL")
IQM_ENV_STEP = "IQM environment (run packages/chatqec-tools/scripts/setup_iqm_env.sh)"
IBM_TOKEN = "QISKIT_IBM_TOKEN"
IBM_INSTANCE = "QISKIT_IBM_INSTANCE"
# Messages IBMCredentialsError uses when the account itself is the problem.
_IBM_AUTH_FAILURES = ("Could not authenticate with IBM Quantum",)
_IBM_NO_INSTANCE = "no provisioned Quantum service instance"


def missing_credentials(name: str, result: dict[str, Any]) -> list[str]:
    """What a failed ``name`` call needs; empty when it succeeded or failed for another reason."""
    if result.get("ok", True):
        return []
    error = str(result.get("error_message") or "")
    if name.startswith("iqm_"):
        missing = [v for v in IQM_REQUIRED if not os.environ.get(v)]
        if not missing and "IQM Python not found" in error:
            missing = [IQM_ENV_STEP]
        return missing
    if name.startswith("ibm_"):
        # qiskit-ibm-runtime can also use a saved account, so an unset token is only the
        # cause when authentication actually failed.
        if _IBM_NO_INSTANCE in error:
            return [IBM_INSTANCE]
        if any(error.startswith(m) for m in _IBM_AUTH_FAILURES):
            return [IBM_TOKEN] if not os.environ.get(IBM_TOKEN) else [IBM_TOKEN, IBM_INSTANCE]
    return []


def annotate(name: str, result: dict[str, Any]) -> dict[str, Any]:
    """``result`` plus ``missing_credentials`` when a hardware call lacked credentials."""
    missing = missing_credentials(name, result)
    return {**result, "missing_credentials": missing} if missing else result
