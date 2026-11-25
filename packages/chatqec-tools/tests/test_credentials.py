"""missing_credentials: name the keys a failed hardware call needed."""

import json
import subprocess
import sys

import pytest

from chatqec_mcp_tools.credentials import IQM_ENV_STEP, annotate, missing_credentials

FAIL = {"ok": False, "error_message": "x"}


@pytest.fixture(autouse=True)
def _no_hardware_env(monkeypatch):
    for var in ("IQM_TOKEN", "IQM_SERVER_URL", "QISKIT_IBM_TOKEN", "QISKIT_IBM_INSTANCE"):
        monkeypatch.delenv(var, raising=False)


def test_success_and_non_hardware_failures_are_untouched():
    ok = {"ok": True, "backends": []}
    assert annotate("iqm_list_backends", ok) is ok
    assert annotate("stim_simulate", FAIL) is FAIL


def test_iqm_names_every_missing_variable(monkeypatch):
    assert missing_credentials("iqm_list_backends", FAIL) == ["IQM_TOKEN", "IQM_SERVER_URL"]
    monkeypatch.setenv("IQM_TOKEN", "t")
    assert missing_credentials("iqm_backend_calibration", FAIL) == ["IQM_SERVER_URL"]


def test_iqm_with_keys_but_no_environment_names_the_setup_step(monkeypatch):
    monkeypatch.setenv("IQM_TOKEN", "t")
    monkeypatch.setenv("IQM_SERVER_URL", "https://iqm.example")
    result = {"ok": False, "error_message": "IQM Python not found at /x. run setup"}
    assert missing_credentials("iqm_map_circuit", result) == [IQM_ENV_STEP]
    # An ordinary failure with everything configured is not a credentials problem.
    assert missing_credentials("iqm_map_circuit", FAIL) == []


def test_ibm_flags_only_authentication_failures(monkeypatch):
    auth = {"ok": False, "error_message": "Could not authenticate with IBM Quantum: no account"}
    assert missing_credentials("ibm_list_backends", auth) == ["QISKIT_IBM_TOKEN"]
    monkeypatch.setenv("QISKIT_IBM_TOKEN", "t")
    assert missing_credentials("ibm_list_backends", auth) == [
        "QISKIT_IBM_TOKEN",
        "QISKIT_IBM_INSTANCE",
    ]
    no_instance = {
        "ok": False,
        "error_message": "account has no provisioned Quantum service instance",
    }
    assert missing_credentials("ibm_list_backends", no_instance) == ["QISKIT_IBM_INSTANCE"]
    # A network error is not a missing key, even with no token set.
    monkeypatch.delenv("QISKIT_IBM_TOKEN")
    assert missing_credentials("ibm_list_backends", {"ok": False, "error_message": "timeout"}) == []


def test_cli_reports_missing_iqm_credentials(monkeypatch):
    proc = subprocess.run(
        [sys.executable, "-m", "chatqec_mcp_tools.cli", "call", "iqm_list_backends"],
        input="{}",
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
    )
    out = json.loads(proc.stdout)
    assert out["ok"] is False
    assert out["missing_credentials"] == ["IQM_TOKEN", "IQM_SERVER_URL"]
