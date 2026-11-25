"""credential_notices: a fixed notice under the answer for each service missing keys."""

import json
from types import SimpleNamespace

from chatqec.conversation.credential_notices import credential_notices


def _call(name, output):
    return SimpleNamespace(name=name, output=json.dumps(output))


def test_no_notice_without_missing_credentials():
    calls = [_call("stim_simulate", {"ok": True}), _call("iqm_map_circuit", {"ok": False})]
    assert credential_notices(calls) == []


def test_one_notice_per_service_merging_its_keys():
    calls = [
        _call("iqm_list_backends", {"ok": False, "missing_credentials": ["IQM_TOKEN"]}),
        _call(
            "iqm_backend_calibration",
            {"ok": False, "missing_credentials": ["IQM_TOKEN", "IQM_SERVER_URL"]},
        ),
        _call("ibm_list_backends", {"ok": False, "missing_credentials": ["QISKIT_IBM_TOKEN"]}),
    ]
    assert credential_notices(calls) == [
        "To get answers from IQM, provide: `IQM_TOKEN`, `IQM_SERVER_URL`.",
        "To get answers from IBM Quantum, provide: `QISKIT_IBM_TOKEN`.",
    ]


def test_reads_the_python_repr_the_api_records():
    call = SimpleNamespace(
        name="iqm_job_result", output=repr({"ok": False, "missing_credentials": ["IQM_TOKEN"]})
    )
    assert credential_notices([call]) == ["To get answers from IQM, provide: `IQM_TOKEN`."]
