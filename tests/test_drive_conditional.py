"""Offline transport and disposable-resource tests for the shared Drive fence."""

from collections import deque
from copy import deepcopy
import json
from pathlib import Path
import sys
from types import ModuleType, SimpleNamespace

import google.auth
import google.auth.transport.requests
import pytest
from requests.exceptions import Timeout
from requests.structures import CaseInsensitiveDict

from drive_conditional import ConditionalDriveFile, DriveWriteError, FIELDS, FOLDER, NOTEBOOK, verify_disposable_drive


class FakeDrive:
    class Response:
        def __init__(self, status, body=None, headers=None):
            self.status_code, self.body = status, body
            self.headers = CaseInsensitiveDict(headers or {})

        def json(self):
            return deepcopy(self.body)

    def __init__(self, target="production"):
        self.target = target
        self.objects = {target: {"id": target, "etag": '"1"', "properties": []}}
        self.next_id = 0
        self.patch_faults, self.get_faults = deque(), deque()
        self.patches, self.deleted = [], []
        self.enforce_if_match = True

    def get(self, url, *, params, **kwargs):
        key = url.rsplit("/", 1)[-1]
        if key == "generateIds":
            self.next_id += 1
            return self.Response(200, {"ids": [f"fixture-{self.next_id}"]})
        if self.get_faults:
            return self.get_faults.popleft()
        resource = self.objects.get(key)
        return (self.Response(200, resource, {"ETag": resource["etag"]}) if resource is not None
                else self.Response(404))

    def post(self, url, *, json, **kwargs):
        assert url.endswith("/drive/v2/files")
        assert json["id"].startswith("fixture-")
        self.objects[json["id"]] = dict(json, etag='"1"', properties=[])
        return self.Response(200, json)

    def delete(self, url, **kwargs):
        key = url.rsplit("/", 1)[-1]
        assert key.startswith("fixture-")
        del self.objects[key]
        self.deleted.append(key)
        return self.Response(204)

    def patch(self, url, *, params, headers, json, **kwargs):
        assert params == FIELDS and kwargs == {"timeout": 10, "allow_redirects": False}
        key = url.rsplit("/", 1)[-1]
        self.patches.append((key, headers["If-Match"], deepcopy(json)))

        def apply():
            resource = self.objects[key]
            if self.enforce_if_match and headers["If-Match"] != resource["etag"]:
                return self.Response(412)
            resource["etag"] = f'"{int(resource["etag"].strip(chr(34))) + 1}"'
            resource["properties"] = deepcopy(json["properties"])
            return self.Response(200, resource)

        return self.patch_faults.popleft()(apply) if self.patch_faults else apply()


@pytest.fixture
def writer():
    http, events, delays = FakeDrive(), [], []
    file = ConditionalDriveFile(http, http.target, diagnostic=events.append, sleep=delays.append,
                                jitter=lambda low, high: high)
    return http, file, events, delays


def update(file, **changes):
    etag, properties, _ = file.read()
    return file.update(etag, properties, changes, operation="claim_writer")


@pytest.mark.parametrize("code", [429, 500, 502, 503, 504, 403])
def test_transient_followed_by_success(writer, code):
    http, file, events, delays = writer
    response = http.Response(code, {"error": {"message": "Bearer secret", "errors": [{"reason": "rateLimitExceeded"}]}},
                             {"Retry-After": "2"} if code == 429 else {})
    http.get_faults.append(response)
    http.patch_faults.append(lambda apply: response)
    assert update(file, owner="writer") == '"2"'
    delay = 2 if code == 429 else 0.5
    assert delays == [delay, delay]
    patch_events = [row for row in events if row["http_method"] == "PATCH"]
    assert [row["attempt"] for row in patch_events] == [1, 2]
    assert patch_events[0]["retry_delay_seconds"] == delay
    assert patch_events[0]["version_before"] == patch_events[0]["version_after"]
    assert patch_events[1]["version_before"] != patch_events[1]["version_after"]
    assert "secret" not in str(events)


def test_retry_exhaustion_and_long_retry_after(writer):
    http, file, events, delays = writer
    http.patch_faults.extend([lambda apply: http.Response(500)] * 4)
    with pytest.raises(DriveWriteError, match="transient_backend_failure"):
        update(file, owner="writer")
    assert delays == [0.5, 1, 2]
    assert len(http.patches) == 4 and not file.read()[2]
    http.patch_faults.append(lambda apply: http.Response(429, headers={"Retry-After": "31"}))
    with pytest.raises(DriveWriteError, match="transient_backend_failure"):
        update(file, owner="writer")
    assert len(http.patches) == 5 and delays == [0.5, 1, 2]


@pytest.mark.parametrize("response_lost", [False, True])
def test_reconcile_committed_write_without_repeating(writer, response_lost):
    http, file, events, delays = writer

    def ambiguous(apply):
        apply()
        if response_lost:
            raise Timeout("credential data must never be rendered")
        return http.Response(503)

    http.patch_faults.append(ambiguous)
    assert update(file, owner="first") == '"2"'
    assert len(http.patches) == 1 and not delays
    assert events[-1]["actual_conditional_behavior"] == "ambiguous_write_reconciled"


def test_late_commit_reconciled_after_retry_received_412(writer):
    http, file, events, _ = writer

    def delayed(apply):
        file.sleep = lambda seconds: apply()
        return http.Response(504)

    http.patch_faults.append(delayed)
    assert update(file, owner="first") == '"2"'
    assert len(http.patches) == 2
    assert (events[-1]["http_status"], events[-1]["actual_conditional_behavior"]) == (412, "ambiguous_write_reconciled")


def test_ownership_change_before_retry_and_stale_writer(writer):
    http, file, _, _ = writer
    before, original, _ = file.read()

    def another_writer(delay):
        ConditionalDriveFile(http, http.target, diagnostic=lambda event: None).update(before, original, {"owner": "winner"})

    file.sleep = another_writer
    http.patch_faults.append(lambda apply: http.Response(500))
    with pytest.raises(DriveWriteError, match="writer_conflict"):
        update(file, owner="first")
    with pytest.raises(DriveWriteError, match="stale_precondition"):
        file.update(before, original, {"owner": "stale"})
    assert file.read()[2] == {"owner": "winner"}


def test_cannot_reconcile_without_readback(writer):
    http, file, _, _ = writer

    def ambiguous(apply):
        apply()
        http.get_faults.extend([http.Response(500)] * 4)
        return http.Response(500)

    http.patch_faults.append(ambiguous)
    with pytest.raises(DriveWriteError, match="ambiguous_write_outcome"):
        update(file, owner="first")
    assert len(http.patches) == 1 and file.read()[2] == {"owner": "first"}


@pytest.mark.parametrize("header,field,reason", [(None, None, "missing_etag"), ('W/"1"', None, "invalid_etag"),
                                                  ('"1"', '"2"', "invalid_etag"), ('*', None, "invalid_etag"),
                                                  ('"a b"', None, "invalid_etag")])
def test_invalid_or_missing_etag_fails_closed(writer, header, field, reason):
    http, file, _, _ = writer
    body = {"id": http.target, "etag": field}
    http.get_faults.append(http.Response(200, body, {"ETag": header} if header is not None else {}))
    with pytest.raises(DriveWriteError, match=reason):
        update(file, owner="first")
    assert not http.patches


def test_etag_body_fallback_and_diagnostics_redaction(writer):
    http, file, events, _ = writer
    http.get_faults.append(http.Response(200, {"id": http.target, "etag": '"token-like-identifier"'}))
    assert file.read()[0] == '"token-like-identifier"'
    http.patch_faults.append(lambda apply: http.Response(403, {"error": {"message": "Bearer credentials",
                                "errors": [{"reason": "private-value"}], "status": "PERMISSION_DENIED"}},
                                {"X-Request-Id": "opaque-request-12345"}))
    with pytest.raises(DriveWriteError, match="authorization_failure"):
        update(file, owner="run-id")
    assert events[-1]["request_id"] == "opaque-request-12345"
    assert events[-1]["google_error_reason"] == "unrecognized"
    assert all(secret not in str(events) for secret in ("credentials", "private-value", "token-like-identifier", "run-id"))


@pytest.mark.parametrize("http_code,category", [(401, "authentication_failure"), (403, "authorization_failure"),
                                                 (409, "writer_conflict"), (400, "unexpected_http_response")])
def test_permanent_errors_are_never_retried(writer, http_code, category):
    http, file, _, delays = writer
    http.patch_faults.append(lambda apply: http.Response(http_code))
    with pytest.raises(DriveWriteError, match=category):
        update(file, owner="first")
    assert not delays and not file.read()[2]


@pytest.mark.parametrize("mime", [FOLDER, NOTEBOOK])
@pytest.mark.parametrize("conditional", [True, False])
def test_fixture_scope_and_cleanup(writer, mime, conditional, tmp_path):
    http, _, events, _ = writer
    journal = tmp_path / "commit-0.json"
    journal.write_bytes(b'{"sequence":32}')
    original = deepcopy(http.objects)
    http.enforce_if_match = conditional
    if conditional:
        verify_disposable_drive(http, mime, diagnostic=events.append)
        assert any(row["actual_conditional_behavior"] == "stale_precondition_verified" for row in events)
    else:
        with pytest.raises(DriveWriteError, match="unsupported_conditional_writes"):
            verify_disposable_drive(http, mime, diagnostic=events.append)
    assert http.deleted == ["fixture-1"]
    assert {key for key, _, _ in http.patches} == {"fixture-1"}
    assert http.objects == original and journal.read_bytes() == b'{"sequence":32}'


def test_standalone_cpu_diagnostic_runs_both_fixture_types(tmp_path, monkeypatch):
    notebooks = Path(__file__).resolve().parents[1] / "fixtures"
    path = notebooks / "38_Drive_Conditional_Write_CPU_Acceptance.ipynb"
    if not path.exists(): pytest.skip("Authorized notebook fixture required")
    book = json.loads(path.read_bytes())
    assert "accelerator" not in book["metadata"]
    sessions, downloads = [], []

    class Session(FakeDrive):
        def __init__(self, credentials, *, max_refresh_attempts):
            super().__init__()
            assert max_refresh_attempts == 0
            sessions.append(self)

        def __enter__(self):
            return self

        def __exit__(self, *_):
            pass

    colab = ModuleType("google.colab")
    colab.auth = SimpleNamespace(authenticate_user=lambda: None)
    colab.files = SimpleNamespace(download=downloads.append)
    monkeypatch.setitem(sys.modules, "google.colab", colab)
    monkeypatch.setattr(google.auth, "default", lambda **_: (object(), None))
    monkeypatch.setattr(google.auth.transport.requests, "AuthorizedSession", Session)
    monkeypatch.setattr("shutil.which", lambda _: None)
    monkeypatch.setattr("time.sleep", lambda _: None)
    monkeypatch.chdir(tmp_path)
    scope = {}
    for cell in book["cells"]:
        if cell["cell_type"] == "code":
            exec(compile("".join(cell["source"]), path.name, "exec"), scope)
    assert downloads == ["drive-fence-acceptance.json"]
    report = json.loads((tmp_path / downloads[0]).read_bytes())
    assert report["passed"] is True and len(report["results"]) == 4
    assert all(session.deleted == ["fixture-1"] and set(session.objects) == {"production"} for session in sessions)
    behavior = {row["actual_conditional_behavior"] for row in report["diagnostics"]}
    assert {"stale_precondition_verified", "ambiguous_write_reconciled", "transient_backend_failure"} <= behavior
