"""Conditional Drive v2 file metadata updates for the production writer records."""

import hashlib
import json
import random
import re
import time
import uuid
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime

from google.auth.exceptions import RefreshError, TransportError
from requests.exceptions import ChunkedEncodingError, ConnectionError, Timeout


FILES = "https://www.googleapis.com/drive/v2/files"
FOLDER = "application/vnd.google-apps.folder"
NOTEBOOK = "application/x-ipynb+json"
FIELDS = {"fields": "id,etag,properties(key,value,visibility)"}
TRANSIENT = {429, 500, 502, 503, 504}
RATE_LIMIT = {"rateLimitExceeded", "userRateLimitExceeded"}
ERROR_REASONS = RATE_LIMIT | {
    "authError", "backendError", "badRequest", "conditionNotMet", "dailyLimitExceeded",
    "forbidden", "insufficientFilePermissions", "insufficientPermissions", "internalError",
    "invalid", "notFound", "preconditionFailed", "quotaExceeded", "storageQuotaExceeded",
    "unsupportedOperation",
}
ERROR_STATUSES = {
    "ABORTED", "FAILED_PRECONDITION", "INTERNAL", "INVALID_ARGUMENT", "NOT_FOUND",
    "PERMISSION_DENIED", "RESOURCE_EXHAUSTED", "UNAUTHENTICATED", "UNAVAILABLE", "UNIMPLEMENTED",
}


class DriveWriteError(PermissionError):
    def __init__(self, category, operation, status=None):
        self.category, self.status = category, status
        suffix = f" (HTTP {status})" if status is not None else ""
        super().__init__(f"Drive {operation} failed with {category}{suffix}.")


def emit_diagnostic(record):
    print(json.dumps(record, sort_keys=True), flush=True)


def strong_etag(value):
    return isinstance(value, str) and re.fullmatch(r'"[\x21\x23-\x7e\x80-\xff]+"', value) is not None


def version_label(etag):
    return hashlib.sha256(etag.encode("latin-1")).hexdigest()[:16] if strong_etag(etag) else None


def error_summary(response):
    if response is None or response.status_code < 400:
        return None, None
    try:
        error = response.json()["error"]
        if not isinstance(error, dict):
            raise ValueError
    except (ValueError, KeyError, TypeError):
        return {"body": "omitted"}, None
    reasons = [entry.get("reason") for entry in error.get("errors", []) if isinstance(entry, dict)] if isinstance(
        error.get("errors"), list) else []
    reason = next((item for item in reasons if isinstance(item, str) and item in RATE_LIMIT), None)
    if reason is None:
        reason = next((item for item in reasons if isinstance(item, str) and item in ERROR_REASONS), None)
    status = error.get("status")
    summary = {"code": response.status_code, "message": "redacted"}
    if isinstance(status, str) and status in ERROR_STATUSES:
        summary["status"] = status
    return {"error": summary}, reason or ("unrecognized" if reasons else None)


def request_id(response):
    if response is not None:
        for name in ("X-Goog-Request-Id", "X-Request-Id", "X-GUploader-UploadID", "X-Cloud-Trace-Context"):
            value = response.headers.get(name, "")
            if re.fullmatch(r"[a-zA-Z0-9_./;=-]{8,160}", value) and not value.lower().startswith(("ya29.", "eyj")):
                return value
    return None


def status_category(status, reason):
    if status is None or status in TRANSIENT or (status == 403 and reason in RATE_LIMIT):
        return "transient_backend_failure"
    return {401: "authentication_failure", 403: "authorization_failure", 404: "resource_unavailable",
            409: "writer_conflict", 412: "stale_precondition"}.get(status, "unexpected_http_response")


class ConditionalDriveFile:
    def __init__(self, http, file_id, *, diagnostic=emit_diagnostic, sleep=time.sleep,
                 jitter=random.uniform, attempts=4):
        if not isinstance(file_id, str) or not re.fullmatch(r"[A-Za-z0-9_-]+", file_id):
            raise ValueError("Invalid Drive file ID.")
        self.http, self.file_id = http, file_id
        self.url = f"{FILES}/{file_id}"
        self.diagnostic, self.sleep, self.jitter, self.attempts = diagnostic, sleep, jitter, attempts

    def request(self, method, url, **kwargs):
        try:
            return getattr(self.http, method.lower())(url, timeout=10, allow_redirects=False, **kwargs)
        except (Timeout, ConnectionError, ChunkedEncodingError, TransportError):
            return None
        except RefreshError:
            self.record("refresh_credentials", method, None, 1, "authenticated_request", "authentication_failure")
            raise DriveWriteError("authentication_failure", "refresh_credentials") from None

    def record(self, operation, method, response, attempt, expected, actual, *, delay=None,
               before=None, after=None, endpoint="drive_v2_file_metadata"):
        body, reason = error_summary(response)
        self.diagnostic({
            "event": "drive_conditional_http", "operation": operation, "http_method": method,
            "endpoint_type": endpoint, "http_status": response.status_code if response is not None else None,
            "response_body": body, "google_error_reason": reason, "request_id": request_id(response),
            "attempt": attempt, "retry_delay_seconds": delay, "expected_conditional_behavior": expected,
            "actual_conditional_behavior": actual, "version_before": version_label(before),
            "version_after": version_label(after),
        })

    def delay(self, response, attempt):
        if attempt >= self.attempts:
            return None
        delay = self.jitter(0.5, 1) * min(8, 0.5 * 2 ** (attempt - 1))
        retry_after = response.headers.get("Retry-After", "") if response is not None else ""
        try:
            if retry_after.isascii() and retry_after.isdecimal():
                minimum = int(retry_after)
            else:
                minimum = (parsedate_to_datetime(retry_after) - datetime.now(timezone.utc)).total_seconds()
        except (ValueError, TypeError, OverflowError):
            minimum = 0
        return max(delay, minimum) if minimum <= 30 else None

    def read_response(self, operation, url, params, *, statuses=(200,), endpoint="drive_v2_file_metadata"):
        for attempt in range(1, self.attempts + 1):
            response = self.request("GET", url, params=params, headers={"Cache-Control": "no-cache"})
            status = response.status_code if response is not None else None
            if status in statuses:
                return response, attempt
            category = status_category(status, error_summary(response)[1])
            delay = self.delay(response, attempt) if category == "transient_backend_failure" else None
            self.record(operation, "GET", response, attempt, "read_current_resource", category,
                        delay=delay, endpoint=endpoint)
            if delay is None:
                raise DriveWriteError(category, operation, status)
            self.sleep(delay)

    def read(self, operation="read_writer"):
        response, attempt = self.read_response(operation, self.url, FIELDS)
        try:
            body = response.json()
            header, field = response.headers.get("ETag"), body.get("etag")
            etag = header if header is not None else field
            if etag is None:
                raise DriveWriteError("missing_etag", operation, 200)
            if not strong_etag(etag) or (header is not None and field is not None and field != header):
                raise DriveWriteError("invalid_etag", operation, 200)
            if body.get("id") != self.file_id:
                raise ValueError
            properties = body.get("properties", [])
            values = property_values(properties)
        except DriveWriteError as error:
            self.record(operation, "GET", response, attempt, "read_strong_etag", error.category)
            raise
        except (ValueError, KeyError, TypeError, AttributeError):
            self.record(operation, "GET", response, attempt, "read_strong_etag", "invalid_resource")
            raise DriveWriteError("invalid_resource", operation, 200) from None
        self.record(operation, "GET", response, attempt, "read_strong_etag", "read_success", after=etag)
        return etag, properties, values

    def update(self, etag, properties, changes, *, operation="update_writer", stale_etag=None):
        condition = etag if stale_etag is None else stale_etag
        expected = "apply_if_current" if stale_etag is None else "reject_stale_with_412"
        if not strong_etag(etag) or not strong_etag(condition) or stale_etag == etag:
            self.record(operation, "PATCH", None, 1, expected, "invalid_etag", before=etag)
            raise DriveWriteError("invalid_etag", operation)
        original = property_map(properties)
        desired = original | {("PUBLIC", key): value for key, value in changes.items()}
        if original == desired:
            raise ValueError("Drive conditional write must change the resource.")
        entries = [{"visibility": visibility, "key": key, "value": value}
                   for (visibility, key), value in desired.items()]
        ambiguous = False
        for attempt in range(1, self.attempts + 1):
            response = self.request("PATCH", self.url, params=FIELDS, headers={"If-Match": condition},
                                    json={"properties": entries})
            status = response.status_code if response is not None else None
            success = status is not None and 200 <= status < 300
            category = status_category(status, error_summary(response)[1])
            transient = category == "transient_backend_failure"
            outcome, after, delay = category, None, None
            if status == 412 and stale_etag is None and not ambiguous:
                self.record(operation, "PATCH", response, attempt, expected, outcome, before=etag)
                raise DriveWriteError(outcome, operation, status)
            if success or transient or (status == 412 and (ambiguous or stale_etag is not None)):
                try:
                    after, observed, _ = self.read(f"{operation}_readback")
                except DriveWriteError:
                    self.record(operation, "PATCH", response, attempt, expected, "ambiguous_write_outcome", before=etag)
                    raise DriveWriteError("ambiguous_write_outcome", operation, status) from None
                observed = property_map(observed)
                unchanged = after == etag and observed == original
                if stale_etag is not None and (success or observed == desired):
                    outcome = "unsupported_conditional_writes"
                elif stale_etag is not None and status == 412 and unchanged:
                    outcome = "stale_precondition_verified"
                elif stale_etag is None and after != etag and observed == desired:
                    outcome = "conditional_write_verified" if success else "ambiguous_write_reconciled"
                elif transient and unchanged:
                    delay = self.delay(response, attempt)
                    ambiguous = True
                elif observed != original and observed != desired:
                    outcome = "writer_conflict"
                elif after != etag and observed == original and not success:
                    outcome = "writer_conflict"
                elif status != 412 or not unchanged:
                    outcome = "ambiguous_write_outcome"
            self.record(operation, "PATCH", response, attempt, expected, outcome, delay=delay,
                        before=etag, after=after)
            if outcome in {"conditional_write_verified", "ambiguous_write_reconciled", "stale_precondition_verified"}:
                return after
            if delay is None:
                raise DriveWriteError(outcome, operation, status)
            self.sleep(delay)


def property_map(properties):
    result = {}
    if not isinstance(properties, list):
        raise ValueError("Invalid Drive properties.")
    for item in properties:
        key = item["visibility"], item["key"]
        if key[0] not in {"PUBLIC", "PRIVATE"} or key in result or not all(
                isinstance(value, str) for value in (key[1], item["value"])):
            raise ValueError("Invalid Drive property.")
        result[key] = item["value"]
    return result


def property_values(properties):
    return {key: value for (visibility, key), value in property_map(properties).items() if visibility == "PUBLIC"}


def verify_disposable_drive(http, mime_type, **options):
    """Probe v2 metadata CAS on a new My Drive object outside all scientific runs."""
    if mime_type not in {FOLDER, NOTEBOOK}:
        raise ValueError("Unsupported fixture MIME type.")
    transport = ConditionalDriveFile(http, "generateIds", **options)
    endpoint = "drive_v2_fixture_collection"
    response, attempt = transport.read_response("allocate_fixture_id", transport.url, {"maxResults": 1},
                                                endpoint=endpoint)
    transport.record("allocate_fixture_id", "GET", response, attempt, "allocate_new_id", "id_allocated",
                     endpoint=endpoint)
    file_id, = response.json()["ids"]
    fixture = ConditionalDriveFile(http, file_id, **options)
    title = f"IRSTD-disposable-fence-{uuid.uuid4().hex}"
    params = {"fields": "id,title,mimeType,labels(trashed)"}

    def exists(operation):
        current, attempt = fixture.read_response(operation, fixture.url, params, statuses=(200, 404))
        fixture.record(operation, "GET", current, attempt, "verify_disposable_identity",
                       "fixture_read" if current.status_code == 200 else "fixture_absent")
        if current.status_code == 404:
            return False
        body = current.json()
        if (body.get("id"), body.get("title"), body.get("mimeType")) != (file_id, title, mime_type):
            raise DriveWriteError("unexpected_fixture_identity", operation)
        return not body.get("labels", {}).get("trashed", False)

    try:
        for attempt in range(1, fixture.attempts + 1):
            response = fixture.request("POST", FILES, json={"id": file_id, "title": title, "mimeType": mime_type})
            status = response.status_code if response is not None else None
            category = status_category(status, error_summary(response)[1])
            transient = category == "transient_backend_failure"
            confirmed = (status in {200, 201, 409} or transient) and exists("verify_fixture_creation")
            delay = fixture.delay(response, attempt) if transient and not confirmed else None
            outcome = "fixture_created" if confirmed else category
            fixture.record("create_fixture", "POST", response, attempt, "create_disposable_resource",
                           outcome, delay=delay, endpoint=endpoint)
            if confirmed:
                break
            if delay is None:
                if transient or status in {200, 201}:
                    outcome = "ambiguous_write_outcome"
                raise DriveWriteError(outcome, "create_fixture", status)
            # Drive-generated file IDs make repeated inserts for that ID safe.
            fixture.sleep(delay)
        old, properties, _ = fixture.read("fixture_initial_read")
        fixture.update(old, properties, {"irstd_fence_probe": "first"}, operation="fixture_valid_write")
        new, properties, _ = fixture.read("fixture_read_new_version")
        fixture.update(new, properties, {"irstd_fence_probe": "stale"}, operation="fixture_stale_write", stale_etag=old)
        contender = ConditionalDriveFile(http, file_id, **options)
        fixture.update(new, properties, {"irstd_fence_probe": "winner"}, operation="fixture_winner_write")
        try:
            contender.update(new, properties, {"irstd_fence_probe": "loser"}, operation="fixture_contender_write")
        except DriveWriteError as error:
            if error.category != "stale_precondition":
                raise
        else:
            raise DriveWriteError("unsupported_conditional_writes", "fixture_contender_write")
        if fixture.read("fixture_final_read")[2].get("irstd_fence_probe") != "winner":
            raise DriveWriteError("writer_conflict", "fixture_final_read")
    finally:
        for attempt in range(1, fixture.attempts + 1):
            if not exists("verify_fixture_before_cleanup"):
                break
            response = fixture.request("DELETE", fixture.url)
            status = response.status_code if response is not None else None
            category = status_category(status, error_summary(response)[1])
            delay = fixture.delay(response, attempt) if category == "transient_backend_failure" else None
            fixture.record("delete_fixture", "DELETE", response, attempt, "delete_disposable_resource",
                           "cleanup_acknowledged" if status in {200, 204, 404} else category, delay=delay)
            if not exists("verify_fixture_cleanup"):
                break
            if delay is None:
                raise DriveWriteError("fixture_cleanup_unverified", "delete_fixture", status)
            fixture.sleep(delay)
