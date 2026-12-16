"""Run live Drive v2 fencing acceptance using Application Default Credentials."""

import argparse
import json

import google.auth
from google.auth.exceptions import DefaultCredentialsError
from google.auth.transport.requests import AuthorizedSession
from requests import Response, Timeout

from drive_conditional import FOLDER, NOTEBOOK, DriveWriteError, verify_disposable_drive


class FaultInjectionSession(AuthorizedSession):
    """Exercise recovery around real Drive mutations without inducing a backend outage."""

    def __init__(self, credentials):
        super().__init__(credentials, max_refresh_attempts=0)
        self.injected = set()

    def patch(self, url, **kwargs):
        value = next(item["value"] for item in kwargs["json"]["properties"] if item["key"] == "irstd_fence_probe")
        if value == "first" and value not in self.injected:
            self.injected.add(value)
            print(json.dumps({"fault_injected": "HTTP 503 before sending fixture PATCH"}), flush=True)
            response = Response()
            response.status_code = 503
            return response
        response = super().patch(url, **kwargs)
        if value == "winner" and response.status_code == 200 and value not in self.injected:
            self.injected.add(value)
            print(json.dumps({"fault_injected": "lost response after successful fixture PATCH"}), flush=True)
            raise Timeout()
        return response


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("kind", choices=("folder", "notebook", "both"))
    args = parser.parse_args()
    try:
        credentials, _ = google.auth.default(scopes=["https://www.googleapis.com/auth/drive.file"])
    except DefaultCredentialsError:
        parser.exit(2, "No Google Application Default Credentials are available for live Drive v2 acceptance.\n")
    kinds = {"folder": FOLDER, "notebook": NOTEBOOK}
    for kind in (kinds if args.kind == "both" else (args.kind,)):
        try:
            with AuthorizedSession(credentials, max_refresh_attempts=0) as http:
                verify_disposable_drive(http, kinds[kind])
            with FaultInjectionSession(credentials) as http:
                verify_disposable_drive(http, kinds[kind])
                if http.injected != {"first", "winner"}:
                    raise DriveWriteError("incomplete_fault_injection", "fixture_acceptance")
        except DriveWriteError as error:
            parser.exit(1, f"{kind} fixture: {error}\n")
        print(f"{kind} fixture passed live Drive v2 fencing and recovery acceptance.", flush=True)


if __name__ == "__main__":
    main()
