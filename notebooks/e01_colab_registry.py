"""Run ownership and authoritative state. The production store is PostgreSQL."""

import json
import re
import secrets
import sqlite3
from contextlib import contextmanager

from e01_full_protocol import fingerprint


TERMINAL = {"Completed", "Ended"}


class OwnershipLost(RuntimeError):
    pass


class PostgresRows:
    def __init__(self, conninfo):
        if not conninfo:
            raise PermissionError("Configure the PostgreSQL connection in runtime secrets.")
        self.conninfo = conninfo

    @contextmanager
    def transaction(self):
        import psycopg

        with psycopg.connect(self.conninfo, sslmode="verify-full", connect_timeout=5,
                             options="-c statement_timeout=5000 -c lock_timeout=5000 -c synchronous_commit=on") as connection:
            yield connection

    def lock(self, connection, key):
        connection.execute("INSERT INTO e01_colab.registry VALUES (%s, '{}'::jsonb) ON CONFLICT DO NOTHING", (key,))
        return connection.execute("SELECT state FROM e01_colab.registry WHERE key = %s FOR UPDATE",
                                  (key,)).fetchone()[0]

    def time(self, connection):
        return connection.execute("SELECT EXTRACT(EPOCH FROM clock_timestamp())::float8").fetchone()[0]

    def write(self, connection, key, state):
        connection.execute("UPDATE e01_colab.registry SET state = %s::jsonb WHERE key = %s",
                           (json.dumps(state, allow_nan=False), key))

    def read(self, key):
        with self.transaction() as connection:
            row = connection.execute("SELECT state FROM e01_colab.registry WHERE key = %s", (key,)).fetchone()
        return row[0] if row else {}


class SQLiteFixtureRows:
    """Local process fixture exercising the same transitions with a single SQLite database."""

    def __init__(self, file):
        self.file = str(file)

    @contextmanager
    def transaction(self):
        connection = sqlite3.connect(self.file, timeout=10)
        try:
            connection.execute("BEGIN IMMEDIATE")
            connection.execute("CREATE TABLE IF NOT EXISTS registry (key TEXT PRIMARY KEY, state TEXT NOT NULL)")
            with connection:
                yield connection
        finally:
            connection.close()

    def lock(self, connection, key):
        row = connection.execute("SELECT state FROM registry WHERE key = ?", (key,)).fetchone()
        return json.loads(row[0]) if row else {}

    def time(self, connection):
        return connection.execute("SELECT (julianday('now') - 2440587.5) * 86400").fetchone()[0]

    def write(self, connection, key, state):
        connection.execute("INSERT OR REPLACE INTO registry VALUES (?, ?)", (key, json.dumps(state, allow_nan=False)))

    def read(self, key):
        with self.transaction() as connection:
            return self.lock(connection, key)


class Registry:
    def __init__(self, rows, scope, run_id, *, lease_seconds=120):
        if scope not in {"full", "integration"} or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{0,127}", run_id):
            raise ValueError("Invalid registry scope or run ID.")
        if type(lease_seconds) is not int or not 1 <= lease_seconds <= 600:
            raise ValueError("Invalid ownership lease duration.")
        self.rows, self.scope, self.run_id = rows, scope, run_id
        self.key = f"{scope}/{run_id}"
        self.lease_seconds = lease_seconds
        self.owner = None

    def read(self):
        return self.rows.read(self.key)

    def acquire(self, *, identity, runtime, worker, attempt, mode, takeover=None, approval=None, budget=None):
        if mode not in {"initial", "continue"}:
            raise ValueError("Invalid ownership acquisition mode.")
        if self.scope == "full" and budget is None:
            raise PermissionError("A Full attempt needs a shared budget reservation.")
        if not all(isinstance(value, str) and value.strip() for value in (runtime, worker, attempt, approval)):
            raise ValueError("Runtime, worker, attempt and approval identifiers are required.")
        budget_key = "budget/E01"
        with self.rows.transaction() as connection:
            ledger = self.rows.lock(connection, budget_key) if budget else None
            state = self.rows.lock(connection, self.key)
            now = self.rows.time(connection)
            previous = state.get("lease") or {}
            if previous.get("expires_at", 0) > now and not previous.get("released"):
                raise OwnershipLost("An authoritative owner still holds this lease.")
            if previous and not previous.get("released"):
                expected = {key: previous[key] for key in ("attempt", "runtime", "generation")}
                if (not isinstance(takeover, dict) or any(takeover.get(key) != v for key, v in expected.items())
                        or not isinstance(takeover.get("stopped_evidence"), str)
                        or not takeover["stopped_evidence"].strip()):
                    raise OwnershipLost("Confirm prior VM or worker stopped and provide bound takeover evidence.")
            if state.get("status", {}).get("status") in TERMINAL:
                raise PermissionError("This run already has a committed terminal completion or end.")
            if state and state["identity"] != identity:
                raise ValueError("The run configuration, manifests, code, numerical runtime, or Drive scope differs.")
            if mode == "continue" and not state.get("sequence"):
                raise PermissionError("Continuation requires an authoritative checkpoint.")
            if mode == "initial" and state.get("sequence"):
                raise PermissionError("A committed run can only be continued.")
            if attempt in state.get("attempts", {}):
                raise ValueError("Attempt IDs must be unique.")
            if self.scope == "full" and previous and state["attempts"][previous["attempt"]]["approval"] == approval:
                raise PermissionError("A new Full attempt requires a fresh run-bound approval.")
            if budget:
                slate = budget["slate"]
                if not ledger:
                    ledger = {"slates": {}, "current": None}
                revision = slate["revision"]
                pinned = ledger["slates"].get(revision)
                if pinned is None:
                    if ledger["current"] is not None:
                        prior = ledger["slates"][ledger["current"]]
                        if (slate["previous_revision"] != ledger["current"]
                                or not slate["reconciliation"]
                                or any(expiry > now for expiry in prior["active"].values())):
                            raise PermissionError("Reconcile the current slate and stop its workers before revision.")
                    elif slate["previous_revision"] is not None:
                        raise PermissionError("The first budget slate has no previous revision.")
                    pinned = {"sha256": fingerprint(slate), "reserved": {}, "active": {}}
                    ledger["slates"][revision] = pinned
                    ledger["current"] = revision
                if ledger["current"] != revision or pinned["sha256"] != fingerprint(slate):
                    raise PermissionError("This run must use the current, identical approved budget slate.")
                reserved = pinned["reserved"].get(self.run_id, 0) + budget["attempt_millicu"]
                if reserved > slate["allocations_millicu"][self.run_id]:
                    raise PermissionError("This attempt would exceed the run's approved allocation.")
                pinned["reserved"][self.run_id] = reserved
                pinned["active"][attempt] = now + self.lease_seconds
                self.rows.write(connection, budget_key, ledger)
            if not state:
                state = {"identity": identity, "sequence": 0, "records": {}, "objects": {}, "attempts": {},
                         "uuid": secrets.token_hex(16), "status": {}}
            owner = {"runtime": runtime, "worker": worker, "attempt": attempt,
                     "generation": previous.get("generation", 0) + 1, "token": secrets.token_hex(32)}
            state["lease"] = owner | {"expires_at": now + self.lease_seconds, "released": False}
            state["attempts"][attempt] = {**{k: v for k, v in owner.items() if k != "token"}, "approval": approval,
                                          "acquired_at": now, "takeover": takeover, "budget": budget}
            self.rows.write(connection, self.key, state)
        self.owner = owner
        return owner

    def _assert(self, state, now):
        lease = state.get("lease", {})
        if (not self.owner or lease.get("released") or lease.get("expires_at", 0) <= now
                or any(lease.get(key) != value for key, value in self.owner.items())):
            raise OwnershipLost("Ownership expired, was released, or the fencing token differs.")

    @contextmanager
    def update(self, *, renew=False, release=False):
        # Serialize budget-lease changes in the same order as acquisition.
        budget = (self.read().get("attempts", {}).get((self.owner or {}).get("attempt"), {}).get("budget")
                  if self.scope == "full" and (renew or release) else None)
        with self.rows.transaction() as connection:
            budget_key = "budget/E01"
            ledger = self.rows.lock(connection, budget_key) if budget and (renew or release) else None
            state = self.rows.lock(connection, self.key)
            now = self.rows.time(connection)
            self._assert(state, now)
            yield state
            now = self.rows.time(connection)
            self._assert(state, now)
            if renew or release:
                state["lease"]["expires_at"] = now if release else now + self.lease_seconds
                state["lease"]["released"] = release
                if release:
                    state["attempts"][self.owner["attempt"]]["released_at"] = now
                if ledger is not None:
                    active = ledger["slates"][budget["slate"]["revision"]]["active"]
                    if release:
                        active.pop(self.owner["attempt"], None)
                    else:
                        active[self.owner["attempt"]] = state["lease"]["expires_at"]
                    self.rows.write(connection, budget_key, ledger)
            self.rows.write(connection, self.key, state)

    def release(self):
        with self.update(release=True):
            pass

    def reserve(self, reference, object_id):
        identifier = reference["id"]
        with self.update() as state:
            if state["status"].get("status") in TERMINAL:
                raise PermissionError("A terminal run cannot stage another checkpoint.")
            if identifier in state["objects"] or reference["sequence"] != state["sequence"] + 1:
                raise ValueError("The object generation or sequence is already in use.")
            state["objects"][identifier] = {"object_id": object_id, "reference": reference,
                                            "generation": self.owner["generation"], "phase": "staged"}

    def publish(self, record):
        with self.update() as state:
            if state["status"].get("status") in TERMINAL:
                raise PermissionError("A terminal run cannot commit another checkpoint.")
            sequence = record["sequence"]
            if sequence != state["sequence"] + 1:
                raise ValueError("The authoritative checkpoint pointer changed.")
            if (record["owner"] != state["uuid"]
                    or record["identity_sha256"] != state["identity"]["checkpoint_identity_sha256"]
                    or record["record_sha256"] != fingerprint({k: v for k, v in record.items() if k != "record_sha256"})):
                raise ValueError("The checkpoint publication identity or checksum differs.")
            published = {ref["id"] for prior in state["records"].values() for ref in prior["refs"].values()}
            pending = set()
            for ref in record["refs"].values():
                obj = state["objects"].get(ref["id"])
                if not obj or obj["reference"] != ref:
                    raise ValueError("Unregistered checkpoint reference.")
                if ref["id"] in published and obj["phase"] == "committed":
                    continue
                if (obj["phase"] != "staged" or obj["generation"] != self.owner["generation"]
                        or ref["sequence"] != sequence):
                    raise OwnershipLost("Cannot commit another owner's or a retired object.")
                pending.add(ref["id"])
            if len(pending) != 1:
                raise ValueError("A commit must introduce exactly one registered object.")
            state["objects"][pending.pop()]["phase"] = "committed"
            state["records"][str(sequence % 2)] = record
            state["sequence"] = sequence
            state["status"] = {"status": "Running", "sequence": sequence, "attempt": self.owner["attempt"]}

    def mark_status(self, record):
        with self.update() as state:
            if state["status"].get("status") in TERMINAL:
                raise PermissionError("The terminal marker is immutable.")
            ref = record["checkpoint"]
            if not any(ref == candidate for slot in state["records"].values() for candidate in slot["refs"].values()):
                raise ValueError("A status requires a committed recovery point.")
            if record["status"] not in ({"Running", "Paused"} | TERMINAL):
                raise ValueError("Invalid authoritative status.")
            if record["status"] in TERMINAL and ref["phase"] != "epoch_complete":
                raise ValueError("A terminal marker requires a verified epoch checkpoint.")
            state["status"] = {**record, "attempt": self.owner["attempt"], "fence": self.owner["generation"]}

    def retirement(self, retained):
        with self.update() as state:
            committed = {ref["id"] for slot in state["records"].values() for ref in slot["refs"].values()}
            if committed != retained:
                raise ValueError("Rotation requires both current authoritative commit slots.")
            garbage = {}
            for identifier, item in state["objects"].items():
                if identifier in committed:
                    continue
                if item["phase"] != "staged" or item["generation"] < self.owner["generation"]:
                    item["phase"] = "retired"
                    garbage[identifier] = item["object_id"]
            return garbage

    def forget_retired(self, identifier):
        with self.update() as state:
            if state["objects"][identifier]["phase"] != "retired":
                raise ValueError("Only retired objects can be removed.")
            del state["objects"][identifier]
