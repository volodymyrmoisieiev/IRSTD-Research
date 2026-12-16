"""Verified E01 Full generations and the host-local commit journal."""

import json
import os
import pickle
import re
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path

import torch
import training_state as training
from e01_full_protocol import fingerprint


SCHEMA = 2
ROLES = {"best.pt", "last.pt", "latest_step.pt", "previous_step.pt"}
PHASES = {"train", "post_train", "epoch_complete"}
REJECTED = (OSError, ValueError, TypeError, KeyError, AttributeError, RuntimeError, EOFError, pickle.UnpicklingError)


def sync_directory(path):
    if os.name == "posix":
        fd = os.open(path, os.O_DIRECTORY)
        try:
            os.fsync(fd)
        finally:
            os.close(fd)


class LocalGenerations:
    """Two local journal slots preserve the preceding transaction across publication."""

    def __init__(self, directory):
        self.directory = Path(directory)
        self.objects = self.directory / "generations"

    def initialize(self):
        self.objects.mkdir(exist_ok=True)
        sync_directory(self.directory)

    def records(self):
        for number in range(2):
            path = self.directory / f"commit-{number}.json"
            if path.is_file():
                yield path, number

    def persist(self, staged, reference):
        destination = self.payload(reference)
        if destination.exists():
            raise FileExistsError(destination)
        os.replace(staged, destination)
        sync_directory(self.objects)

    def payload(self, reference):
        return self.objects / f"{reference['id']}.pt"

    def publish(self, record):
        training.write_json(self.directory / f"commit-{record['sequence'] % 2}.json", record)
        sync_directory(self.directory)

    def rotate(self, retained):
        for path in self.objects.glob("*.pt"):
            if re.fullmatch(r"[0-9a-f]{32}", path.stem) and path.stem not in retained:
                path.unlink()
        for path in self.directory.glob(".generation-*.tmp"):
            path.unlink()
        for path in self.directory.glob(".commit-[01].json.*.tmp"):
            path.unlink()
        sync_directory(self.objects)
        sync_directory(self.directory)


def valid_id(value):
    return isinstance(value, str) and re.fullmatch(r"[0-9a-f]{32}", value) is not None


class Checkpoints:
    """Only locally committed, verified references participate in recovery."""

    def __init__(self, directory, identity, emit, *, backend=None, check_owner=None):
        self.directory = Path(directory)
        self.identity = json.loads(json.dumps(identity, allow_nan=False))
        self.identity_digest = fingerprint(self.identity)
        self.emit = emit
        self.backend = backend or LocalGenerations(directory)
        self.check_owner = check_owner or (lambda: None)
        self.owner = self.sequence = self.source = None
        self.refs = {}

    def open(self, *, new, verify_state=None):
        owner_path = self.directory / "full_run.json"
        if new:
            if any(path.name != ".writer.lock" for path in self.directory.iterdir()):
                raise FileExistsError(f"Run already exists or has artifacts: {self.directory}")
            self.owner = {"identity": self.identity, "identity_sha256": self.identity_digest, "uuid": uuid.uuid4().hex}
            self.check_owner()
            training.write_json(owner_path, self.owner)
            sync_directory(self.directory)
            self.backend.initialize()
            self.sequence = 0
            return None
        self.owner = json.loads(owner_path.read_text(encoding="utf-8"))
        if (self.owner["identity_sha256"] != self.identity_digest or self.owner["identity"] != self.identity
                or not valid_id(self.owner["uuid"])):
            raise ValueError("Full run configuration, code, dataset manifest, or numerical runtime differs.")
        records = self.read_records()
        if not records:
            raise ValueError("There is no committed Full checkpoint. Scratch initialization is blocked.")
        self.sequence = max(record["sequence"] for record in records)
        refs = {ref["id"]: ref for record in records for ref in record["refs"].values()}
        for ref in sorted(refs.values(), key=lambda item: item["sequence"], reverse=True):
            try:
                state = self.load(ref)
                parent = state["parent"]
                if parent and parent["id"] in refs:
                    committed_parent = refs[parent["id"]]
                    if any(parent[key] != committed_parent[key] for key in ("sequence", "sha256")):
                        raise ValueError("Parent lineage disagrees with the committed reference.")
                best_id = state["best_generation"]
                best_ref = refs.get(best_id)
                if best_id is not None:
                    if best_ref is None or best_ref["sequence"] > ref["sequence"]:
                        raise ValueError("This recovery point depends on an unavailable best checkpoint.")
                    best_state = state if best_id == ref["id"] else self.load(best_ref)
                    if (best_state["phase"] != "epoch_complete"
                            or best_state["completed_epoch"] != state["progress"]["best_point"]["epoch"]
                            or best_state["progress"]["best_point"] != state["progress"]["best_point"]):
                        raise ValueError("Best checkpoint disagrees with the recovery state.")
                    del best_state
                if verify_state is not None:
                    verify_state(state)
            except REJECTED as error:
                self.emit("checkpoint_rejected", generation=ref["id"], reason=str(error))
                continue
            self.source = ref
            source_record = max(record["sequence"] for record in records
                                if ref["id"] in {item["id"] for item in record["refs"].values()})
            rollback = ref["sequence"] != self.sequence
            if source_record % 2 == (self.sequence + 1) % 2:
                # Preserve the journal slot that identifies the verified recovery source.
                self.sequence += 1
            eligible = sorted((candidate for candidate in refs.values()
                               if candidate["sequence"] <= ref["sequence"]),
                              key=lambda candidate: candidate["sequence"], reverse=True)
            epoch_refs = [candidate for candidate in eligible if candidate["phase"] == "epoch_complete"]
            steps = [candidate for candidate in eligible if candidate["phase"] != "epoch_complete"]
            self.refs = {role: candidate for role, candidate in (
                ("best.pt", best_ref), ("last.pt", next(iter(epoch_refs), None)),
                ("latest_step.pt", next(iter(steps), None)), ("previous_step.pt", next(iter(steps[1:]), None)),
            ) if candidate is not None}
            self.emit("resume", generation=ref["id"], sha256=ref["sha256"], phase=state["phase"],
                      epoch=state["epoch"], samples=state["cursor"]["samples"], sequence=ref["sequence"],
                      rollback=rollback, optimizer_step=state["global_optimizer_step"],
                      mode="compatible_runtime", attempts=state["optimizer_attempts"])
            return state
        raise ValueError("No committed compatible Full checkpoint could be verified.")

    def read_records(self):
        records = []
        for path, slot in self.backend.records():
            try:
                record = json.loads(path.read_text(encoding="utf-8"))
                signature = record.pop("record_sha256")
                seq = record["sequence"]
                refs = record["refs"]
                if (signature != fingerprint(record) or record["schema"] != SCHEMA
                        or seq < 1 or seq % 2 != slot or record["owner"] != self.owner["uuid"]
                        or record["identity_sha256"] != self.identity_digest
                        or not set(refs) <= ROLES or not refs
                        or max(ref["sequence"] for ref in refs.values()) != seq
                        or not any(role != "best.pt" and ref["sequence"] == seq for role, ref in refs.items())):
                    raise ValueError("Invalid committed record or identity.")
                for role, ref in refs.items():
                    if (not valid_id(ref["id"]) or not 1 <= ref["sequence"] <= seq
                            or not re.fullmatch(r"[0-9a-f]{64}", ref["sha256"]) or ref["bytes"] <= 0
                            or ref["phase"] not in PHASES or ref["role"] not in {"epoch", "step"}
                            or ref["role"] != ("epoch" if ref["phase"] == "epoch_complete" else "step")
                            or (role in {"best.pt", "last.pt"}) != (ref["role"] == "epoch")):
                        raise ValueError("Invalid checkpoint reference.")
                records.append(record)
            except REJECTED as error:
                self.emit("commit_rejected", record=path.name, reason=str(error))
        return records

    def validate(self, state, reference):
        if (state["schema"] != SCHEMA or state["owner"] != self.owner["uuid"]
                or state["identity"] != self.identity or state["identity_sha256"] != self.identity_digest
                or state["generation"] != reference["id"] or state["sequence"] != reference["sequence"]
                or state["phase"] != reference["phase"] or state["phase"] not in PHASES):
            raise ValueError("Checkpoint schema, reference, or identity differs.")
        parent = state["parent"]
        if parent is None:
            if state["sequence"] != 1 or state["phase"] != "train" or state["cursor"]["samples"] != 0:
                raise ValueError("Only the initial generation can have scratch lineage.")
        elif (not valid_id(parent["id"]) or parent["id"] == state["generation"]
              or not 1 <= parent["sequence"] < state["sequence"] or parent["owner"] != state["owner"]
              or not re.fullmatch(r"[0-9a-f]{64}", parent["sha256"])):
            raise ValueError("Invalid parent checkpoint lineage.")
        epoch, completed, phase = state["epoch"], state["completed_epoch"], state["phase"]
        if (epoch < 1 or completed != epoch - int(phase != "epoch_complete")
                or [row["epoch"] for row in state["history"]] != list(range(1, completed + 1))
                or not isinstance(state["created_at"], str)):
            raise ValueError("Inconsistent checkpoint phase or committed history.")
        cursor, plan = state["cursor"], state["plan"]
        config = self.identity["config"]
        batch, accumulation = config["physical_batch_size"], config["accumulation_steps"]
        samples = cursor["samples"]
        microbatches = (samples + batch - 1) // batch
        groups = (microbatches + accumulation - 1) // accumulation
        size = len(plan["indices"])
        prior = state["history"][completed - 1 - int(phase == "epoch_complete")] if epoch > 1 else {}
        if (size != self.identity["train_size"] or len(plan["flips"]) != size
                or fingerprint([plan["indices"], plan["flips"]]) != plan["sha256"]
                or not 0 <= samples <= size or (samples != size and samples % (batch * accumulation))
                or samples == 0 and cursor["pixels"] != 0 or samples > 0 and cursor["pixels"] < samples
                or (phase != "train") != (samples == size)
                or cursor["microbatches"] != microbatches or cursor["groups"] != groups
                or cursor["overflows"] + cursor["updates"] != groups
                or cursor["updates"] < 0 or cursor["overflows"] < 0
                or prior.get("global_optimizer_step", 0) + cursor["updates"] != state["global_optimizer_step"]
                or prior.get("optimizer_attempts", 0) + groups != state["optimizer_attempts"]
                or state["optimizer_attempts"] != state["global_optimizer_step"] + state["overflow_total"]):
            raise ValueError("Invalid consumed cursor, window or optimizer counts.")
        for key in ("model", "optimizer", "scheduler", "scaler", "rng", "progress"):
            if not isinstance(state[key], dict):
                raise ValueError(f"Missing required state: {key}")
        if any(not state[key] for key in ("model", "optimizer", "scheduler", "rng", "progress")):
            raise ValueError("Required state is empty.")
        if config["amp"] and (not state["scaler"] or not state["rng"]["torch_cuda"]):
            raise ValueError("Missing Full AMP or CUDA RNG state.")
        if (set(state["rng"]) != {"python", "numpy", "torch_cpu", "torch_cuda"}
                or state["learning_rates"] != [group["lr"] for group in state["optimizer"]["param_groups"]]
                or bool(state["progress"]["best_point"]) != (state["best_generation"] is not None)
                or (state["best_generation"] is not None and not valid_id(state["best_generation"]))
                or not isinstance(cursor["sums"], dict) or (samples and not cursor["sums"])):
            raise ValueError("Incomplete accumulated or optimization state.")

    def load(self, reference, path=None):
        path = path if path is not None else self.backend.payload(reference)
        if (path.stat().st_size != reference["bytes"]
                or training.manifest_digest(path) != reference["sha256"]):
            raise ValueError("Checkpoint size or SHA-256 differs.")
        state = torch.load(path, map_location="cpu", weights_only=True)
        self.validate(state, reference)
        return state

    def save(self, state, *, improved=False):
        self.check_owner()
        identifier = uuid.uuid4().hex
        sequence = self.sequence + 1
        phase = state["phase"]
        best_generation = identifier if improved else self.refs.get("best.pt", {}).get("id")
        parent = ({key: self.source[key] for key in ("id", "sequence", "sha256")}
                  | {"owner": self.owner["uuid"]}) if self.source else None
        state = {**state, "schema": SCHEMA, "owner": self.owner["uuid"], "identity": self.identity,
                 "identity_sha256": self.identity_digest, "generation": identifier,
                 "parent": parent, "sequence": sequence, "best_generation": best_generation,
                 "created_at": datetime.now(timezone.utc).isoformat()}
        temporary = self.directory / f".generation-{identifier}.tmp"
        started = time.monotonic()
        self.emit("checkpoint_start", generation=identifier, phase=phase, epoch=state["epoch"],
                  samples=state["cursor"]["samples"], optimizer_step=state["global_optimizer_step"])
        try:
            with temporary.open("xb") as file:
                torch.save(state, file)
                file.flush()
                os.fsync(file.fileno())
            wrote = time.monotonic()
            reference = {"id": identifier, "sequence": sequence, "phase": phase,
                         "role": "epoch" if phase == "epoch_complete" else "step",
                         "bytes": temporary.stat().st_size, "sha256": training.manifest_digest(temporary)}
            self.load(reference, temporary)
            verified = time.monotonic()
            self.check_owner()
            self.backend.persist(temporary, reference)
            self.load(reference)
            persisted = time.monotonic()
            refs = dict(self.refs)
            if phase == "epoch_complete":
                refs["last.pt"] = reference
                if improved:
                    refs["best.pt"] = reference
            else:
                if "latest_step.pt" in refs:
                    refs["previous_step.pt"] = refs["latest_step.pt"]
                refs["latest_step.pt"] = reference
            record = {"schema": SCHEMA, "owner": self.owner["uuid"], "identity_sha256": self.identity_digest,
                      "sequence": sequence, "refs": refs}
            self.check_owner()
            self.backend.publish(record | {"record_sha256": fingerprint(record)})
            self.sequence, self.source, self.refs = sequence, reference, refs
            committed = time.monotonic()
            self.emit("checkpoint_verified", **reference, write_s=wrote - started, verify_s=verified - wrote,
                      persist_verify_s=persisted - verified, publish_s=committed - persisted,
                      total_s=committed - started)
            records = self.read_records()
            if len(records) == min(sequence, 2) and any(item == record for item in records):
                self.check_owner()
                retained = {ref["id"] for item in records for ref in item["refs"].values()}
                self.backend.rotate(retained)
                self.emit("checkpoint_rotation", generations=len(retained), references=sorted(refs))
        finally:
            temporary.unlink(missing_ok=True)
        return reference
