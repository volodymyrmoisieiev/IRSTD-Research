# Run second to authorize one U-Net attempt through E12.
import math
import time
from decimal import Decimal, InvalidOperation, ROUND_CEILING, ROUND_FLOOR


def unet_ready():
    unet_require(UNET_REPORT.is_file(), "Run the U-Net Automated Preparation cell first.")
    report = unet_read(UNET_REPORT)
    binding = {"schema": UNET_SCHEMA, "boot": unet_boot(), "run": UNET_RUN, "pins": PINS}
    unet_require(report.get("binding") == binding and report.get("status") == "ready",
                 f"Preparation is incomplete on this runtime. Recorded blocker: {report.get('blocker')}")
    steps = report["steps"]
    unet_require(all(gate in steps for gate in ("runtime", "writer", "cache", "precision",
                                               "benchmark", "shared", "recovery", "publication"))
                 and report["scientific_optimizer_updates"] == 0, "U-Net readiness receipts are incomplete.")
    unet_require(steps["publication"] == unet_fence_evidence(),
                 "U-Net checkpoint publication acceptance changed. Rerun preparation.")
    for gate in ("benchmark", "precision"):
        item = steps[gate]
        path = (UNET_ROOT / "benchmarks/results" / BENCH_SESSION / "benchmark.json"
                if item["reused"] else Path(item["source"]))
        unet_require(item["gpu_type"] == steps["runtime"]["gpu_type"] and path.is_file()
                     and unet_sha(path) == item["sha256"], f"The {gate} receipt has changed. Rerun preparation.")
    unet_require(UNET_RECOVERY_RECEIPT.is_file() and unet_sha(UNET_RECOVERY_RECEIPT) == steps["recovery"]["receipt_sha256"],
                 "The numerical recovery receipt changed. Rerun preparation.")
    return report


def unet_decimal(prompt, *, allow_zero=False):
    try:
        value = Decimal(input(prompt).strip())
    except InvalidOperation as error:
        raise ValueError("Enter a finite decimal number.") from error
    unet_require(value.is_finite() and (value >= 0 if allow_zero else value > 0), "Enter a finite number in the requested range.")
    return value


def unet_millicu(cu, rounding=ROUND_FLOOR):
    return int((cu * 1000).to_integral_value(rounding=rounding))


def unet_cost(seconds, rate, rounding=ROUND_CEILING):
    return unet_millicu(Decimal(str(seconds)) * rate / 3600, rounding)


def unet_allowance(*, available, campaign, attempt, spent, reserve, minimum):
    unet_require(campaign > 0 and attempt > 0, "Enter approved campaign and attempt limits.")
    remaining = campaign - spent
    unet_require(0 < remaining <= available, "The remaining U-Net campaign exceeds available CU after account reserves.")
    unet_require(attempt <= remaining, "Approved attempt exceeds the remaining U-Net campaign limit.")
    unet_require(attempt > reserve, "The attempt allowance has reached its safe-pause reserve.")
    unet_require(attempt >= minimum,
                 f"The attempt allowance is {attempt / 1000:.3f} CU. Allocate at least {minimum / 1000:.3f} CU from now.")
    return remaining


def unet_target(writer):
    unet_require(writer["state"] == "released", "The existing U-Net run needs a verified writer release.")
    unet_require(not writer["operator_pause_present"], "The prior operator pause request is still present. Reconcile it before continuation.")
    state = writer["verified"]
    completed = state["completed_epoch"]
    unet_require(state["max_epochs"] == UNET_FINAL_EPOCH and state["validation_amp"] is False,
                 "The existing U-Net scientific settings differ.")
    unet_require(0 <= completed < UNET_FINAL_EPOCH, f"The U-Net campaign already reached E{completed}.")
    return completed, "continue_authorized"


def unet_recovery_projection(state, evidence):
    seconds = 0.0
    full_train = UNET_ROLES["full_train"]
    for epoch in range(state["completed_epoch"] + 1, UNET_FINAL_EPOCH + 1):
        samples = full_train - state["samples"] if epoch == state["epoch"] else full_train
        train_seconds = samples / evidence["train_fps"]
        interval = 300 if epoch == 1 else 900
        checkpoint_count = max(0, math.ceil(train_seconds / interval) - 1) + (2 if samples else 1)
        seconds += (train_seconds + UNET_ROLES["full_epoch_selection"] / evidence["validation_fps"]
                    + checkpoint_count * evidence["checkpoint_seconds"])
    return seconds


def unet_transition(runtime, writer):
    state = writer["verified"]
    source_gpu, target_gpu = state["source_gpu"], runtime["gpu_type"]
    source, target = state["source_runtime"], runtime["checkpoint_runtime"]
    differences = {key for key in source.keys() | target.keys() if source.get(key) != target.get(key)}
    allowed = {"cuda_devices", "driver"} if source_gpu != target_gpu else set()
    unet_require(not (differences - allowed),
                 f"Checkpoint numerical environment differs in {', '.join(sorted(differences - allowed))}.")
    if source_gpu == target_gpu:
        return None
    checkpoint = state["checkpoint"]
    token = f"{UNET_RUN}:{source_gpu}-to-{target_gpu}:{checkpoint['id']}:{checkpoint['sha256']}"
    print(f"Verified {source_gpu.upper()} to {target_gpu.upper()} transition from generation {checkpoint['id']}. "
          f"Runtime differences: {', '.join(sorted(differences))}. Cross-GPU continuation can change floating-point results.",
          flush=True)
    return token


def unet_build_settings(report, writer, mode, plan, approval, migration=None):
    steps = report["steps"]
    benchmark, precision, shared = (steps[key] for key in ("benchmark", "precision", "shared"))
    gpu = steps["runtime"]["gpu_type"]
    recovery = steps["recovery"]
    receipt = f"{UNET_REPORT} | {report['updated_utc']}"
    bench_ref = f"{benchmark['source']} | SHA-256 {benchmark['sha256']} | {gpu.upper()} U-Net 1x4"
    precision_ref = f"{precision['source']} | SHA-256 {precision['sha256']} | FP32 without TF32"
    if mode == "continue_authorized":
        bench_ref = writer["verified"]["benchmark_review"]
        precision_ref = writer["verified"]["precision_review"]
    readiness = {
        "cuda": f"{receipt} | live {gpu.upper()} inspected | applicable CUDA benchmark {benchmark['sha256']}",
        "linux_loader": f"{receipt} | Linux Colab runtime, registered DataLoader workers=0",
        "cache": f"{receipt} | allowlist {steps['cache']['cache_receipt_sha256']}",
        "drive": (f"E01 notebook fence acceptance SHA-256 {shared['drive']['receipt_sha256']} | "
                  f"U-Net reconciliation acceptance SHA-256 {steps['publication']['receipt_sha256']}"),
        "manual_handoff": f"{writer['file_id']} | {writer['state']} | {writer['writer']} | {writer['head']}",
        "replacement_vm": f"{shared['replacement_vm']['file']} | SHA-256 {shared['replacement_vm']['sha256']}",
        "concurrent_runs": (
            f"Independent U-Net launch on {gpu.upper()} runtime {steps['runtime']['runtime_id']}. "
            f"Dedicated run path {writer['path']}, notebook writer {writer['file_id']}, "
            f"VM-local cache {UNET_CACHE} and reconciled account reserve in the budget receipt."
        ),
        "budget": plan["approval"],
        "benchmark": f"{receipt} | {benchmark['source']} | SHA-256 {benchmark['sha256']}",
        "precision": f"{receipt} | {precision['source']} | SHA-256 {precision['sha256']}",
        "authorization": approval,
    }
    return {
        "mode": mode, "coordination": "manual", "architecture": "unet", "run_id": UNET_RUN,
        "target_gpu": gpu, "approved_gpu": gpu, "expected_configuration": UNET_EXPECTED,
        "package_sha256": PINS[PACKAGE], "companion_sha256": PINS[COMPANION],
        "drive_project": str(UNET_DRIVE), "persistent_output_root": str(UNET_ROOT),
        "local_work_root": str(UNET_WORK), "local_cache_root": str(UNET_CACHE),
        "authorize_training": True, "full_authorization": UNET_RUN,
        "resume_policy": "new" if mode == "launch_initial" else "required",
        "physical_batch_size": 1, "accumulation_steps": 4, "approved_validation_precision": "fp32",
        "max_epochs": UNET_FINAL_EPOCH, "pause_after_epoch": UNET_FINAL_EPOCH, "checkpoint_interval_seconds": 900,
        "precision_recovery": recovery, "checkpoint_publication": steps["publication"],
        "execution": {
            "run_id": UNET_RUN, "package_sha256": PINS[PACKAGE], "approval": approval,
            "epoch_authorization": f"{UNET_RUN}:through:{UNET_FINAL_EPOCH}", "benchmark_review": bench_ref,
            "precision_recovery": recovery, "checkpoint_publication": steps["publication"],
            "checkpoint_cadence_seconds": {"E1": 300, "E2_to_E12": 900},
            # initial_epochs is part of the frozen checkpoint identity.
            "precision_review": precision_ref, "initial_epochs": 3, "initial_reviewed": [],
            "no_feasible_reviewed": [], "validation_batch_size": 1, "review_pause_policy": UNET_REVIEW_POLICY,
            "workers": 0, "pin_memory": True, "batch_approval": None, "readiness": readiness,
        },
        "budget": plan, "manual_resume": None, "migration": migration,
        "resume_checkpoint": writer["verified"]["checkpoint"] if mode == "continue_authorized" else None,
        "resume_head": writer["head"],
        "resume_completed_epoch": writer["verified"]["completed_epoch"] if mode == "continue_authorized" else None,
    }


def unet_configure():
    report = unet_ready()
    steps = report["steps"]
    runtime = steps["runtime"]
    gpu = runtime["gpu_type"]
    writer = unet_worker("writer", full_check=True)
    ledger = unet_read(UNET_LEDGER) if UNET_LEDGER.is_file() else None
    if ledger and (ledger["boot"] != unet_boot() or ledger.get("gpu_type", "t4") != gpu):
        unet_require(writer["state"] == "released", "The prior U-Net campaign accounting belongs to a different runtime.")
        ledger = None
    completed, mode = unet_target(writer)
    recovery = unet_recovery_evidence(report, writer)
    unet_require(recovery == steps["recovery"], "The U-Net recovery authorization inputs changed. Rerun preparation.")
    transition = unet_transition(runtime, writer) if mode == "continue_authorized" else None
    print(f"{UNET_RUN} | {gpu.upper()} | {mode} through E{UNET_FINAL_EPOCH} | completed E{completed}", flush=True)
    rate = unet_decimal(f"Observed or separately established {gpu.upper()} CU/hour: ")
    balance = unet_millicu(unet_decimal("Current account balance in CU: "))
    account_reserve = unet_millicu(unet_decimal("CU reserved outside this U-Net campaign, including shared reserve (0 if none): ",
                                               allow_zero=True), ROUND_CEILING)
    prior_spend = ledger.get("prior_spent_millicu", 0) if ledger else 0
    if ledger is None and mode == "continue_authorized":
        budget = writer["budget"]
        prior_spend = unet_millicu(unet_decimal("Reconciled U-Net CU spent before this runtime began (0 if none): ",
                                               allow_zero=True), ROUND_CEILING)
        unet_require(prior_spend >= budget["approved_run_millicu"] - budget["remaining_run_millicu"],
                     "Prior spend is below the estimate recorded in the preceding U-Net attempt.")
    elapsed = unet_decimal(f"Total {gpu.upper()} billable minutes for this U-Net runtime, including preparation and prior attempts here: ",
                           allow_zero=True)
    recorded_at = time.monotonic()
    elapsed_seconds = float(elapsed * 60)
    minimum_elapsed = recorded_at - report["started_monotonic"]
    if ledger:
        minimum_elapsed = max(minimum_elapsed, ledger["elapsed_seconds"] + recorded_at - ledger["recorded_monotonic"])
    # Allow one minute of operator rounding. Charge the larger observed/local duration.
    unet_require(math.isfinite(elapsed_seconds) and elapsed_seconds + 60 >= minimum_elapsed,
                 f"Elapsed time omits some of the {gpu.upper()} preparation or previously recorded billable time.")
    elapsed_seconds = max(elapsed_seconds, minimum_elapsed)
    previous_rate = Decimal(ledger["accounting_rate"]) if ledger else rate
    accounting_rate = max(rate, previous_rate)
    spent = prior_spend + unet_cost(elapsed_seconds, accounting_rate)
    reserve = unet_cost(SAFE_PAUSE_SECONDS, accounting_rate)
    nominal = unet_recovery_projection(writer["verified"], recovery)
    minimum = unet_cost(nominal * (1 + TIME_MARGIN) + SAFE_PAUSE_SECONDS, accounting_rate)
    print(f"Accepted BF16 Train {recovery['train_fps']:.2f} frames/s | FP32 Validation "
          f"{recovery['validation_fps']:.2f} frames/s | checkpoint {recovery['checkpoint_seconds']:.2f}s | "
          f"nominal remaining {nominal / 3600:.2f} hours.", flush=True)
    print(f"Projected through E{UNET_FINAL_EPOCH} at {accounting_rate} CU/hour, with 15% timing margin and safe-pause reserve "
          f"| from now {minimum / 1000:.3f} CU | total including {spent / 1000:.3f} CU already spent "
          f"{(spent + minimum) / 1000:.3f} CU.", flush=True)
    campaign = unet_millicu(unet_decimal(f"Approved total U-Net campaign budget through E{UNET_FINAL_EPOCH}, in CU: "))
    attempt = unet_millicu(unet_decimal("Approved allowance for this U-Net attempt from now, in CU: "))
    remaining = unet_allowance(available=balance - account_reserve, campaign=campaign, attempt=attempt,
                               spent=spent, reserve=reserve, minimum=minimum)
    token = f"{UNET_RUN}:through:{UNET_FINAL_EPOCH}"
    recovery_token = f"{token}:{UNET_RECOVERY_VERSION}"
    unet_require(input(f"To authorize the verified BF16 recovery through E12, type {recovery_token}: ").strip() == recovery_token,
                 "Training remains disabled. The run-bound authorization was not entered.")
    approval = f"{unet_now()} | explicit operator authorization {recovery_token}"
    plan = {
        "run_id": UNET_RUN, "approved_run_millicu": campaign, "remaining_run_millicu": remaining,
        "attempt_millicu": attempt, "approval": approval + f" | approved attempt {attempt / 1000:.3f} CU",
        "balance_evidence": (f"{approval} | observed balance {balance / 1000:.3f} CU | "
                             f"operator-entered account reserves {account_reserve / 1000:.3f} CU | "
                             f"estimated spend {spent / 1000:.3f} CU"),
        "cu_per_hour": float(accounting_rate), "rate_source": "user_entered",
        "rate_evidence": f"{approval} | operator-entered {gpu.upper()} rate {rate} CU/h | budgeting at {accounting_rate} CU/h",
        "pause_reserve_seconds": SAFE_PAUSE_SECONDS,
    }
    migration = {"token": transition, "evidence": approval} if transition else None
    settings = unet_build_settings(report, writer, mode, plan, approval, migration)
    print(f"Armed through E{UNET_FINAL_EPOCH}. Run U-Net Live Execution on this {gpu.upper()} when ready.", flush=True)
    return {
        "settings": settings, "readiness_sha256": unet_sha(UNET_REPORT), "writer": writer,
        "boot": unet_boot(), "recorded_monotonic": recorded_at, "elapsed_seconds": elapsed_seconds,
        "accounting_rate": str(accounting_rate), "start_head": writer["head"],
        "gpu_type": gpu, "prior_spent_millicu": prior_spend,
        "ledger_sha256": unet_sha(UNET_LEDGER) if ledger else None,
    }


if __name__ == "__main__":
    UNET_ARMED = None
    if "unet_prepare" not in globals():
        raise RuntimeError("Run the U-Net Automated Preparation cell in this runtime first.")
    UNET_ARMED = unet_configure()
