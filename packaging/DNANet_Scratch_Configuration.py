# Replace the Configuration cell in the connected DNANet Production v1.2.1 notebook.
# E5 is the campaign target. This Scratch attempt is capped at E3 for review.
MODE = "launch_initial"
TARGET_GPU = "a100-40gb"
MOUNT_DRIVE = True
INSTALL_REQUIREMENTS = False
AUTHENTICATE_DRIVE = True
RECLAIM_UNUSED_KERNEL_CACHE = False

PACKAGE_VERSION = "1.1.1"
PACKAGE_SHA256 = "1dc52b7c7defbe8a6f46ce30e4299b7023f6a266b0b5ed29825e594f3905092a"
COMPANION_VERSION = "1.2.1"
COMPANION_SHA256 = "dd4159604c946a43f08e80cdd29f13f7d621c6a8bfa8f0d0b57d7f802a088eeb"
DRIVE_PROJECT = Path("/content/drive/MyDrive/IRSTD-Research")
PERSISTENT_ROOT = DRIVE_PROJECT / "IRSTD-Full/E01"
PACKAGE_DIR = PERSISTENT_ROOT / "packages"
PACKAGE_PATH = PACKAGE_DIR / f"irstd-e01-full-colab-v{PACKAGE_VERSION}.zip"
COMPANION_PATH = PACKAGE_DIR / f"e01-production-v{COMPANION_VERSION}.zip"
LOCAL_WORK = Path("/content/irstd-e01-production-v1.2.0")
LOCAL_CACHE = Path("/content/irstd-e01-cache/IRDST_real_train_only")
RUN_ID = "full-e01-dnanet-reference-ds-s2026"
BENCHMARK_SESSION = "bench-dnanet-a100-40gb-be0035327977"
BENCHMARK_DIR = PERSISTENT_ROOT / "benchmarks/results" / BENCHMARK_SESSION

# Record receipts and approvals before arming the attempt. Budget values are milli-CU.
RUN_APPROVAL = ""            # Written authorization for this run, ceiling 12, and initial E3 cap.
EPOCH_APPROVAL_TOKEN = ""    # Enter full-e01-dnanet-reference-ds-s2026:through:3 after approval.
DRIVE_EVIDENCE = ""          # Saved live E01 Drive fence result and checkpoint read-back evidence.
FRESH_WRITER_EVIDENCE = ""   # Current canonical DNANet writer/head absent and production run path absent.
# Archived synthetic-e01-v110-cpu-01 covers mounted-checkpoint recovery across VMs.
REPLACEMENT_VM_EVIDENCE = "" # Record the disposable Production v1.2.1 fenced recovery pass.
CONCURRENCY_EVIDENCE = ""    # Record actual session isolation or a single-session execution plan.
BUDGET_APPROVAL = ""         # Approval for the proposed run/attempt caps and safe-pause reserve.
BALANCE_EVIDENCE = ""        # Timestamped current account balance and DNANet spend/allocation scope.
REMAINING_RUN_MILLICU = None # Remainder at the E3 billing start, after any separately booked spend inside 110 CU.
PROPOSED_RUN_MILLICU = 110_000
# 64 CU covers about 13.36 extra attached minutes beyond the high E3 projection and pause reserve.
# If needed, increase E3 within the scoped remainder while planning 43 CU for E4–E5.
ATTEMPT_MILLICU = 64_000
PAUSE_RESERVE_SECONDS = 1_200
# On each Configuration execution, enter elapsed attached minutes since the E3 billing start.
# Enter 0.0 only for a fresh billing interval. Do not backdate separately booked time.
BILLABLE_MINUTES_BEFORE_CONFIG = None
timing_recorded = (
    type(BILLABLE_MINUTES_BEFORE_CONFIG) in (int, float)
    and 0 <= BILLABLE_MINUTES_BEFORE_CONFIG < float("inf")
)
MINUTES_BEFORE_FIRST_CELL = BILLABLE_MINUTES_BEFORE_CONFIG if timing_recorded else 0.0
RUNTIME_STARTED = time.monotonic()

benchmark_review = f"{BENCHMARK_DIR / 'benchmark.json'} | A100-SXM4-40GB, batch 1, accumulation 4"
precision_review = f"{BENCHMARK_DIR / 'precision.csv'} | FP32 validation without TF32"
readiness = {
    "cuda": "Connected DNANet Colab cell [28]: SYNTHETIC PREFLIGHT PASS, A100-SXM4-40GB, cuda_tested=true",
    "linux_loader": "Connected DNANet Colab cell [28]: linux_fork=true, prefetch replay test passed",
    "cache": f"{BENCHMARK_DIR / 'benchmark.json'} | ALLOWLIST CACHE VERIFIED; reused VM-local cache",
    "drive": DRIVE_EVIDENCE,
    "manual_handoff": FRESH_WRITER_EVIDENCE,
    "replacement_vm": REPLACEMENT_VM_EVIDENCE,
    "concurrent_runs": CONCURRENCY_EVIDENCE,
    "budget": BUDGET_APPROVAL,
    "benchmark": benchmark_review,
    "precision": precision_review,
    "authorization": RUN_APPROVAL,
}
initial_epochs = 3
missing = [gate for gate, receipt in readiness.items() if not receipt.strip()]
if not BALANCE_EVIDENCE.strip():
    missing.append("balance_evidence")
if not timing_recorded:
    missing.append("billable_minutes_before_configuration")
if (
    type(REMAINING_RUN_MILLICU) is not int
    or type(ATTEMPT_MILLICU) is not int
    or not 0 < ATTEMPT_MILLICU <= REMAINING_RUN_MILLICU <= PROPOSED_RUN_MILLICU
):
    missing.append("remaining_run_millicu")
if EPOCH_APPROVAL_TOKEN != f"{RUN_ID}:through:{initial_epochs}":
    missing.append("epoch_authorization")
launch_authorized = not missing

SETTINGS = {
    "mode": MODE,
    "coordination": "manual",
    "architecture": "dnanet",
    "run_id": RUN_ID,
    "target_gpu": TARGET_GPU,
    "approved_gpu": TARGET_GPU,
    "expected_configuration": {
        "variant": "reference_deep_supervision",
        "learning_rate": 0.001,
        "seed": 2026,
        "pos_weight": 1000,
        "initialization": "from_scratch",
        "effective_batch_size": 4,
    },
    "package_sha256": PACKAGE_SHA256,
    "companion_sha256": COMPANION_SHA256,
    "drive_project": str(DRIVE_PROJECT),
    "persistent_output_root": str(PERSISTENT_ROOT),
    "local_work_root": str(LOCAL_WORK),
    "local_cache_root": str(LOCAL_CACHE),
    "extraction_timeout_seconds": 7200,
    "synthetic_cuda": MODE == "synthetic_preflight",
    "authorize_training": launch_authorized,
    "full_authorization": RUN_ID if launch_authorized else None,
    "resume_policy": "new",
    "physical_batch_size": 1,
    "accumulation_steps": 4,
    # Production v1.2.1 uses highest FP32 matmul precision and disables cuDNN TF32 for Scratch.
    "approved_validation_precision": "fp32",
    "max_epochs": 12,
    "pause_after_epoch": initial_epochs,
    "checkpoint_interval_seconds": 900,
    "execution": {
        "run_id": RUN_ID,
        "package_sha256": PACKAGE_SHA256,
        "approval": RUN_APPROVAL,
        "epoch_authorization": EPOCH_APPROVAL_TOKEN,
        "benchmark_review": benchmark_review,
        "precision_review": precision_review,
        "initial_epochs": initial_epochs,
        "initial_reviewed": [],
        "epoch5_review": "",
        "no_feasible_reviewed": [],
        "validation_batch_size": 1,
        "workers": 0,
        "pin_memory": True,
        "batch_approval": None,
        "readiness": readiness,
    },
    "budget": {
        "run_id": RUN_ID,
        "approved_run_millicu": PROPOSED_RUN_MILLICU if BUDGET_APPROVAL.strip() else None,
        "remaining_run_millicu": REMAINING_RUN_MILLICU,
        "attempt_millicu": ATTEMPT_MILLICU,
        "approval": BUDGET_APPROVAL,
        "balance_evidence": BALANCE_EVIDENCE,
        "cu_per_hour": 8.16,
        "rate_source": "user_entered",
        "rate_evidence": f"{BENCHMARK_DIR / 'benchmark.json'} | Colab resource panel, 2026-12-02, 8.16 CU/hour",
        "pause_reserve_seconds": PAUSE_RESERVE_SECONDS,
    },
    "manual_resume": None,
    "migration": None,
}

if missing:
    print("Scientific launch is disabled. Missing evidence or approval:", ", ".join(missing))
else:
    print("Scratch configured through E3. Run Execute Selected Mode separately when ready.")
