# Replace the Execute Selected Mode cell. Reuses the verified release from staging.
from signal import SIGINT

if MODE != "inspect_environment":
    if (
        MODE in {"launch_initial", "continue_authorized", "finalize_safe"}
        and SETTINGS.get("authorize_training") is not True
    ):
        raise PermissionError("Complete the Configuration evidence and authorize this attempt first.")
    release = globals().get("verified_release")
    if release is None or release[0] != (PACKAGE_SHA256, COMPANION_SHA256):
        raise RuntimeError("Run the Production v1.2.1 verified release staging cell first.")
    _, project, manifest, companion_files = release
    if not 0 <= MINUTES_BEFORE_FIRST_CELL < float("inf"):
        raise ValueError("Enter finite, nonnegative elapsed minutes before Configuration.")
    if AUTHENTICATE_DRIVE and MODE in {"verify_fence", "launch_initial", "continue_authorized", "finalize_safe"}:
        auth.authenticate_user()
    if RECLAIM_UNUSED_KERNEL_CACHE:
        gc.collect()
        loaded_torch = sys.modules.get("torch")
        if loaded_torch is not None and loaded_torch.cuda.is_initialized():
            loaded_torch.cuda.empty_cache()
            print("Released unused kernel CUDA cache.", flush=True)

    request = {
        "project": str(project),
        "manifest": manifest,
        "settings": SETTINGS | {"mode": MODE},
        "started": RUNTIME_STARTED - 60 * MINUTES_BEFORE_FIRST_CELL,
    }
    with TemporaryDirectory(dir=LOCAL_WORK) as scratch:
        worker_root = Path(scratch)
        for name, data in companion_files.items():
            (worker_root / name).write_bytes(data)
        request_path = worker_root / "request.json"
        request_path.write_text(json.dumps(request, allow_nan=False), encoding="utf-8")
        environment = os.environ | {
            "PYTHONPATH": os.pathsep.join((str(worker_root), str(project / "notebooks"))),
            "PYTHONUNBUFFERED": "1",
        }
        command = [sys.executable, "-u", str(worker_root / "e01_colab_production.py")]
        with request_path.open("rb") as request_stream, subprocess.Popen(
            command, stdin=request_stream, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
            text=True, encoding="utf-8", errors="replace", bufsize=1, env=environment,
        ) as process:
            try:
                for line in process.stdout:
                    print(line, end="", flush=True)
                returncode = process.wait()
            except KeyboardInterrupt:
                if process.poll() is None:
                    process.send_signal(SIGINT)
                    for line in process.stdout:
                        print(line, end="", flush=True)
                    process.wait()
                raise
        if returncode != 0:
            raise subprocess.CalledProcessError(returncode, command)
