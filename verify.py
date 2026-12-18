"""Offline release checks using only the Python standard library."""
import ast
import csv
import hashlib
import json
from pathlib import Path
from scripts.analysis.comparison import comparison
from demo.registry import ModelRegistry, PROJECT, verify_release_support
from download_weights import read_manifest, verify as verify_file


def check(condition, name):
    if not condition:
        raise ValueError(name)


def verify_release():
    verify_release_support()
    _, rows, _ = read_manifest()
    release = PROJECT / "release/v1.0.0"
    staged = PROJECT / "release-assets/v1.0.0"
    extras = [release / "checkpoints.json", PROJECT / "THIRD_PARTY_NOTICES.md",
              *sorted((PROJECT / "notices").glob("*.txt"))]
    expected = [r["sha256"] + "  " + r["asset"] for r in rows]
    expected.extend(hashlib.sha256(f.read_bytes()).hexdigest() + "  " + f.name for f in extras)
    sums = release / "SHA256SUMS"
    check(sums.read_text().splitlines() == expected, "release checksums")
    extras.append(sums)
    manifest = json.loads((release / "checkpoints.json").read_bytes())
    check(manifest["support_assets"] == [f.name for f in extras], "support assets")
    if staged.exists():
        check({f.name for f in staged.iterdir()} ==
              set(manifest["release_assets"] + manifest["support_assets"]), "staged inventory")
        for row in rows:
            verify_file(staged / row["asset"], row)
        for file in extras:
            check((staged / file.name).read_bytes() == file.read_bytes(), file.name)
        print("Verified eight staged weights and six supporting assets.")
    else:
        print("Manifest verified. Local release staging directory absent, binaries unchecked.")


def verify():
    verify_release()
    for line in (PROJECT / "repro/SHA256SUMS").read_text().splitlines():
        digest, name = line.split("  ", 1)
        check(hashlib.sha256((PROJECT / name).read_bytes()).hexdigest() == digest, name)
    for folder in ["tests", "notebooks", "demo", "packaging", "scripts/analysis", "."]:
        for path in (PROJECT / folder).glob("*.py"):
            compile(path.read_bytes(), str(path), "exec")
    for path in (PROJECT / "notebooks").glob("*.ipynb"):
        notebook = json.loads(path.read_bytes())
        for cell in notebook["cells"]:
            if cell["cell_type"] == "code":
                check(not cell.get("outputs") and cell.get("execution_count") is None, path)
                source = "".join(cell["source"])
                compile(source, str(path), "exec", ast.PyCF_ALLOW_TOP_LEVEL_AWAIT)
                if path.name.startswith("27_All") and "# Evaluation implementation\n" in source:
                    evaluator = source.split("# Evaluation implementation\n", 1)[1].rstrip()
    registry = ModelRegistry()
    check(hashlib.sha256(evaluator.encode()).hexdigest() == registry.configuration["implementation_sha256"], "27")
    check(len(registry.checkpoints) == 8 and len(registry.aliases) == 10, "roster")
    for name, expected in [("final_test/full_test_metrics.csv", 172),
                           ("cross_dataset/cross_dataset_metrics.csv", 344)]:
        with (PROJECT / "results" / name).open(encoding="utf-8") as stream:
            rows = list(csv.DictReader(stream))
        check(len(rows) == expected, name)
        check({r["checkpoint"] for r in rows} == set(registry.checkpoints), "checkpoints")
        print(name, len(rows), "rows")
    table, chart = comparison(registry.checkpoints)
    readme = (PROJECT / "README.md").read_text(encoding="utf-8")
    check("\n".join(line for line in readme.splitlines() if line.startswith("|")) == table, "README comparison")
    check((PROJECT / "figures/comparison.svg").read_text(encoding="utf-8") == chart, "chart")
    print("Integrity, syntax, evaluator, registry and metric coverage passed.")


if __name__ == "__main__":
    verify()
