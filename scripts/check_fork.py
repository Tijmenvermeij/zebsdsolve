"""Run this fork's checks in one go.

    python scripts/check_fork.py [--gpu] [--browser]

Always: the host unit tests (zig build test), the wasm, and the app modules' tests in web/tests
that need no browser (node; fitted-pose.mjs loads the wasm). --gpu adds the Python suites in tests/ on a fresh native build (needs a GPU,
numpy and h5py; test_api.py and test_app.py stay with CI, as they take long on a software GPU
and need an installed wheel). --browser adds the browser tests in web/tests that need no private
acquisition (headless Chrome with WebGPU; CHROME overrides the browser found). Every check runs;
the failures are listed at the end and make the exit status nonzero.

Zig comes from $ZIG, else from python scripts/fetch_deps.py, as for the wheels.
"""
import os
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from build_wheels import zig  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
WEB_TESTS = ROOT / "web" / "tests"
# Browser tests that need an acquisition outside the repository (their first argument).
NEEDS_ACQUISITION = {"automatic-oxford-browser.mjs", "batch-browser.mjs", "stored-overview-browser.mjs"}


def main(args):
    unknown = set(args) - {"--gpu", "--browser"}
    if unknown:
        raise SystemExit(__doc__)
    checks = [[zig(), "build", "test"], [zig(), "build", "wasm"]]
    checks += [["node", t] for t in sorted(WEB_TESTS.glob("*.mjs")) if not t.name.endswith("browser.mjs")]
    if "--gpu" in args:
        checks.append([zig(), "build", "-Doptimize=ReleaseFast"])
        checks += [[sys.executable, t] for t in sorted((ROOT / "tests").glob("test_*.py")) if t.name not in ("test_api.py", "test_app.py")]
    if "--browser" in args:
        checks += [["node", t] for t in sorted(WEB_TESTS.glob("*-browser.mjs")) if t.name not in NEEDS_ACQUISITION]
    # Test modules import the package from python/ and shared fixtures from tests/.
    path = os.pathsep.join(filter(None, [str(ROOT / "python"), str(ROOT / "tests"), os.environ.get("PYTHONPATH")]))
    env = {**os.environ, "PYTHONPATH": path, "ZEBSDSOLVE_TESTDATA": os.environ.get("ZEBSDSOLVE_TESTDATA", str(ROOT / "testdata"))}
    failed = []
    for check in checks:
        name = " ".join(str(Path(c).relative_to(ROOT)) if Path(c).is_relative_to(ROOT) else str(c) for c in check)
        print(f"── {name}", flush=True)
        if subprocess.run(check, cwd=ROOT, env=env).returncode:
            failed.append(name)
    print(f"{len(checks) - len(failed)} of {len(checks)} checks passed")
    for name in failed:
        print(f"FAILED {name}")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
