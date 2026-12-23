"""Line-count helpers for the Track 2 reuse table."""

from __future__ import annotations

from pathlib import Path

_REPO = Path(__file__).resolve().parent.parent
_CORE = Path(__file__).resolve().parent
_FRONTENDS = _CORE / "frontends"

_FRONTEND_FILES = (
    "python_frontend.py",
    "js_frontend.py",
    "c_frontend.py",
    "sql_frontend.py",
)


def loc_file(path: Path) -> dict[str, int]:
    text = path.read_text()
    lines = text.splitlines()
    physical = len(lines)
    nonempty = sum(1 for line in lines if line.strip())
    code = 0
    for line in lines:
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        code += 1
    return {"physical": physical, "nonempty": nonempty, "code": code}


def shared_core_files() -> list[Path]:
    """Language-independent core: ``rattle_core/*.py`` plus non-frontend packages.

    ``rattle_core/frontends/`` is excluded. Shared helpers used *only* by
    frontends (``ir_build.py``, ``workloads.py``, ``native.py``) are counted
    with the frontends, not the compiler core.
    """
    files = []
    for path in sorted(_CORE.glob("*.py")):
        files.append(path)
    return files


def frontend_file(name: str) -> Path:
    return _FRONTENDS / name


def loc_table() -> dict:
    shared_files = shared_core_files()
    shared = _sum(shared_files)
    frontends = {}
    for name in _FRONTEND_FILES:
        path = frontend_file(name)
        frontends[name] = {"path": str(path.relative_to(_REPO)), **loc_file(path)}
    extra = {}
    for name in ("ir_build.py", "workloads.py", "native.py", "__init__.py"):
        path = _FRONTENDS / name
        if path.is_file():
            extra[name] = {"path": str(path.relative_to(_REPO)), **loc_file(path)}
    per_lang = {}
    for key, fname in (
        ("python", "python_frontend.py"),
        ("javascript", "js_frontend.py"),
        ("c-like", "c_frontend.py"),
        ("sql", "sql_frontend.py"),
    ):
        floc = frontends[fname]["physical"]
        per_lang[key] = {
            "frontend_physical": floc,
            "shared_physical": shared["physical"],
            "reuse_pct": round(100.0 * shared["physical"] / (shared["physical"] + floc), 2),
        }
    three = (
        frontends["python_frontend.py"]["physical"]
        + frontends["js_frontend.py"]["physical"]
        + frontends["c_frontend.py"]["physical"]
    )
    return {
        "shared_core": {
            "files": [str(p.relative_to(_REPO)) for p in shared_files],
            **shared,
        },
        "frontends": frontends,
        "frontend_helpers": extra,
        "per_language_reuse": per_lang,
        "three_frontends_physical": three,
        "overall_reuse_pct": round(100.0 * shared["physical"] / (shared["physical"] + three), 2),
        "counting": (
            "physical = splitlines(); nonempty = strip nonempty; "
            "code = nonempty and not startswith '#'. "
            "reuse% = 100 * shared / (shared + that frontend). "
            "overall = 100 * shared / (shared + python+js+c)."
        ),
    }


def _sum(files: list[Path]) -> dict[str, int]:
    acc = {"physical": 0, "nonempty": 0, "code": 0}
    for path in files:
        loc = loc_file(path)
        for key in acc:
            acc[key] += loc[key]
    return acc
