"""Web interface (C8) and the VS Code launch configuration (C9)."""

from __future__ import annotations

import json
import re
import shutil
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
APP_JS = (ROOT / "web" / "app.js").read_text(encoding="utf-8")
NODE = shutil.which("node")
UUID_V4 = re.compile(r"^[0-9a-f]{8}-[0-9a-f]{4}-4[0-9a-f]{3}-[89ab][0-9a-f]{3}-[0-9a-f]{12}$")


def _function(name: str) -> str:
    """Source of a top-level `function name(...) {...}` / `async function` in app.js."""
    match = re.search(rf"^(async )?function {name}\(.*?^}}$", APP_JS, re.S | re.M)
    assert match, f"{name} not found in app.js"
    return match.group(0)


def _node(script: str) -> str:
    out = subprocess.run(
        [NODE, "-e", script], capture_output=True, text=True, timeout=30, check=True
    )
    return out.stdout.strip()


def test_random_uuid_is_only_called_behind_a_feature_check():
    code = re.sub(r"^\s*//.*$", "", APP_JS, flags=re.M)  # ignore comments
    calls = re.findall(r"randomUUID\(\)", code)
    body = _function("newId")
    assert len(calls) == 1 and "c.randomUUID()" in body  # the guarded call inside newId
    assert "typeof c.randomUUID" in body


@pytest.mark.skipif(NODE is None, reason="node is not installed")
@pytest.mark.parametrize(
    "crypto",
    [
        "undefined",  # very old browser
        "{}",  # http://<ip>: crypto exists but randomUUID does not
        "{ getRandomValues: (a) => { a.fill(7); return a; } }",
    ],
)
def test_new_id_works_without_crypto_random_uuid(crypto):
    script = f"""
    const id = (function (globalThis) {{
      {_function("newId")};
      return newId();
    }})({{ crypto: {crypto} }});
    console.log(id);
    """
    assert UUID_V4.match(_node(script))


@pytest.mark.skipif(NODE is None, reason="node is not installed")
def test_empty_document_list_shows_the_hint_instead_of_a_stuck_entry():
    hint = re.search(r"const DOCS_HINT = (`.*?`);", APP_JS).group(1)
    script = f"""
    const DOCS_HINT = {hint};
    const list = {{ innerHTML: '<li class="dot busy"><span>x</span><small>reading</small></li>' }};
    const $ = () => list;
    const api = async () => [];
    const escape = (s) => s;
    {_function("loadDocuments")}
    loadDocuments().then(() => console.log(list.innerHTML));
    """
    html = _node(script)
    assert 'class="hint"' in html and "reading" not in html


def test_launch_json_runs_uvicorn_on_localhost_with_utf8():
    config = json.loads((ROOT / ".vscode" / "launch.json").read_text(encoding="utf-8"))
    launch = config["configurations"][0]
    assert launch["module"] == "uvicorn"
    assert launch["args"][:1] == ["app.main:app"]
    assert launch["args"][1:] == ["--host", "127.0.0.1", "--port", "8000"]
    assert launch["env"]["PYTHONUTF8"] == "1"
