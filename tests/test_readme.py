"""D: the README matches the code."""

from __future__ import annotations

import re

from app.config.settings import PROJECT_ROOT, Settings

README = (PROJECT_ROOT / "README.md").read_text(encoding="utf-8")


def test_no_references_to_removed_things():
    for gone in ("streamlit", "llama3.1", "docker", "run_local.sh", ".github/workflows", "8501"):
        assert gone not in README.lower(), gone


def test_configuration_table_lists_every_setting_with_its_default():
    rows = dict(re.findall(r"^\| `([A-Z_]+)` \| ([^|]+) \|", README, re.M))
    assert {k.lower() for k in rows} == set(Settings.model_fields)
    for name, cell in rows.items():
        default = Settings.model_fields[name.lower()].default
        if name == "EMBEDDING_QUERY_INSTRUCTION":
            continue
        shown = str(default).lower() if isinstance(default, bool) else default
        assert cell.strip() == f"`{shown}`", name


def test_every_file_path_in_the_readme_exists():
    created_by_you = {"eval/questions.jsonl", "log/documind.log"}  # written at run time
    pattern = r"(?<![\w/:.])((?:[\w.-]+[\\/])+[\w.-]+\.(?:jsonl|json|py|js|css|html|log)\b)"
    paths = set(re.findall(pattern, README))
    paths = {p.replace("\\", "/") for p in paths}
    assert "scripts/eval_retrieval.py" in paths and ".vscode/launch.json" in paths
    for rel in paths - created_by_you:
        assert (PROJECT_ROOT / rel).exists(), rel


def test_windows_setup_commands_are_present():
    for cmd in (
        "pip install torch --index-url https://download.pytorch.org/whl/cu128",
        'pip install --upgrade -e ".[dev]"',
        "setx OLLAMA_FLASH_ATTENTION 1",
        "setx OLLAMA_KV_CACHE_TYPE q8_0",
        "setx OLLAMA_NUM_PARALLEL 1",
        "setx OLLAMA_MAX_LOADED_MODELS 1",
        "ollama pull qwen3.5:4b",
        "copy .env.example .env",
        'findstr /C:"relevance gate" log\\documind.log',
    ):
        assert cmd in README, cmd
