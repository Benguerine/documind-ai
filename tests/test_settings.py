"""B7: paths resolved against the project folder, UTF-8 log file."""

from __future__ import annotations

from app.config import settings as settings_module
from app.config.settings import PROJECT_ROOT, Settings, resolve_path
from tests import conftest


def test_project_root_is_the_folder_with_pyproject():
    assert (PROJECT_ROOT / "pyproject.toml").is_file()


def test_relative_paths_do_not_depend_on_the_working_directory(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    assert resolve_path("./chroma_db") == PROJECT_ROOT / "chroma_db"
    assert resolve_path("uploaded_documents") == PROJECT_ROOT / "uploaded_documents"
    absolute = tmp_path / "elsewhere"
    assert resolve_path(str(absolute)) == absolute


def test_sqlite_url_is_absolute(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    url = Settings(sqlite_db_path="./app.db").sqlite_url
    assert url == f"sqlite:///{(PROJECT_ROOT / 'app.db').as_posix()}"


def test_env_file_is_read_from_the_project_folder():
    assert conftest.ORIGINAL_ENV_FILE == PROJECT_ROOT / ".env"


def test_log_file_is_utf8_in_the_configured_folder(tmp_path):
    from app.config.logging import configure_logging, logger

    settings_module.get_settings.cache_clear()
    configure_logging()
    try:
        logger.info("السداسي الثالث — matière")
        logger.complete()
    finally:
        logger.remove()
    log_file = tmp_path / "log" / "documind.log"
    assert "السداسي الثالث — matière" in log_file.read_bytes().decode("utf-8")


def test_env_example_lists_every_setting_with_its_default():
    example = (PROJECT_ROOT / ".env.example").read_text(encoding="utf-8")
    values = dict(
        line.split("=", 1)
        for line in example.splitlines()
        if line.strip() and not line.startswith("#")
    )
    documented = {k.lower() for k in values}
    fields = set(Settings.model_fields) - {"embedding_query_instruction"}  # multi-line prompt
    assert documented == fields
    for name in fields:
        default = Settings.model_fields[name].default
        raw = values[name.upper()]
        parsed = {"true": True, "false": False}.get(raw, raw)
        assert type(default)(parsed) == default, f"{name}: .env.example={raw!r} default={default!r}"
