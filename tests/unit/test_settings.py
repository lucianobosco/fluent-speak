"""Tests de la carga de configuración."""

from __future__ import annotations

from fluent_speak.kernel.settings import (
    SETTINGS_ENV_VAR,
    Settings,
    load_settings,
    resolve_settings_path,
)


def _write(tmp_path, body: str):
    path = tmp_path / "settings.toml"
    path.write_text(body, encoding="utf-8")
    return path


def test_missing_file_falls_back_to_defaults(tmp_path):
    settings = load_settings(tmp_path / "no-existe.toml")

    assert settings == Settings()
    assert settings.llm.provider == "ollama"
    assert settings.vad.sensitivity == 2


def test_values_from_toml_override_defaults(tmp_path):
    path = _write(
        tmp_path,
        """
        [llm]
        provider = "groq"
        model = "llama-3.3-70b-versatile"

        [tts]
        voice = "es-AR-ElenaNeural"
        """,
    )

    settings = load_settings(path)

    assert settings.llm.provider == "groq"
    assert settings.tts.voice == "es-AR-ElenaNeural"
    # Las secciones ausentes conservan los defaults
    assert settings.stt.model == "base"


def test_legacy_silence_level_maps_to_sensitivity(tmp_path):
    path = _write(tmp_path, "[vad]\nsilence_level = 3\n")

    assert load_settings(path).vad.sensitivity == 3


def test_unknown_keys_are_ignored(tmp_path):
    path = _write(tmp_path, '[llm]\nprovider = "ollama"\ninventada = 42\n')

    assert load_settings(path).llm.provider == "ollama"


def test_api_key_falls_back_to_environment(tmp_path, monkeypatch):
    monkeypatch.setenv("GROQ_API_KEY", "gsk_desde_el_entorno")
    path = _write(tmp_path, '[llm]\nprovider = "groq"\napi_key = ""\n')

    assert load_settings(path).llm.api_key == "gsk_desde_el_entorno"


def test_environment_wins_over_the_file(tmp_path, monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "sk_entorno")
    path = _write(tmp_path, '[llm]\nprovider = "openai"\napi_key = "sk_fichero"\n')

    assert load_settings(path).llm.api_key == "sk_entorno"


def test_ollama_does_not_pick_up_foreign_api_keys(tmp_path, monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "sk_entorno")
    path = _write(tmp_path, '[llm]\nprovider = "ollama"\n')

    assert load_settings(path).llm.api_key == ""


def test_ollama_host_can_be_overridden_from_the_environment(tmp_path, monkeypatch):
    monkeypatch.setenv("OLLAMA_HOST", "http://ollama:11434")
    path = _write(tmp_path, '[llm]\nhost = "http://localhost:11434"\n')

    assert load_settings(path).llm.host == "http://ollama:11434"


def test_settings_path_prefers_the_environment_variable(tmp_path, monkeypatch):
    path = _write(tmp_path, '[llm]\nprovider = "groq"\n')
    monkeypatch.setenv(SETTINGS_ENV_VAR, str(path))

    assert resolve_settings_path() == path
    assert load_settings().llm.provider == "groq"


def test_settings_path_falls_back_to_the_working_directory(tmp_path, monkeypatch):
    monkeypatch.delenv(SETTINGS_ENV_VAR, raising=False)
    (tmp_path / "config").mkdir()
    (tmp_path / "config" / "settings.toml").write_text('[tts]\nvoice = "desde-cwd"\n')
    monkeypatch.chdir(tmp_path)

    assert load_settings().tts.voice == "desde-cwd"


def test_to_dict_round_trips_sections():
    data = Settings().to_dict()

    assert set(data) == {"llm", "stt", "tts", "vad", "speaker", "keyboard"}
    assert data["keyboard"]["toggle_key"] == "f9"
