from bank_deposito.agent import LLMSettings


def clear_llm_env(monkeypatch):
    for name in (
        "LLM_PROVIDER",
        "LLM_MODEL",
        "LLM_API_KEY",
        "LLM_BASE_URL",
        "LLM_TEMPERATURE",
        "GEMINI_API_KEY",
        "GEMINI_MODEL",
    ):
        monkeypatch.delenv(name, raising=False)


def test_llm_settings_default_to_deterministic(monkeypatch):
    clear_llm_env(monkeypatch)
    settings = LLMSettings.from_env()
    assert settings.provider == "none"
    assert settings.configured is False


def test_llm_settings_read_openai_compatible_from_env(monkeypatch):
    clear_llm_env(monkeypatch)
    monkeypatch.setenv("LLM_PROVIDER", "ollama")
    monkeypatch.setenv("LLM_MODEL", "llama3.1")
    monkeypatch.setenv("LLM_BASE_URL", "http://localhost:11434/v1/")
    settings = LLMSettings.from_env()
    assert settings.provider == "openai_compatible"
    assert settings.model == "llama3.1"
    assert settings.base_url == "http://localhost:11434/v1"
    assert settings.configured is True


def test_llm_settings_keep_legacy_gemini_env(monkeypatch):
    clear_llm_env(monkeypatch)
    monkeypatch.setenv("GEMINI_API_KEY", "test-key")
    monkeypatch.setenv("GEMINI_MODEL", "gemini-test")
    settings = LLMSettings.from_env()
    assert settings.provider == "gemini"
    assert settings.model == "gemini-test"
    assert settings.configured is True


def test_llm_provider_overrides_legacy_gemini_env(monkeypatch):
    clear_llm_env(monkeypatch)
    monkeypatch.setenv("LLM_PROVIDER", "anthropic")
    monkeypatch.setenv("LLM_MODEL", "claude-test")
    monkeypatch.setenv("LLM_API_KEY", "test-key")
    monkeypatch.setenv("GEMINI_API_KEY", "legacy-key")
    settings = LLMSettings.from_env()
    assert settings.provider == "anthropic"
    assert settings.model == "claude-test"
    assert settings.api_key == "test-key"
