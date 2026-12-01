"""The ai& settings: where they come from, and when they leave the feature off."""

from __future__ import annotations

from sakura_guardian.synthesizer import LLMConfig, llm_config

DEFAULTS = dict(
    base_url="https://api.aiand.com/v1",
    model="deepseek-ai/deepseek-v4.1-flash-1017",
    reasoning="none",
    timeout=60.0,
)


def test_the_settings_can_come_from_a_dotenv_file(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    (tmp_path / ".env").write_text(
        "# the ai& demo\n"
        "AIAND_BASE_URL=https://api.example.invalid/v1\n"
        'AIAND_MODEL="glm-test"\n'
        "AIAND_API_KEY='key-from-file'\n"
        "AIAND_TIMEOUT=12.5\n",
        encoding="utf-8",
    )
    assert llm_config() == LLMConfig(
        base_url="https://api.example.invalid/v1",
        api_key="key-from-file",
        model="glm-test",
        timeout=12.5,
    )


def test_the_key_alone_is_enough_and_the_rest_falls_back_to_the_defaults(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    (tmp_path / ".env").write_text("AIAND_API_KEY=key-from-file\n", encoding="utf-8")
    assert llm_config() == LLMConfig(api_key="key-from-file", **DEFAULTS)


def test_the_file_key_is_read_without_case(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    (tmp_path / ".env").write_text("aiand_api_key=key-from-file\n", encoding="utf-8")
    assert llm_config() == LLMConfig(api_key="key-from-file", **DEFAULTS)


def test_a_real_environment_variable_wins_over_the_file(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    (tmp_path / ".env").write_text(
        "AIAND_BASE_URL=https://file.invalid/v1\nAIAND_MODEL=glm-file\nAIAND_API_KEY=key-file\n",
        encoding="utf-8",
    )
    monkeypatch.setenv("AIAND_API_KEY", "key-shell")
    monkeypatch.setenv("AIAND_MODEL", "glm-shell")
    assert llm_config() == LLMConfig(
        base_url="https://file.invalid/v1", api_key="key-shell", model="glm-shell"
    )


def test_the_reasoning_effort_can_be_raised_or_left_unset(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("AIAND_API_KEY", "key")
    monkeypatch.setenv("AIAND_REASONING", "high")
    assert llm_config().reasoning == "high"
    monkeypatch.setenv("AIAND_REASONING", "off")  # send no reasoning setting at all
    assert llm_config().reasoning == "off"


def test_a_key_without_a_base_url_or_model_leaves_the_feature_off(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    (tmp_path / ".env").write_text(
        "AIAND_BASE_URL=https://api.example.invalid/v1\nAIAND_MODEL=glm-test\n",
        encoding="utf-8",
    )
    assert llm_config() is None  # no key: the whole feature stays off


def test_an_unparsable_timeout_falls_back_to_the_default(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("AIAND_API_KEY", "key")
    monkeypatch.setenv("AIAND_TIMEOUT", "soon")
    assert llm_config() == LLMConfig(api_key="key", **DEFAULTS)


def test_without_a_key_anywhere_there_is_no_configuration(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    assert llm_config() is None
