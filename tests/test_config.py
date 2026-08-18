"""Configuration layering, validation and the secrets-never-in-YAML rule."""

from __future__ import annotations

import pytest

from deskagent.config import ConfigError, Settings, env_overrides, load_settings
from deskagent.util import deep_merge, expand_env, set_in


# ---------------------------------------------------------------------------
# Merge helpers
# ---------------------------------------------------------------------------
def test_deep_merge_merges_nested_mappings():
    base = {"a": {"x": 1, "y": 2}, "b": 3}

    merged = deep_merge(base, {"a": {"y": 20}, "c": 4})

    assert merged == {"a": {"x": 1, "y": 20}, "b": 3, "c": 4}


def test_deep_merge_replaces_lists_instead_of_appending():
    """A profile setting wake.phrases must replace the defaults, not extend them."""
    merged = deep_merge({"wake": {"phrases": ["hey deskagent"]}}, {"wake": {"phrases": ["oi bot"]}})

    assert merged["wake"]["phrases"] == ["oi bot"]


def test_deep_merge_does_not_touch_its_inputs():
    base = {"a": {"x": 1}}

    deep_merge(base, {"a": {"x": 2}})

    assert base == {"a": {"x": 1}}


def test_set_in_creates_missing_levels():
    assert set_in({}, ("a", "b", "c"), 1) == {"a": {"b": {"c": 1}}}


def test_set_in_rejects_an_empty_path():
    with pytest.raises(ValueError, match="must not be empty"):
        set_in({}, (), 1)


def test_expand_env_supports_defaults_and_walks_containers():
    env = {"HOST": "example.com"}

    result = expand_env(
        {
            "url": "https://${HOST}/v1",
            "fallback": "${MISSING:-https://localhost}",
            "n": [1, "${HOST}"],
        },
        env,
    )

    assert result == {
        "url": "https://example.com/v1",
        "fallback": "https://localhost",
        "n": [1, "example.com"],
    }


def test_expand_env_of_an_unset_variable_leaves_no_placeholder_behind():
    assert expand_env("${NOPE}", {}) == ""


# ---------------------------------------------------------------------------
# Precedence
# ---------------------------------------------------------------------------
BASE = {"models": {"chat": "default-chat"}, "agent": {"temperature": 0.1}}


def test_profile_overrides_defaults(config_root):
    root = config_root(BASE, {"work": {"models": {"chat": "profile-chat"}}})

    settings = load_settings("work", root=root, env={}, load_dotenv_file=False)

    assert settings.models.chat == "profile-chat"
    assert settings.agent.temperature == 0.1
    assert settings.profile == "work"


def test_environment_overrides_the_profile(config_root):
    root = config_root(BASE, {"work": {"models": {"chat": "profile-chat"}}})

    settings = load_settings(
        "work", root=root, env={"DESKAGENT_MODELS__CHAT": "env-chat"}, load_dotenv_file=False
    )

    assert settings.models.chat == "env-chat"


def test_cli_overrides_the_environment(config_root):
    root = config_root(BASE, {"work": {"models": {"chat": "profile-chat"}}})

    settings = load_settings(
        "work",
        cli_overrides={"models": {"chat": "cli-chat"}},
        root=root,
        env={"DESKAGENT_MODELS__CHAT": "env-chat"},
        load_dotenv_file=False,
    )

    assert settings.models.chat == "cli-chat"


def test_profile_can_be_selected_by_environment(config_root):
    root = config_root(BASE, {"work": {"models": {"chat": "profile-chat"}}})

    settings = load_settings(root=root, env={"DESKAGENT_PROFILE": "work"}, load_dotenv_file=False)

    assert settings.models.chat == "profile-chat"


def test_base_url_alias_is_honoured(config_root):
    root = config_root(BASE)

    settings = load_settings(
        root=root, env={"DESKAGENT_BASE_URL": "http://127.0.0.1:11434"}, load_dotenv_file=False
    )

    assert settings.provider.base_url == "http://127.0.0.1:11434"


def test_profile_values_may_reference_environment_variables(config_root):
    root = config_root(
        BASE, {"work": {"provider": {"base_url": "${MY_HOST:-https://fallback.dev}"}}}
    )

    settings = load_settings("work", root=root, env={}, load_dotenv_file=False)

    assert settings.provider.base_url == "https://fallback.dev"


def test_env_values_are_typed_not_left_as_strings():
    overrides = env_overrides(
        {
            "DESKAGENT_AGENT__MAX_CAPTURES_PER_TURN": "3",
            "DESKAGENT_WAKE__ENABLED": "false",
            "DESKAGENT_SPEECH__STT__LANGUAGE": "null",
            "DESKAGENT_WAKE__PHRASES": "[hey desk, oi desk]",
        }
    )

    assert overrides["agent"]["max_captures_per_turn"] == 3
    assert overrides["wake"]["enabled"] is False
    assert overrides["speech"]["stt"]["language"] is None
    assert overrides["wake"]["phrases"] == ["hey desk", "oi desk"]


def test_unrelated_environment_variables_are_ignored():
    assert env_overrides({"PATH": "/usr/bin", "DESKAGENT_NOT_A_SETTING": "x"}) == {}


# ---------------------------------------------------------------------------
# Validation
# ---------------------------------------------------------------------------
def test_a_typo_in_a_profile_is_reported_with_the_key_name(config_root):
    root = config_root(BASE, {"oops": {"models": {"vison": "gpt-4o"}}})

    with pytest.raises(ConfigError) as exc:
        load_settings("oops", root=root, env={}, load_dotenv_file=False)

    assert "vison" in str(exc.value)


def test_an_api_key_in_yaml_is_refused(config_root):
    """Keys belong in the environment; a profile naming one must fail loudly."""
    root = config_root(BASE, {"leaky": {"provider": {"api_key": "sk-not-here"}}})

    with pytest.raises(ConfigError) as exc:
        load_settings("leaky", root=root, env={}, load_dotenv_file=False)

    assert "api_key" in str(exc.value)


def test_a_missing_profile_lists_where_it_looked(config_root):
    root = config_root(BASE)

    with pytest.raises(ConfigError) as exc:
        load_settings("ghost", root=root, env={}, load_dotenv_file=False)

    assert "ghost" in str(exc.value)
    assert "profiles" in str(exc.value)


def test_missing_default_yaml_names_the_path(tmp_path, monkeypatch):
    monkeypatch.setenv("DESKAGENT_CONFIG_DIR", str(tmp_path / "nowhere"))

    with pytest.raises(ConfigError, match="default configuration not found"):
        load_settings(root=tmp_path, env={}, load_dotenv_file=False)


def test_invalid_yaml_is_reported_as_a_config_error(config_root):
    root = config_root(BASE)
    (root / "config" / "default.yaml").write_text("models: [unclosed\n", encoding="utf-8")

    with pytest.raises(ConfigError, match="not valid YAML"):
        load_settings(root=root, env={}, load_dotenv_file=False)


@pytest.mark.parametrize("url", ["api.openai.com", "ftp://host/v1", ""])
def test_base_url_must_carry_an_http_scheme(url):
    with pytest.raises(Exception, match="base_url"):
        Settings(provider={"base_url": url})


def test_base_url_trailing_slash_is_normalised():
    settings = Settings(provider={"base_url": "https://api.example.com/"})

    assert settings.provider.base_url == "https://api.example.com"


@pytest.mark.parametrize(
    "url,host",
    [
        ("http://127.0.0.1:11434", "127.0.0.1"),
        ("https://api.example.com", "api.example.com"),
        ("https://user:pw@api.example.com:8443/v1", "api.example.com"),
        ("http://[::1]:8080", "[::1]"),
    ],
)
def test_host_is_extracted_without_port_or_credentials(url, host):
    assert Settings(provider={"base_url": url}).provider.host == host


def test_control_confirmation_cannot_be_switched_off():
    with pytest.raises(Exception, match="require_confirmation cannot be disabled"):
        Settings(control={"enabled": True, "require_confirmation": False})


def test_control_is_off_by_default():
    assert Settings().control.enabled is False


def test_wake_phrases_are_lowercased_and_trimmed():
    settings = Settings(wake={"phrases": ["  Hey Deskagent  ", "Hai Deskagent"]})

    assert settings.wake.phrases == ["hey deskagent", "hai deskagent"]


def test_wake_phrases_cannot_be_empty():
    with pytest.raises(Exception, match="at least one non-empty phrase"):
        Settings(wake={"phrases": ["  "]})


def test_a_too_short_wake_phrase_is_refused():
    with pytest.raises(Exception, match="at least 4 characters"):
        Settings(wake={"phrases": ["hey", "yo"]})


def test_vad_window_must_be_a_real_range():
    with pytest.raises(Exception, match="min_utterance_ms"):
        Settings(speech={"vad": {"min_utterance_ms": 9000, "max_utterance_ms": 2000}})


def test_local_only_refuses_a_remote_endpoint():
    with pytest.raises(Exception, match="local_only"):
        Settings(
            privacy={"local_only": True},
            provider={"base_url": "https://api.example.com"},
            speech={"stt": {"backend": "local"}, "tts": {"backend": "os"}},
        )


def test_local_only_refuses_cloud_speech():
    with pytest.raises(Exception, match=r"speech\.stt\.backend"):
        Settings(
            privacy={"local_only": True},
            provider={"base_url": "http://127.0.0.1:11434"},
            speech={"stt": {"backend": "cloud"}, "tts": {"backend": "os"}},
        )


def test_a_fully_local_setup_validates():
    settings = Settings(
        privacy={"local_only": True},
        provider={"base_url": "http://localhost:11434"},
        speech={"stt": {"backend": "local"}, "tts": {"backend": "os"}},
    )

    assert settings.provider.is_local


def test_process_blocklist_is_normalised():
    settings = Settings(privacy={"process_blocklist": [" 1Password ", "KeePassXC", ""]})

    assert settings.privacy.process_blocklist == ["1password", "keepassxc"]


# ---------------------------------------------------------------------------
# API keys
# ---------------------------------------------------------------------------
def test_api_key_comes_from_the_named_environment_variable():
    settings = Settings(provider={"api_key_env": "MY_PROVIDER_KEY"})

    assert settings.provider.api_key({"MY_PROVIDER_KEY": "sk-abc123"}) == "sk-abc123"


def test_a_blank_api_key_reads_as_absent():
    settings = Settings(provider={"api_key_env": "MY_PROVIDER_KEY"})

    assert settings.provider.api_key({"MY_PROVIDER_KEY": "   "}) is None
    assert settings.provider.api_key({}) is None


def test_the_key_value_never_appears_in_a_config_dump():
    settings = Settings(provider={"api_key_env": "MY_PROVIDER_KEY"})

    dumped = settings.model_dump_json()

    assert "MY_PROVIDER_KEY" in dumped  # the *name* is configuration
    assert "sk-" not in dumped


# ---------------------------------------------------------------------------
# The shipped defaults must actually be loadable
# ---------------------------------------------------------------------------
def test_the_shipped_default_yaml_validates(repo_root):
    settings = load_settings(root=repo_root, env={}, load_dotenv_file=False)

    assert settings.profile == "example"
    assert settings.agent.max_captures_per_turn >= 1
    assert settings.control.enabled is False
    assert settings.privacy.process_blocklist


def test_the_shipped_example_profile_needs_no_secrets(repo_root):
    settings = load_settings("example", root=repo_root, env={}, load_dotenv_file=False)

    assert settings.provider.base_url == "https://api.openai.com"
    assert settings.provider.api_key() is None


def test_the_system_prompt_referenced_by_defaults_exists(repo_root):
    settings = load_settings(root=repo_root, env={}, load_dotenv_file=False)

    assert settings.resolve(settings.agent.system_prompt_path, root=repo_root).is_file()
