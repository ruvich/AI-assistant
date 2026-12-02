"""Настройки приложения: config.yaml + переменные окружения (.env).

Структура повторяет раздел 4.4 PRD. Секреты (ключи, токены) в Settings не хранятся:
их читает Settings.secret("NAME") из окружения процесса или из .env.
"""

from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path
from typing import Literal

from dotenv import dotenv_values
from pydantic import BaseModel, Field
from pydantic_settings import (
    BaseSettings,
    PydanticBaseSettingsSource,
    SettingsConfigDict,
    YamlConfigSettingsSource,
)

DEFAULT_CONFIG_PATH = "./config.yaml"
ENV_FILE = ".env"


def config_path() -> Path:
    """Путь к config.yaml: переменная ASSISTANT_CONFIG или ./config.yaml."""
    return Path(os.environ.get("ASSISTANT_CONFIG") or DEFAULT_CONFIG_PATH)


class AppCfg(BaseModel):
    name: str = "Ассистент"


class OwnerCfg(BaseModel):
    user_id: str = "owner"
    timezone: str = "Europe/Amsterdam"


class LlmCfg(BaseModel):
    base_url: str = "http://127.0.0.1:4000/v1"
    main_model: str = "main"
    cheap_model: str = "cheap"
    embed_model: str = "embed"
    embed_dim: int = 1536
    context_window: int = 128000
    compaction_threshold: float = 0.75
    request_timeout_s: float = 120


class AgentCfg(BaseModel):
    max_steps: int = 30
    tool_output_limit: int = 20000
    keep_last_messages: int = 8
    memory_recall_k: int = 5
    approval_timeout_s: int = 300


class SandboxCfg(BaseModel):
    mode: Literal["docker", "local"] = "docker"
    image: str = "assistant-sandbox:latest"
    memory: str = "1g"
    cpus: str = "1.0"
    pids_limit: int = 256
    default_timeout_s: int = 60
    max_timeout_s: int = 600
    local_shell: Literal["pwsh", "zsh"] = "pwsh"


class McpServerCfg(BaseModel):
    name: str
    transport: Literal["stdio", "http"]
    command: list[str] | None = None
    url: str | None = None
    env: dict[str, str] = Field(default_factory=dict)


class ExternalCalendarCfg(BaseModel):
    name: str
    url_env: str


class IntegrationsCfg(BaseModel):
    github_default_repo: str = ""
    caldav_calendar: str = "Ассистент"
    external_calendars: list[ExternalCalendarCfg] = Field(default_factory=list)


class ObservabilityCfg(BaseModel):
    otlp_endpoint: str = "http://127.0.0.1:6006/v1/traces"
    log_file: Path = Path("./data/logs/assistant.jsonl")
    service_name: str = "assistant"


class ServerCfg(BaseModel):
    host: str = "127.0.0.1"
    port: int = 8787


class Settings(BaseSettings):
    """Порядок источников (сильнее → слабее): аргументы конструктора,
    переменные окружения ASSISTANT__<БЛОК>__<ПОЛЕ>, .env, config.yaml, значения по умолчанию."""

    model_config = SettingsConfigDict(
        env_prefix="ASSISTANT__",
        env_nested_delimiter="__",
        env_file=ENV_FILE,
        env_file_encoding="utf-8",
        extra="ignore",
    )

    app: AppCfg = Field(default_factory=AppCfg)
    owner: OwnerCfg = Field(default_factory=OwnerCfg)
    llm: LlmCfg = Field(default_factory=LlmCfg)
    agent: AgentCfg = Field(default_factory=AgentCfg)
    workspace_root: Path = Path("./data/workspaces")
    skills_dirs: list[Path] = Field(default_factory=lambda: [Path("./skills")])
    sandbox: SandboxCfg = Field(default_factory=SandboxCfg)
    mcp_servers: list[McpServerCfg] = Field(default_factory=list)
    integrations: IntegrationsCfg = Field(default_factory=IntegrationsCfg)
    observability: ObservabilityCfg = Field(default_factory=ObservabilityCfg)
    server: ServerCfg = Field(default_factory=ServerCfg)

    @classmethod
    def settings_customise_sources(
        cls,
        settings_cls: type[BaseSettings],
        init_settings: PydanticBaseSettingsSource,
        env_settings: PydanticBaseSettingsSource,
        dotenv_settings: PydanticBaseSettingsSource,
        file_secret_settings: PydanticBaseSettingsSource,
    ) -> tuple[PydanticBaseSettingsSource, ...]:
        # Путь читается при каждом создании Settings, а не при импорте модуля.
        yaml_settings = YamlConfigSettingsSource(
            settings_cls, yaml_file=config_path(), yaml_file_encoding="utf-8"
        )
        return init_settings, env_settings, dotenv_settings, yaml_settings

    def secret(self, name: str) -> str:
        """Секрет из окружения процесса или из .env; пустое значение считается незаданным."""
        value = os.environ.get(name)
        if not value:
            env_file = Path(ENV_FILE)
            if env_file.is_file():
                value = dotenv_values(env_file, encoding="utf-8").get(name)
        if not value:
            raise RuntimeError(f"Не задана переменная {name}")
        return value


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    return Settings()
