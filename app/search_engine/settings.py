"""The tag search's settings, read once from the environment (TS11).

Every setting has a default that works with the repository's own files, so the service starts
from `.env.example` and the README. A value that cannot be read stops the start with a message
that names the variable (`float(None)` on a missing SEARCH_CONFIDENCE was a bare TypeError).

    SEARCH_ENGINE_HOST       Elasticsearch URL (ELASTICSEARCH_URL is read when it is unset)
    MANUAL_MAPPING           the tag bundle index (or its alias)
    COLOR_MAPPING            the colour index (or its alias)
    SEARCH_CONFIDENCE        lowest score a hit needs to be returned
    SENT_TRANSFORMER         sentence transformer: a Hugging Face name or a local folder;
                             it must give 768 numbers per text (es_configs/.../mappings.json)
    SEARCH_ENGINE_USER       Elasticsearch user (default "elastic"), used with the password below
    SEARCH_ENGINE_PASSWORD   Elasticsearch password; unset = no sign-in (Elasticsearch with its security
                             off, local development only: INF8, a server runs it with security on)
    HEALTH_TIMEOUT_SECONDS   deadline of each /health check
    PORT                     the container's port (read by the Dockerfile's command)
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from typing import Mapping

DEFAULTS = {
    "SEARCH_ENGINE_HOST": "http://localhost:9200",
    "MANUAL_MAPPING": "manual_mapping_v5",
    "COLOR_MAPPING": "color_mappings",
    "SEARCH_CONFIDENCE": "0.5",
    "SENT_TRANSFORMER": "sentence-transformers/all-mpnet-base-v2",
    "HEALTH_TIMEOUT_SECONDS": "5",
    "PORT": "8080",
}

# Names that older docs used for the same setting, read when the setting itself is unset.
ALIASES = {"SEARCH_ENGINE_HOST": ("ELASTICSEARCH_URL",)}


class SettingsError(ValueError):
    """A setting that cannot be read; the message names the variable."""


@dataclass(frozen=True)
class Settings:
    search_engine_host: str
    manual_mapping: str
    color_mapping: str
    search_confidence: float
    sent_transformer: str
    health_timeout: float
    port: int
    search_engine_user: str = "elastic"
    search_engine_password: str = field(default="", repr=False)  # never in a log line or traceback

    @property
    def basic_auth(self):
        """The (user, password) pair for Elasticsearch, or None without a password."""
        return (self.search_engine_user, self.search_engine_password) if self.search_engine_password else None


def _text(env: Mapping[str, str], name: str) -> str:
    for candidate in (name, *ALIASES.get(name, ())):
        value = (env.get(candidate) or "").strip()
        if value:
            return value
    return DEFAULTS[name]


def _number(env: Mapping[str, str], name: str, kind=float, minimum=None):
    text = _text(env, name)
    try:
        value = kind(text)
    except ValueError:
        raise SettingsError(f"{name}={text!r} is not a {'whole ' if kind is int else ''}number") from None
    if minimum is not None and value < minimum:
        raise SettingsError(f"{name}={text!r} is below {minimum}")
    return value


def load_settings(env: Mapping[str, str] | None = None) -> Settings:
    """The settings from `env` (default: the process environment), defaults for what is unset."""
    env = os.environ if env is None else env
    return Settings(
        search_engine_host=_text(env, "SEARCH_ENGINE_HOST"),
        manual_mapping=_text(env, "MANUAL_MAPPING"),
        color_mapping=_text(env, "COLOR_MAPPING"),
        search_confidence=_number(env, "SEARCH_CONFIDENCE"),
        sent_transformer=_text(env, "SENT_TRANSFORMER"),
        health_timeout=_number(env, "HEALTH_TIMEOUT_SECONDS", minimum=0),
        port=_number(env, "PORT", kind=int, minimum=1),
        search_engine_user=(env.get("SEARCH_ENGINE_USER") or "elastic").strip(),
        search_engine_password=env.get("SEARCH_ENGINE_PASSWORD") or "",
    )
