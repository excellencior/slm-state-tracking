"""Server config registry."""

from .base import BaseServerConfig
from .qwen35_4b import Qwen35_4BServer
from .qwen35_2b import Qwen35_2BServer
from .qwen35_08b import Qwen35_08BServer
from .qwen3_17b import Qwen3_17BServer
from .gemma4_e4b import Gemma4E4BServer

SERVERS = {
    "qwen35_4b": Qwen35_4BServer,
    "qwen35_2b": Qwen35_2BServer,
    "qwen35_08b": Qwen35_08BServer,
    "qwen3_17b": Qwen3_17BServer,
    "gemma4_e4b": Gemma4E4BServer,
}


def get_server_config(name: str) -> BaseServerConfig:
    """Look up and instantiate a server config by model short name."""
    if name not in SERVERS:
        available = ", ".join(SERVERS.keys())
        raise ValueError(f"Unknown server config {name!r}. Available: {available}")
    return SERVERS[name]()


__all__ = ["BaseServerConfig", "Qwen35_4BServer", "Qwen35_2BServer", "Qwen35_08BServer", "Qwen3_17BServer", "Gemma4E4BServer", "SERVERS", "get_server_config"]
