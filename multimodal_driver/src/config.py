"""
Carregador de configuração YAML com suporte a sobreposição por ambiente.

Ordem de carregamento:
  1. configs/base.yaml      (sempre carregado)
  2. configs/{env}.yaml     (colab, local, etc.) — sobreposição opcional
  3. configs/{mode}.yaml    (rgb, ir, fusion)    — sobreposição opcional

Uso:
    cfg = load_config(env="colab", mode="rgb")
    print(cfg.num_classes)
    print(cfg.data_root)
"""
from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import yaml


class Config:
    """Wrapper simples que expõe as chaves do YAML como atributos."""

    def __init__(self, data: dict[str, Any]) -> None:
        for key, value in data.items():
            if isinstance(value, dict):
                setattr(self, key, Config(value))
            else:
                setattr(self, key, value)
        self._data = data

    def get(self, key: str, default: Any = None) -> Any:
        return self._data.get(key, default)

    def to_dict(self) -> dict[str, Any]:
        return self._data

    def __repr__(self) -> str:
        return f"Config({list(self._data.keys())})"


def _load_yaml(path: Path) -> dict[str, Any]:
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


def _deep_merge(base: dict, override: dict) -> dict:
    """Mescla override em base, recursivamente para dicionários aninhados."""
    result = base.copy()
    for key, value in override.items():
        if key in result and isinstance(result[key], dict) and isinstance(value, dict):
            result[key] = _deep_merge(result[key], value)
        else:
            result[key] = value
    return result


def load_config(
    env: str | None = None,
    mode: str | None = None,
    config_dir: str | Path | None = None,
) -> Config:
    """
    Carrega e mescla as configurações YAML.

    Args:
        env:        Nome do ambiente ('colab', 'local'). Se None, tenta
                    detectar automaticamente pela variável MULTIMODAL_ENV
                    ou pela presença de /content (Colab).
        mode:       Modo do experimento ('rgb', 'ir', 'fusion'). Opcional.
        config_dir: Caminho para a pasta configs/. Se None, busca
                    automaticamente a partir do arquivo atual.

    Returns:
        Config: objeto com todos os parâmetros mesclados.
    """
    if config_dir is None:
        config_dir = Path(__file__).parent.parent / "configs"
    config_dir = Path(config_dir)

    # Detecta ambiente automaticamente se não informado
    if env is None:
        env = os.environ.get("MULTIMODAL_ENV")
        if env is None:
            env = "colab" if Path("/content").exists() else "local"

    # Carrega base obrigatório
    base_path = config_dir / "base.yaml"
    if not base_path.exists():
        raise FileNotFoundError(f"Configuração base não encontrada: {base_path}")
    merged = _load_yaml(base_path)

    # Sobreposição por ambiente
    env_path = config_dir / f"{env}.yaml"
    if env_path.exists():
        merged = _deep_merge(merged, _load_yaml(env_path))

    # Sobreposição por modo
    if mode is not None:
        mode_path = config_dir / f"{mode}.yaml"
        if mode_path.exists():
            merged = _deep_merge(merged, _load_yaml(mode_path))

    merged["_env"] = env
    merged["_mode"] = mode

    return Config(merged)


def detect_device(cfg: Config) -> str:
    """Detecta o melhor dispositivo disponível."""
    import torch

    requested = getattr(cfg, "device", "auto")
    if requested != "auto":
        return requested

    if torch.cuda.is_available():
        return "cuda"
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return "mps"
    return "cpu"
