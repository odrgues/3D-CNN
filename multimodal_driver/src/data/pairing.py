"""
Pareamento entre anotações RGB e NIR do Drive&Act.

Estratégia de pareamento:
  - Chave única: participant_id + run_base + annotation_id
  - run_base é o nome do vídeo sem o sufixo da câmera
  - O activity deve coincidir (verificação de sanidade)

Campos do sample_id garantem que cada amostra seja identificável de forma
única e independente de caminhos absolutos.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd

from src.data.annotations import extract_run_base, make_sample_id

# Sufixos dos file_id por câmera
RGB_SUFFIX = ".kinect_color"
NIR_SUFFIX = ".ids_2"

# Colunas obrigatórias no DataFrame de saída
REQUIRED_COLUMNS = [
    "sample_id",
    "rgb_path",
    "ir_path",
    "rgb_frame_start",
    "rgb_frame_end",
    "ir_frame_start",
    "ir_frame_end",
    "label",
    "class_name",
    "original_label",
    "subject_id",
    "split",
    "pair_status",
    "rgb_file_id",
    "ir_file_id",
    "annotation_id",
    "chunk_id",
]


def _build_video_path(data_root: Path, camera_dir: str, file_id: str) -> Path:
    """Constrói o caminho completo para um arquivo de vídeo."""
    return data_root / camera_dir / (file_id + ".mp4")


def pair_modalities(
    rgb_df: pd.DataFrame,
    nir_df: pd.DataFrame,
    original_to_final: dict[str, str],
    class_map: dict[str, int],
    data_root: str | Path,
    camera_rgb: str = "kinect_color",
    camera_ir: str = "a_column_co_driver",
) -> pd.DataFrame:
    """
    Cria um DataFrame com todas as amostras pareadas e não-pareadas.

    Args:
        rgb_df:             Anotações RGB (saída de load_all_splits).
        nir_df:             Anotações NIR (saída de load_all_splits).
        original_to_final:  Mapeamento rótulo original → classe final.
        class_map:          Mapeamento classe final → ID numérico.
        data_root:          Raiz onde estão kinect_color/ e a_column_co_driver/.
        camera_rgb:         Nome da pasta de vídeos RGB.
        camera_ir:          Nome da pasta de vídeos NIR.

    Returns:
        DataFrame com todas as amostras e campo pair_status.
    """
    data_root = Path(data_root)

    # Adiciona run_base e filtra apenas classes selecionadas
    rgb_df = rgb_df.copy()
    nir_df = nir_df.copy()

    rgb_df["run_base"] = rgb_df["file_id"].apply(
        lambda x: extract_run_base(x, RGB_SUFFIX)
    )
    nir_df["run_base"] = nir_df["file_id"].apply(
        lambda x: extract_run_base(x, NIR_SUFFIX)
    )

    # Chave de pareamento: run_base + annotation_id
    # Chave inclui chunk_id: uma atividade longa pode ter múltiplos chunks de 90 frames
    rgb_df["pair_key"] = (
        rgb_df["run_base"] + "__"
        + rgb_df["annotation_id"].astype(str) + "__"
        + rgb_df["chunk_id"].astype(str)
    )
    nir_df["pair_key"] = (
        nir_df["run_base"] + "__"
        + nir_df["annotation_id"].astype(str) + "__"
        + nir_df["chunk_id"].astype(str)
    )

    nir_index = nir_df.set_index("pair_key")

    records: list[dict[str, Any]] = []

    for _, rgb_row in rgb_df.iterrows():
        original_label = rgb_row["activity"]

        # Ignora rótulos que não foram selecionados
        if original_label not in original_to_final:
            continue

        class_name = original_to_final[original_label]
        label = class_map[class_name]
        key = rgb_row["pair_key"]

        # Constrói caminho do vídeo RGB
        rgb_video = _build_video_path(data_root, camera_rgb, rgb_row["file_id"])

        # Verifica se existe par NIR
        if key not in nir_index.index:
            record = _make_record(
                rgb_row=rgb_row,
                nir_row=None,
                class_name=class_name,
                label=label,
                rgb_video=rgb_video,
                nir_video=None,
                pair_status="missing_ir",
            )
            records.append(record)
            continue

        nir_row = nir_index.loc[key]

        # Quando há múltiplas linhas com a mesma chave, pega a primeira
        if isinstance(nir_row, pd.DataFrame):
            nir_row = nir_row.iloc[0]

        # Verificação de sanidade: atividade deve coincidir
        if nir_row["activity"] != original_label:
            record = _make_record(
                rgb_row=rgb_row,
                nir_row=nir_row,
                class_name=class_name,
                label=label,
                rgb_video=rgb_video,
                nir_video=_build_video_path(data_root, camera_ir, nir_row["file_id"]),
                pair_status="ambiguous_pair",
            )
            records.append(record)
            continue

        nir_video = _build_video_path(data_root, camera_ir, nir_row["file_id"])

        if not rgb_video.exists():
            status = "missing_rgb"
        elif not nir_video.exists():
            status = "missing_ir"
        else:
            status = "paired"

        record = _make_record(
            rgb_row=rgb_row,
            nir_row=nir_row,
            class_name=class_name,
            label=label,
            rgb_video=rgb_video,
            nir_video=nir_video,
            pair_status=status,
        )
        records.append(record)

    df = pd.DataFrame(records, columns=REQUIRED_COLUMNS)
    return df


def _make_record(
    rgb_row: pd.Series,
    nir_row: pd.Series | None,
    class_name: str,
    label: int,
    rgb_video: Path,
    nir_video: Path | None,
    pair_status: str,
) -> dict[str, Any]:
    sample_id = make_sample_id(
        rgb_row["run_base"],
        int(rgb_row["annotation_id"]),
        int(rgb_row["chunk_id"]),
    )
    return {
        "sample_id": sample_id,
        "rgb_path": str(rgb_video),
        "ir_path": str(nir_video) if nir_video else "",
        "rgb_frame_start": int(rgb_row["frame_start"]),
        "rgb_frame_end": int(rgb_row["frame_end"]),
        "ir_frame_start": int(nir_row["frame_start"]) if nir_row is not None else -1,
        "ir_frame_end": int(nir_row["frame_end"]) if nir_row is not None else -1,
        "label": label,
        "class_name": class_name,
        "original_label": rgb_row["activity"],
        "subject_id": int(rgb_row["participant_id"]),
        "split": rgb_row["split"],
        "pair_status": pair_status,
        "rgb_file_id": rgb_row["file_id"],
        "ir_file_id": nir_row["file_id"] if nir_row is not None else "",
        "annotation_id": int(rgb_row["annotation_id"]),
        "chunk_id": int(rgb_row["chunk_id"]),
    }
