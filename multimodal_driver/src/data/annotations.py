"""
Leitura das anotações de atividades mid-level do Drive&Act.

Formato dos CSVs originais:
    participant_id, file_id, annotation_id, frame_start, frame_end, activity, chunk_id

    - file_id para RGB:  vp1/run1b_2018-05-29-14-02-47.kinect_color
    - file_id para NIR:  vp1/run1b_2018-05-29-14-02-47.ids_2
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd


def load_split_csv(
    annotations_dir: str | Path,
    camera: str,
    split: str,
    split_index: int = 0,
    annotation_level: str = "midlevel",
) -> pd.DataFrame:
    """
    Carrega um CSV de anotações para uma câmera e uma divisão.

    Args:
        annotations_dir: Pasta raiz das anotações (activities_3s/).
        camera:          Nome da câmera ('kinect_color', 'a_column_co_driver').
        split:           Divisão ('train', 'val', 'test').
        split_index:     Índice do split oficial (0, 1 ou 2).
        annotation_level: Nível de anotação ('midlevel', 'tasklevel', 'objectlevel').

    Returns:
        DataFrame com colunas originais mais 'split'.
    """
    filename = f"{annotation_level}.chunks_90.split_{split_index}.{split}.csv"
    path = Path(annotations_dir) / camera / filename

    if not path.exists():
        raise FileNotFoundError(f"Anotação não encontrada: {path}")

    df = pd.read_csv(path)
    df["split"] = split
    df["camera"] = camera
    return df


def load_all_splits(
    annotations_dir: str | Path,
    camera: str,
    split_index: int = 0,
    annotation_level: str = "midlevel",
) -> pd.DataFrame:
    """Carrega train, val e test e concatena."""
    frames = [
        load_split_csv(annotations_dir, camera, s, split_index, annotation_level)
        for s in ("train", "val", "test")
    ]
    return pd.concat(frames, ignore_index=True)


def extract_run_base(file_id: str, camera_suffix: str) -> str:
    """
    Extrai o nome base do run removendo o sufixo da câmera.

    Exemplo:
        file_id = 'vp1/run1b_2018-05-29-14-02-47.kinect_color'
        camera_suffix = '.kinect_color'
        → 'vp1/run1b_2018-05-29-14-02-47'
    """
    return file_id.replace(camera_suffix, "")


def make_sample_id(file_id_base: str, annotation_id: int, chunk_id: int) -> str:
    """
    Cria um identificador único para cada amostra.

    O Drive&Act divide atividades longas em janelas de 90 frames (chunks).
    A combinação (run_base, annotation_id, chunk_id) é única no dataset.

    Exemplo:
        file_id_base = 'vp1/run1b_2018-05-29-14-02-47'
        annotation_id = 5, chunk_id = 1
        → 'vp01_run1b_20180529140247_ann00005_ch01'
    """
    parts = file_id_base.split("/", 1)
    vp = parts[0]  # 'vp1'
    run = parts[1] if len(parts) > 1 else ""

    vp_num = "".join(filter(str.isdigit, vp))
    vp_clean = f"vp{int(vp_num):02d}"

    run_clean = run.replace("-", "")  # remove hífens da data/hora

    return f"{vp_clean}_{run_clean}_ann{annotation_id:05d}_ch{chunk_id:02d}"
