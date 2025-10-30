"""
Funções utilitárias para o sistema de detecção e medição
"""

import os
import yaml
import pickle
import logging
from pathlib import Path
from typing import Dict, Any, Optional
import cv2
import numpy as np


def load_config(config_path: str = "config/settings.yaml") -> Dict[str, Any]:
    """
    Carrega arquivo de configuração YAML

    Args:
        config_path: Caminho para o arquivo de configuração

    Returns:
        Dicionário com configurações
    """
    with open(config_path, 'r', encoding='utf-8') as f:
        config = yaml.safe_load(f)
    return config


def setup_logging(config: Dict[str, Any]) -> logging.Logger:
    """
    Configura sistema de logging

    Args:
        config: Dicionário de configurações

    Returns:
        Logger configurado
    """
    log_config = config.get('logging', {})
    level = getattr(logging, log_config.get('level', 'INFO'))

    # Configurar formato
    formatter = logging.Formatter(
        '%(asctime)s - %(name)s - %(levelname)s - %(message)s'
    )

    # Criar logger
    logger = logging.getLogger('DetectionSystem')
    logger.setLevel(level)

    # Console handler
    console_handler = logging.StreamHandler()
    console_handler.setFormatter(formatter)
    logger.addHandler(console_handler)

    # File handler (se configurado)
    if log_config.get('save_logs', False):
        log_file = log_config.get('log_file', 'logs/detection.log')
        os.makedirs(os.path.dirname(log_file), exist_ok=True)
        file_handler = logging.FileHandler(log_file)
        file_handler.setFormatter(formatter)
        logger.addHandler(file_handler)

    return logger


def save_pickle(data: Any, filepath: str) -> None:
    """
    Salva dados em formato pickle

    Args:
        data: Dados a serem salvos
        filepath: Caminho do arquivo
    """
    os.makedirs(os.path.dirname(filepath), exist_ok=True)
    with open(filepath, 'wb') as f:
        pickle.dump(data, f)


def load_pickle(filepath: str) -> Optional[Any]:
    """
    Carrega dados de arquivo pickle

    Args:
        filepath: Caminho do arquivo

    Returns:
        Dados carregados ou None se não existir
    """
    if not os.path.exists(filepath):
        return None
    with open(filepath, 'rb') as f:
        return pickle.load(f)


def resize_image(image: np.ndarray, max_width: int = 1920, max_height: int = 1080) -> np.ndarray:
    """
    Redimensiona imagem mantendo aspect ratio

    Args:
        image: Imagem original
        max_width: Largura máxima
        max_height: Altura máxima

    Returns:
        Imagem redimensionada
    """
    h, w = image.shape[:2]

    # Calcular escala
    scale = min(max_width / w, max_height / h, 1.0)

    if scale < 1.0:
        new_w = int(w * scale)
        new_h = int(h * scale)
        return cv2.resize(image, (new_w, new_h), interpolation=cv2.INTER_AREA)

    return image


def draw_text_with_background(
    image: np.ndarray,
    text: str,
    position: tuple,
    font_scale: float = 0.6,
    thickness: int = 2,
    text_color: tuple = (255, 255, 255),
    bg_color: tuple = (0, 0, 0)
) -> np.ndarray:
    """
    Desenha texto com fundo para melhor legibilidade

    Args:
        image: Imagem onde desenhar
        text: Texto a desenhar
        position: Posição (x, y)
        font_scale: Escala da fonte
        thickness: Espessura do texto
        text_color: Cor do texto (BGR)
        bg_color: Cor do fundo (BGR)

    Returns:
        Imagem com texto desenhado
    """
    font = cv2.FONT_HERSHEY_SIMPLEX

    # Obter tamanho do texto
    (text_w, text_h), baseline = cv2.getTextSize(text, font, font_scale, thickness)

    # Desenhar retângulo de fundo
    x, y = position
    cv2.rectangle(
        image,
        (x, y - text_h - baseline),
        (x + text_w, y + baseline),
        bg_color,
        -1
    )

    # Desenhar texto
    cv2.putText(
        image,
        text,
        position,
        font,
        font_scale,
        text_color,
        thickness,
        cv2.LINE_AA
    )

    return image


def get_image_files(directory: str, extensions: tuple = ('.jpg', '.jpeg', '.png', '.bmp')) -> list:
    """
    Obtém lista de arquivos de imagem em um diretório

    Args:
        directory: Diretório para buscar
        extensions: Extensões de imagem aceitas

    Returns:
        Lista de caminhos de arquivos
    """
    image_files = []
    for ext in extensions:
        image_files.extend(Path(directory).glob(f'*{ext}'))
        image_files.extend(Path(directory).glob(f'*{ext.upper()}'))

    return sorted([str(f) for f in image_files])


def create_output_directory(base_dir: str = "data/output") -> str:
    """
    Cria diretório de saída com timestamp

    Args:
        base_dir: Diretório base

    Returns:
        Caminho do diretório criado
    """
    from datetime import datetime
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_dir = os.path.join(base_dir, timestamp)
    os.makedirs(output_dir, exist_ok=True)
    return output_dir


def calculate_iou(box1: tuple, box2: tuple) -> float:
    """
    Calcula Intersection over Union entre duas boxes

    Args:
        box1: (x, y, w, h)
        box2: (x, y, w, h)

    Returns:
        IoU value (0-1)
    """
    x1, y1, w1, h1 = box1
    x2, y2, w2, h2 = box2

    # Calcular coordenadas de interseção
    xi1 = max(x1, x2)
    yi1 = max(y1, y2)
    xi2 = min(x1 + w1, x2 + w2)
    yi2 = min(y1 + h1, y2 + h2)

    # Área de interseção
    inter_area = max(0, xi2 - xi1) * max(0, yi2 - yi1)

    # Áreas das boxes
    box1_area = w1 * h1
    box2_area = w2 * h2

    # União
    union_area = box1_area + box2_area - inter_area

    if union_area == 0:
        return 0.0

    return inter_area / union_area


def non_max_suppression(boxes: list, scores: list, threshold: float = 0.3) -> list:
    """
    Aplica Non-Maximum Suppression para eliminar boxes sobrepostas

    Args:
        boxes: Lista de boxes [(x, y, w, h), ...]
        scores: Lista de scores correspondentes
        threshold: Threshold de IoU

    Returns:
        Índices das boxes selecionadas
    """
    if len(boxes) == 0:
        return []

    # Converter para numpy arrays
    boxes = np.array(boxes)
    scores = np.array(scores)

    # Ordenar por score
    indices = np.argsort(scores)[::-1]

    selected = []
    while len(indices) > 0:
        # Selecionar box com maior score
        current = indices[0]
        selected.append(current)

        if len(indices) == 1:
            break

        # Calcular IoU com as demais
        current_box = boxes[current]
        remaining_boxes = boxes[indices[1:]]

        ious = np.array([calculate_iou(current_box, box) for box in remaining_boxes])

        # Manter apenas boxes com IoU menor que threshold
        indices = indices[1:][ious < threshold]

    return selected
