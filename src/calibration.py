"""
Módulo de calibração para conversão pixel → milímetros
"""

import cv2
import numpy as np
from typing import Optional, Dict, Tuple
import logging
from .utils import save_pickle, load_pickle


class CameraCalibrator:
    """
    Classe para calibração da câmera e conversão pixel → mm
    """

    def __init__(self, config: Dict, logger: Optional[logging.Logger] = None):
        """
        Inicializa calibrador

        Args:
            config: Configurações de calibração
            logger: Logger para mensagens
        """
        self.config = config
        self.logger = logger or logging.getLogger(__name__)
        self.calibration_params = None

        # Carregar parâmetros salvos se existirem
        self.load_calibration()

    def calibrate_with_aruco(
        self,
        image: np.ndarray,
        marker_id: int = 0,
        marker_size_mm: float = 50.0
    ) -> Optional[Dict]:
        """
        Calibra usando marcador ArUco

        Args:
            image: Imagem contendo o marcador
            marker_id: ID do marcador ArUco
            marker_size_mm: Tamanho real do marcador em mm

        Returns:
            Dicionário com parâmetros de calibração ou None
        """
        self.logger.info(f"Calibrando com ArUco marker ID {marker_id}")

        # Detectar marcadores ArUco
        aruco_dict = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
        aruco_params = cv2.aruco.DetectorParameters()
        detector = cv2.aruco.ArucoDetector(aruco_dict, aruco_params)

        corners, ids, _ = detector.detectMarkers(image)

        if ids is None or marker_id not in ids:
            self.logger.error(f"Marcador ArUco {marker_id} não encontrado na imagem")
            return None

        # Encontrar o marcador específico
        idx = np.where(ids == marker_id)[0][0]
        marker_corners = corners[idx][0]

        # Calcular tamanho do marcador em pixels (média dos 4 lados)
        side_lengths = []
        for i in range(4):
            p1 = marker_corners[i]
            p2 = marker_corners[(i + 1) % 4]
            length = np.linalg.norm(p2 - p1)
            side_lengths.append(length)

        avg_pixel_size = np.mean(side_lengths)

        # Calcular fator de conversão (pixels por mm)
        pixels_per_mm = avg_pixel_size / marker_size_mm

        self.calibration_params = {
            'method': 'aruco',
            'pixels_per_mm': pixels_per_mm,
            'marker_id': marker_id,
            'marker_size_mm': marker_size_mm,
            'image_shape': image.shape[:2]
        }

        self.logger.info(f"Calibração concluída: {pixels_per_mm:.2f} pixels/mm")

        # Salvar parâmetros
        self.save_calibration()

        return self.calibration_params

    def calibrate_with_chessboard(
        self,
        image: np.ndarray,
        pattern_size: Tuple[int, int] = (9, 6),
        square_size_mm: float = 25.0
    ) -> Optional[Dict]:
        """
        Calibra usando tabuleiro de xadrez

        Args:
            image: Imagem contendo o tabuleiro
            pattern_size: Número de cantos internos (largura, altura)
            square_size_mm: Tamanho do quadrado em mm

        Returns:
            Dicionário com parâmetros de calibração ou None
        """
        self.logger.info(f"Calibrando com tabuleiro de xadrez {pattern_size}")

        # Converter para escala de cinza
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

        # Encontrar cantos do tabuleiro
        ret, corners = cv2.findChessboardCorners(gray, pattern_size, None)

        if not ret:
            self.logger.error("Tabuleiro de xadrez não encontrado na imagem")
            return None

        # Refinar posição dos cantos
        criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.001)
        corners = cv2.cornerSubPix(gray, corners, (11, 11), (-1, -1), criteria)

        # Calcular distâncias entre cantos adjacentes
        distances = []
        for i in range(len(corners) - 1):
            # Verificar se é adjacente horizontalmente
            if (i + 1) % pattern_size[0] != 0:
                dist = np.linalg.norm(corners[i][0] - corners[i + 1][0])
                distances.append(dist)

        avg_pixel_distance = np.mean(distances)
        pixels_per_mm = avg_pixel_distance / square_size_mm

        self.calibration_params = {
            'method': 'chessboard',
            'pixels_per_mm': pixels_per_mm,
            'pattern_size': pattern_size,
            'square_size_mm': square_size_mm,
            'image_shape': image.shape[:2]
        }

        self.logger.info(f"Calibração concluída: {pixels_per_mm:.2f} pixels/mm")

        # Salvar parâmetros
        self.save_calibration()

        return self.calibration_params

    def calibrate_with_reference_object(
        self,
        image: np.ndarray,
        reference_width_pixels: float,
        reference_width_mm: float
    ) -> Dict:
        """
        Calibra usando objeto de referência com largura conhecida

        Args:
            image: Imagem contendo o objeto
            reference_width_pixels: Largura do objeto em pixels
            reference_width_mm: Largura real do objeto em mm

        Returns:
            Dicionário com parâmetros de calibração
        """
        self.logger.info("Calibrando com objeto de referência")

        pixels_per_mm = reference_width_pixels / reference_width_mm

        self.calibration_params = {
            'method': 'reference_object',
            'pixels_per_mm': pixels_per_mm,
            'reference_width_mm': reference_width_mm,
            'image_shape': image.shape[:2]
        }

        self.logger.info(f"Calibração concluída: {pixels_per_mm:.2f} pixels/mm")

        # Salvar parâmetros
        self.save_calibration()

        return self.calibration_params

    def pixels_to_mm(self, pixels: float) -> float:
        """
        Converte pixels para milímetros

        Args:
            pixels: Valor em pixels

        Returns:
            Valor em milímetros
        """
        if self.calibration_params is None:
            raise ValueError("Sistema não calibrado. Execute calibração primeiro.")

        return pixels / self.calibration_params['pixels_per_mm']

    def mm_to_pixels(self, mm: float) -> float:
        """
        Converte milímetros para pixels

        Args:
            mm: Valor em milímetros

        Returns:
            Valor em pixels
        """
        if self.calibration_params is None:
            raise ValueError("Sistema não calibrado. Execute calibração primeiro.")

        return mm * self.calibration_params['pixels_per_mm']

    def save_calibration(self) -> None:
        """Salva parâmetros de calibração em arquivo"""
        if self.calibration_params is not None:
            filepath = self.config.get('calibration_file', 'models/calibration_params.pkl')
            save_pickle(self.calibration_params, filepath)
            self.logger.info(f"Parâmetros de calibração salvos em {filepath}")

    def load_calibration(self) -> bool:
        """
        Carrega parâmetros de calibração salvos

        Returns:
            True se carregou com sucesso, False caso contrário
        """
        filepath = self.config.get('calibration_file', 'models/calibration_params.pkl')
        params = load_pickle(filepath)

        if params is not None:
            self.calibration_params = params
            self.logger.info(f"Parâmetros de calibração carregados de {filepath}")
            self.logger.info(f"Método: {params['method']}, Pixels/mm: {params['pixels_per_mm']:.2f}")
            return True

        return False

    def is_calibrated(self) -> bool:
        """
        Verifica se o sistema está calibrado

        Returns:
            True se calibrado, False caso contrário
        """
        return self.calibration_params is not None

    def get_calibration_info(self) -> Optional[Dict]:
        """
        Retorna informações de calibração

        Returns:
            Dicionário com parâmetros ou None
        """
        return self.calibration_params


def interactive_aruco_calibration(
    config: Dict,
    logger: Optional[logging.Logger] = None,
    camera_index: int = 0
) -> Optional[Dict]:
    """
    Calibração interativa usando webcam e ArUco

    Args:
        config: Configurações
        logger: Logger
        camera_index: Índice da câmera

    Returns:
        Parâmetros de calibração ou None
    """
    logger = logger or logging.getLogger(__name__)
    calibrator = CameraCalibrator(config, logger)

    marker_id = config.get('aruco_marker_id', 0)
    marker_size_mm = config.get('aruco_marker_size_mm', 50.0)

    logger.info("Abrindo câmera para calibração...")
    logger.info(f"Posicione o marcador ArUco ID {marker_id} na frente da câmera")
    logger.info("Pressione ESPAÇO para capturar, ESC para cancelar")

    cap = cv2.VideoCapture(camera_index)

    if not cap.isOpened():
        logger.error("Não foi possível abrir a câmera")
        return None

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        # Mostrar frame
        display_frame = frame.copy()
        cv2.putText(
            display_frame,
            "ESPACO: Capturar | ESC: Cancelar",
            (10, 30),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (0, 255, 0),
            2
        )

        cv2.imshow("Calibracao", display_frame)

        key = cv2.waitKey(1) & 0xFF

        if key == 27:  # ESC
            logger.info("Calibração cancelada")
            break
        elif key == 32:  # ESPAÇO
            result = calibrator.calibrate_with_aruco(frame, marker_id, marker_size_mm)
            if result:
                logger.info("Calibração bem-sucedida!")
                break
            else:
                logger.warning("Falha na calibração. Tente novamente.")

    cap.release()
    cv2.destroyAllWindows()

    return calibrator.calibration_params
