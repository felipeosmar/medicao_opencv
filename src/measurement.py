"""
Módulo de medição de objetos detectados
"""

import cv2
import numpy as np
import csv
from typing import Dict, List, Optional, Tuple
import logging
from datetime import datetime
from .calibration import CameraCalibrator
from .utils import draw_text_with_background


class ObjectMeasurer:
    """
    Classe para medir objetos detectados
    """

    def __init__(
        self,
        calibrator: CameraCalibrator,
        config: Dict,
        logger: Optional[logging.Logger] = None
    ):
        """
        Inicializa medidor

        Args:
            calibrator: Calibrador de câmera
            config: Configurações de medição
            logger: Logger para mensagens
        """
        self.calibrator = calibrator
        self.config = config
        self.logger = logger or logging.getLogger(__name__)

        if not self.calibrator.is_calibrated():
            raise ValueError("Sistema não calibrado. Execute calibração primeiro.")

    def measure_detection(self, detection: Dict) -> Dict:
        """
        Mede dimensões de uma detecção

        Args:
            detection: Dicionário de detecção {bbox, object_name, ...}

        Returns:
            Dicionário com medições em mm
        """
        x, y, w, h = detection['bbox']

        # Converter para milímetros
        width_mm = self.calibrator.pixels_to_mm(w)
        height_mm = self.calibrator.pixels_to_mm(h)

        # Calcular área
        area_mm2 = width_mm * height_mm

        # Calcular diagonal
        diagonal_pixels = np.sqrt(w**2 + h**2)
        diagonal_mm = self.calibrator.pixels_to_mm(diagonal_pixels)

        # Calcular centro
        center_x = x + w // 2
        center_y = y + h // 2

        measurements = {
            'object_name': detection['object_name'],
            'bbox_pixels': detection['bbox'],
            'width_mm': round(width_mm, 2),
            'height_mm': round(height_mm, 2),
            'area_mm2': round(area_mm2, 2),
            'diagonal_mm': round(diagonal_mm, 2),
            'center_pixels': (center_x, center_y),
            'confidence': detection.get('confidence', 0.0)
        }

        return measurements

    def measure_all_detections(self, detections: List[Dict]) -> List[Dict]:
        """
        Mede todas as detecções

        Args:
            detections: Lista de detecções

        Returns:
            Lista de medições
        """
        measurements = []
        for det in detections:
            try:
                measurement = self.measure_detection(det)
                measurements.append(measurement)
            except Exception as e:
                self.logger.error(f"Erro ao medir detecção: {e}")

        return measurements

    def draw_measurements(
        self,
        frame: np.ndarray,
        measurements: List[Dict]
    ) -> np.ndarray:
        """
        Desenha medições no frame

        Args:
            frame: Frame de vídeo
            measurements: Lista de medições

        Returns:
            Frame anotado
        """
        annotated = frame.copy()

        show_bbox = self.config.get('show_bounding_box', True)
        show_dimensions = self.config.get('show_dimensions', True)
        show_area = self.config.get('show_area', True)
        line_thickness = self.config.get('line_thickness', 2)
        font_scale = self.config.get('font_scale', 0.6)
        color_box = tuple(self.config.get('color_box', [0, 255, 0]))
        color_text = tuple(self.config.get('color_text', [255, 255, 255]))

        for meas in measurements:
            x, y, w, h = meas['bbox_pixels']

            # Desenhar bounding box
            if show_bbox:
                cv2.rectangle(annotated, (x, y), (x + w, y + h), color_box, line_thickness)

            # Preparar texto
            texts = []
            texts.append(f"{meas['object_name']}")

            if show_dimensions:
                texts.append(f"L: {meas['width_mm']:.1f}mm")
                texts.append(f"A: {meas['height_mm']:.1f}mm")

            if show_area:
                texts.append(f"Area: {meas['area_mm2']:.1f}mm2")

            # Desenhar textos
            y_offset = y - 10
            for text in reversed(texts):
                draw_text_with_background(
                    annotated,
                    text,
                    (x, y_offset),
                    font_scale=font_scale,
                    thickness=line_thickness,
                    text_color=color_text,
                    bg_color=(0, 0, 0)
                )
                y_offset -= 25

            # Desenhar linhas de medição (opcional)
            if show_dimensions:
                # Linha horizontal (largura)
                cv2.line(
                    annotated,
                    (x, y + h + 5),
                    (x + w, y + h + 5),
                    (255, 0, 0),
                    1
                )
                # Setas
                cv2.arrowedLine(
                    annotated,
                    (x, y + h + 5),
                    (x + 10, y + h + 5),
                    (255, 0, 0),
                    1,
                    tipLength=0.3
                )
                cv2.arrowedLine(
                    annotated,
                    (x + w, y + h + 5),
                    (x + w - 10, y + h + 5),
                    (255, 0, 0),
                    1,
                    tipLength=0.3
                )

                # Linha vertical (altura)
                cv2.line(
                    annotated,
                    (x + w + 5, y),
                    (x + w + 5, y + h),
                    (255, 0, 0),
                    1
                )
                # Setas
                cv2.arrowedLine(
                    annotated,
                    (x + w + 5, y),
                    (x + w + 5, y + 10),
                    (255, 0, 0),
                    1,
                    tipLength=0.3
                )
                cv2.arrowedLine(
                    annotated,
                    (x + w + 5, y + h),
                    (x + w + 5, y + h - 10),
                    (255, 0, 0),
                    1,
                    tipLength=0.3
                )

        return annotated


class MeasurementLogger:
    """
    Classe para registrar medições em arquivo
    """

    def __init__(self, output_dir: str = "data/output"):
        """
        Inicializa logger de medições

        Args:
            output_dir: Diretório de saída
        """
        self.output_dir = output_dir
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        self.csv_path = f"{output_dir}/measurements_{timestamp}.csv"

        # Criar arquivo CSV com cabeçalho
        with open(self.csv_path, 'w', newline='') as f:
            writer = csv.writer(f)
            writer.writerow([
                'frame',
                'timestamp',
                'object_name',
                'width_mm',
                'height_mm',
                'area_mm2',
                'diagonal_mm',
                'center_x',
                'center_y',
                'confidence'
            ])

    def log_frame_measurements(
        self,
        frame_number: int,
        measurements: List[Dict],
        timestamp: Optional[float] = None
    ) -> None:
        """
        Registra medições de um frame

        Args:
            frame_number: Número do frame
            measurements: Lista de medições
            timestamp: Timestamp do frame (opcional)
        """
        if timestamp is None:
            timestamp = datetime.now().timestamp()

        with open(self.csv_path, 'a', newline='') as f:
            writer = csv.writer(f)

            for meas in measurements:
                center_x, center_y = meas['center_pixels']
                writer.writerow([
                    frame_number,
                    timestamp,
                    meas['object_name'],
                    meas['width_mm'],
                    meas['height_mm'],
                    meas['area_mm2'],
                    meas['diagonal_mm'],
                    center_x,
                    center_y,
                    meas['confidence']
                ])

    def get_csv_path(self) -> str:
        """
        Retorna caminho do arquivo CSV

        Returns:
            Caminho do arquivo
        """
        return self.csv_path


class VideoMeasurementProcessor:
    """
    Processador completo: detecção + medição em vídeo
    """

    def __init__(
        self,
        detector,
        measurer: ObjectMeasurer,
        config: Dict,
        logger: Optional[logging.Logger] = None
    ):
        """
        Inicializa processador

        Args:
            detector: Detector de objetos
            measurer: Medidor de objetos
            config: Configurações
            logger: Logger
        """
        self.detector = detector
        self.measurer = measurer
        self.config = config
        self.logger = logger or logging.getLogger(__name__)

    def process_video(
        self,
        video_path: str,
        output_video_path: Optional[str] = None,
        output_csv_path: Optional[str] = None,
        display: bool = True
    ) -> Tuple[List[List[Dict]], str]:
        """
        Processa vídeo com detecção e medição

        Args:
            video_path: Caminho do vídeo de entrada
            output_video_path: Caminho do vídeo de saída (opcional)
            output_csv_path: Caminho do CSV de medições (opcional)
            display: Mostrar vídeo durante processamento

        Returns:
            (Lista de medições por frame, caminho do CSV)
        """
        cap = cv2.VideoCapture(video_path)

        if not cap.isOpened():
            self.logger.error(f"Não foi possível abrir vídeo: {video_path}")
            return [], ""

        # Obter propriedades do vídeo
        fps = int(cap.get(cv2.CAP_PROP_FPS))
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

        self.logger.info(f"Processando vídeo: {width}x{height} @ {fps}fps, {total_frames} frames")

        # Criar video writer se necessário
        writer = None
        if output_video_path:
            fourcc = cv2.VideoWriter_fourcc(*'mp4v')
            writer = cv2.VideoWriter(output_video_path, fourcc, fps, (width, height))

        # Criar logger de medições
        measurement_logger = None
        if output_csv_path or self.config.get('save_detections_csv', True):
            import os
            output_dir = os.path.dirname(output_csv_path) if output_csv_path else self.config.get('output_dir', 'data/output')
            os.makedirs(output_dir, exist_ok=True)
            measurement_logger = MeasurementLogger(output_dir)

        all_measurements = []
        frame_count = 0

        while True:
            ret, frame = cap.read()
            if not ret:
                break

            frame_count += 1

            # Detectar objetos
            detections = self.detector.detect_objects(frame)

            # Medir objetos
            measurements = self.measurer.measure_all_detections(detections)
            all_measurements.append(measurements)

            # Log de medições
            if measurement_logger:
                measurement_logger.log_frame_measurements(frame_count, measurements)

            # Desenhar medições no frame
            annotated_frame = self.measurer.draw_measurements(frame.copy(), measurements)

            # Adicionar informações do frame
            info_text = f"Frame: {frame_count}/{total_frames} | Objetos: {len(measurements)}"
            cv2.putText(
                annotated_frame,
                info_text,
                (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (0, 255, 0),
                2
            )

            # Salvar frame
            if writer:
                writer.write(annotated_frame)

            # Mostrar frame
            if display:
                cv2.imshow("Medicao de Objetos", annotated_frame)
                if cv2.waitKey(1) & 0xFF == ord('q'):
                    break

            # Log de progresso
            if frame_count % 30 == 0:
                progress = (frame_count / total_frames) * 100
                self.logger.info(f"Progresso: {progress:.1f}%")

        cap.release()
        if writer:
            writer.release()
        cv2.destroyAllWindows()

        self.logger.info(f"Processamento concluído. {frame_count} frames processados")

        csv_path = measurement_logger.get_csv_path() if measurement_logger else ""
        if csv_path:
            self.logger.info(f"Medições salvas em: {csv_path}")

        return all_measurements, csv_path
