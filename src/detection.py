"""
Módulo de detecção de objetos em vídeo
"""

import cv2
import numpy as np
from typing import Dict, List, Optional, Tuple
import logging
from .utils import non_max_suppression


class ObjectDetector:
    """
    Classe para detectar objetos treinados em frames de vídeo
    """

    def __init__(
        self,
        trained_objects: Dict,
        config: Dict,
        logger: Optional[logging.Logger] = None
    ):
        """
        Inicializa detector

        Args:
            trained_objects: Dicionário com objetos treinados
            config: Configurações de detecção
            logger: Logger para mensagens
        """
        self.trained_objects = trained_objects
        self.config = config
        self.logger = logger or logging.getLogger(__name__)

        self.confidence_threshold = config.get('confidence_threshold', 0.7)
        self.match_threshold = config.get('match_threshold', 50)
        self.nms_threshold = config.get('nms_threshold', 0.3)

        # Inicializar detectores de features
        self.orb = cv2.ORB_create(nfeatures=2000)
        self.sift = cv2.SIFT_create(nfeatures=1000)

        # Matcher para ORB (Hamming distance)
        self.bf_orb = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=False)

        # Matcher para SIFT (L2 distance)
        self.bf_sift = cv2.BFMatcher(cv2.NORM_L2, crossCheck=False)

    def detect_objects(self, frame: np.ndarray) -> List[Dict]:
        """
        Detecta objetos treinados no frame

        Args:
            frame: Frame de vídeo

        Returns:
            Lista de detecções [{object_name, bbox, confidence, keypoints}, ...]
        """
        detections = []

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

        for object_name, model in self.trained_objects.items():
            method = model.get('method')

            if method == 'orb':
                object_detections = self._detect_with_orb(gray, object_name, model)
            elif method == 'sift':
                object_detections = self._detect_with_sift(gray, object_name, model)
            elif method == 'template':
                object_detections = self._detect_with_template(gray, object_name, model)
            else:
                continue

            detections.extend(object_detections)

        # Aplicar Non-Maximum Suppression para eliminar detecções duplicadas
        detections = self._apply_nms(detections)

        return detections

    def _detect_with_orb(
        self,
        gray: np.ndarray,
        object_name: str,
        model: Dict
    ) -> List[Dict]:
        """
        Detecta objeto usando ORB features

        Args:
            gray: Frame em escala de cinza
            object_name: Nome do objeto
            model: Modelo treinado

        Returns:
            Lista de detecções
        """
        # Detectar keypoints e descriptors no frame
        keypoints, descriptors = self.orb.detectAndCompute(gray, None)

        if descriptors is None:
            return []

        # Matching com descriptors do modelo
        trained_descriptors = model['descriptors']
        matches = self.bf_orb.knnMatch(trained_descriptors, descriptors, k=2)

        # Aplicar ratio test (Lowe's ratio test)
        good_matches = []
        for match_pair in matches:
            if len(match_pair) == 2:
                m, n = match_pair
                if m.distance < 0.75 * n.distance:
                    good_matches.append(m)

        # Verificar se há matches suficientes
        if len(good_matches) < self.match_threshold:
            return []

        # Extrair pontos dos matches
        matched_keypoints = [keypoints[m.trainIdx] for m in good_matches]

        if len(matched_keypoints) < 4:
            return []

        # Calcular bounding box a partir dos keypoints
        points = np.array([kp.pt for kp in matched_keypoints])
        x, y, w, h = cv2.boundingRect(points.astype(np.float32))

        # Expandir bbox um pouco
        padding = 10
        x = max(0, x - padding)
        y = max(0, y - padding)
        w = w + 2 * padding
        h = h + 2 * padding

        confidence = min(len(good_matches) / (self.match_threshold * 2), 1.0)

        return [{
            'object_name': object_name,
            'bbox': (x, y, w, h),
            'confidence': confidence,
            'num_matches': len(good_matches),
            'method': 'orb'
        }]

    def _detect_with_sift(
        self,
        gray: np.ndarray,
        object_name: str,
        model: Dict
    ) -> List[Dict]:
        """
        Detecta objeto usando SIFT features

        Args:
            gray: Frame em escala de cinza
            object_name: Nome do objeto
            model: Modelo treinado

        Returns:
            Lista de detecções
        """
        # Detectar keypoints e descriptors no frame
        keypoints, descriptors = self.sift.detectAndCompute(gray, None)

        if descriptors is None:
            return []

        # Matching com descriptors do modelo
        trained_descriptors = model['descriptors']
        matches = self.bf_sift.knnMatch(trained_descriptors, descriptors, k=2)

        # Aplicar ratio test
        good_matches = []
        for match_pair in matches:
            if len(match_pair) == 2:
                m, n = match_pair
                if m.distance < 0.7 * n.distance:
                    good_matches.append(m)

        # Verificar se há matches suficientes
        if len(good_matches) < self.match_threshold:
            return []

        # Extrair pontos dos matches
        matched_keypoints = [keypoints[m.trainIdx] for m in good_matches]

        if len(matched_keypoints) < 4:
            return []

        # Calcular bounding box
        points = np.array([kp.pt for kp in matched_keypoints])
        x, y, w, h = cv2.boundingRect(points.astype(np.float32))

        # Expandir bbox
        padding = 10
        x = max(0, x - padding)
        y = max(0, y - padding)
        w = w + 2 * padding
        h = h + 2 * padding

        confidence = min(len(good_matches) / (self.match_threshold * 2), 1.0)

        return [{
            'object_name': object_name,
            'bbox': (x, y, w, h),
            'confidence': confidence,
            'num_matches': len(good_matches),
            'method': 'sift'
        }]

    def _detect_with_template(
        self,
        gray: np.ndarray,
        object_name: str,
        model: Dict
    ) -> List[Dict]:
        """
        Detecta objeto usando Template Matching

        Args:
            gray: Frame em escala de cinza
            object_name: Nome do objeto
            model: Modelo treinado

        Returns:
            Lista de detecções
        """
        detections = []
        templates = model['templates']

        for template_info in templates:
            template = template_info['template']
            scale = template_info['scale']

            # Template matching
            result = cv2.matchTemplate(gray, template, cv2.TM_CCOEFF_NORMED)

            # Encontrar picos acima do threshold
            threshold = self.confidence_threshold
            locations = np.where(result >= threshold)

            h, w = template.shape

            for pt in zip(*locations[::-1]):
                x, y = pt
                confidence = result[y, x]

                detections.append({
                    'object_name': object_name,
                    'bbox': (x, y, w, h),
                    'confidence': float(confidence),
                    'scale': scale,
                    'method': 'template'
                })

        return detections

    def _apply_nms(self, detections: List[Dict]) -> List[Dict]:
        """
        Aplica Non-Maximum Suppression

        Args:
            detections: Lista de detecções

        Returns:
            Lista de detecções filtradas
        """
        if len(detections) == 0:
            return []

        # Agrupar detecções por objeto
        objects_groups = {}
        for det in detections:
            obj_name = det['object_name']
            if obj_name not in objects_groups:
                objects_groups[obj_name] = []
            objects_groups[obj_name].append(det)

        # Aplicar NMS para cada objeto
        filtered_detections = []

        for obj_name, obj_detections in objects_groups.items():
            boxes = [det['bbox'] for det in obj_detections]
            scores = [det['confidence'] for det in obj_detections]

            selected_indices = non_max_suppression(boxes, scores, self.nms_threshold)

            for idx in selected_indices:
                filtered_detections.append(obj_detections[idx])

        return filtered_detections


class VideoProcessor:
    """
    Classe para processar vídeos com detecção de objetos
    """

    def __init__(
        self,
        detector: ObjectDetector,
        config: Dict,
        logger: Optional[logging.Logger] = None
    ):
        """
        Inicializa processador de vídeo

        Args:
            detector: Detector de objetos
            config: Configurações
            logger: Logger
        """
        self.detector = detector
        self.config = config
        self.logger = logger or logging.getLogger(__name__)

    def process_video(
        self,
        video_path: str,
        output_path: Optional[str] = None,
        display: bool = True
    ) -> List[List[Dict]]:
        """
        Processa vídeo e detecta objetos

        Args:
            video_path: Caminho do vídeo de entrada
            output_path: Caminho do vídeo de saída (opcional)
            display: Mostrar vídeo durante processamento

        Returns:
            Lista de detecções por frame
        """
        cap = cv2.VideoCapture(video_path)

        if not cap.isOpened():
            self.logger.error(f"Não foi possível abrir vídeo: {video_path}")
            return []

        # Obter propriedades do vídeo
        fps = int(cap.get(cv2.CAP_PROP_FPS))
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

        self.logger.info(f"Processando vídeo: {width}x{height} @ {fps}fps, {total_frames} frames")

        # Criar video writer se necessário
        writer = None
        if output_path:
            fourcc = cv2.VideoWriter_fourcc(*'mp4v')
            writer = cv2.VideoWriter(output_path, fourcc, fps, (width, height))

        all_detections = []
        frame_count = 0

        while True:
            ret, frame = cap.read()
            if not ret:
                break

            frame_count += 1

            # Detectar objetos
            detections = self.detector.detect_objects(frame)
            all_detections.append(detections)

            # Visualizar detecções no frame
            annotated_frame = self._draw_detections(frame.copy(), detections)

            # Adicionar informações
            info_text = f"Frame: {frame_count}/{total_frames} | Deteccoes: {len(detections)}"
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
                cv2.imshow("Deteccao de Objetos", annotated_frame)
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

        return all_detections

    def _draw_detections(self, frame: np.ndarray, detections: List[Dict]) -> np.ndarray:
        """
        Desenha detecções no frame

        Args:
            frame: Frame de vídeo
            detections: Lista de detecções

        Returns:
            Frame anotado
        """
        for det in detections:
            x, y, w, h = det['bbox']
            confidence = det['confidence']
            object_name = det['object_name']

            # Desenhar bounding box
            color = (0, 255, 0)  # Verde
            cv2.rectangle(frame, (x, y), (x + w, y + h), color, 2)

            # Desenhar label
            label = f"{object_name}: {confidence:.2f}"
            cv2.putText(
                frame,
                label,
                (x, y - 10),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                color,
                2
            )

        return frame
