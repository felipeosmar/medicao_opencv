#!/usr/bin/env python3
"""
Exemplo de uso programático do sistema
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))

from src.utils import load_config, setup_logging
from src.calibration import CameraCalibrator
from src.training import ObjectTrainer
from src.detection import ObjectDetector
from src.measurement import ObjectMeasurer, VideoMeasurementProcessor


def example_calibration():
    """Exemplo de calibração"""
    print("\n=== EXEMPLO: CALIBRAÇÃO ===\n")

    config = load_config('config/settings.yaml')
    logger = setup_logging(config)

    calibrator = CameraCalibrator(config['calibration'], logger)

    # Opção 1: Carregar calibração existente
    if calibrator.load_calibration():
        print("✓ Calibração carregada com sucesso!")
        info = calibrator.get_calibration_info()
        print(f"  Pixels/mm: {info['pixels_per_mm']:.2f}")

    # Opção 2: Calibrar com imagem ArUco
    # import cv2
    # image = cv2.imread('data/calibration/aruco.jpg')
    # calibrator.calibrate_with_aruco(image, marker_id=0, marker_size_mm=50.0)

    # Opção 3: Calibração interativa com webcam
    # from src.calibration import interactive_aruco_calibration
    # interactive_aruco_calibration(config['calibration'], logger, camera_index=0)

    # Converter pixels para mm
    if calibrator.is_calibrated():
        width_mm = calibrator.pixels_to_mm(150)
        print(f"\n150 pixels = {width_mm:.2f} mm")


def example_training():
    """Exemplo de treinamento"""
    print("\n=== EXEMPLO: TREINAMENTO ===\n")

    config = load_config('config/settings.yaml')
    logger = setup_logging(config)

    trainer = ObjectTrainer(config['training'], logger)

    # Opção 1: Carregar modelos existentes
    if trainer.load_models():
        print("✓ Modelos carregados com sucesso!")
        objects = trainer.get_trained_objects()
        print(f"  Objetos: {objects}")
        for obj in objects:
            info = trainer.get_object_info(obj)
            print(f"    - {obj}: {info}")

    # Opção 2: Treinar novos objetos
    # trainer.train_from_directory('data/training')

    # Opção 3: Adicionar objeto individual
    # image_files = ['obj1.jpg', 'obj2.jpg', 'obj3.jpg']
    # trainer.add_object('novo_objeto', image_files)


def example_detection_and_measurement():
    """Exemplo de detecção e medição"""
    print("\n=== EXEMPLO: DETECÇÃO E MEDIÇÃO ===\n")

    config = load_config('config/settings.yaml')
    logger = setup_logging(config)

    # Carregar calibração
    calibrator = CameraCalibrator(config['calibration'], logger)
    if not calibrator.load_calibration():
        print("✗ Sistema não calibrado!")
        return

    # Carregar modelos treinados
    trainer = ObjectTrainer(config['training'], logger)
    if not trainer.load_models():
        print("✗ Nenhum modelo treinado encontrado!")
        return

    # Criar detector e medidor
    detector = ObjectDetector(trainer.trained_objects, config['detection'], logger)
    measurer = ObjectMeasurer(calibrator, config['measurement'], logger)

    # Criar processador de vídeo
    processor = VideoMeasurementProcessor(
        detector,
        measurer,
        config['video'],
        logger
    )

    # Processar vídeo
    video_path = 'data/videos/exemplo.mp4'
    measurements, csv_path = processor.process_video(
        video_path,
        output_video_path='data/output/resultado.mp4',
        display=True
    )

    print(f"\n✓ Processamento concluído!")
    print(f"  Total de frames: {len(measurements)}")
    print(f"  CSV: {csv_path}")


def example_single_image():
    """Exemplo de detecção em uma única imagem"""
    print("\n=== EXEMPLO: DETECÇÃO EM IMAGEM ===\n")

    import cv2
    from src.utils import load_config, setup_logging
    from src.calibration import CameraCalibrator
    from src.training import ObjectTrainer
    from src.detection import ObjectDetector
    from src.measurement import ObjectMeasurer

    config = load_config('config/settings.yaml')
    logger = setup_logging(config)

    # Carregar calibração e modelos
    calibrator = CameraCalibrator(config['calibration'], logger)
    calibrator.load_calibration()

    trainer = ObjectTrainer(config['training'], logger)
    trainer.load_models()

    # Criar detector e medidor
    detector = ObjectDetector(trainer.trained_objects, config['detection'], logger)
    measurer = ObjectMeasurer(calibrator, config['measurement'], logger)

    # Carregar imagem
    image = cv2.imread('data/test_image.jpg')

    # Detectar objetos
    detections = detector.detect_objects(image)
    print(f"Objetos detectados: {len(detections)}")

    # Medir objetos
    measurements = measurer.measure_all_detections(detections)

    for meas in measurements:
        print(f"\n{meas['object_name']}:")
        print(f"  Largura: {meas['width_mm']:.2f} mm")
        print(f"  Altura: {meas['height_mm']:.2f} mm")
        print(f"  Área: {meas['area_mm2']:.2f} mm²")

    # Desenhar medições
    annotated = measurer.draw_measurements(image, measurements)
    cv2.imwrite('resultado.jpg', annotated)
    print("\nImagem salva em: resultado.jpg")


if __name__ == "__main__":
    print("\n" + "="*60)
    print("EXEMPLOS DE USO DO SISTEMA")
    print("="*60)

    example_calibration()
    example_training()

    # Descomente para executar detecção
    # example_detection_and_measurement()
    # example_single_image()

    print("\n" + "="*60)
