#!/usr/bin/env python3
"""
Sistema de Detecção e Medição de Objetos Industriais
Interface Principal
"""

import os
import sys
from pathlib import Path

# Adicionar src ao path
sys.path.insert(0, str(Path(__file__).parent))

from src.utils import load_config, setup_logging, create_output_directory
from src.calibration import CameraCalibrator, interactive_aruco_calibration
from src.training import ObjectTrainer
from src.detection import ObjectDetector, VideoProcessor
from src.measurement import ObjectMeasurer, VideoMeasurementProcessor


class IndustrialObjectSystem:
    """
    Sistema principal de detecção e medição
    """

    def __init__(self, config_path: str = "config/settings.yaml"):
        """
        Inicializa sistema

        Args:
            config_path: Caminho para arquivo de configuração
        """
        self.config = load_config(config_path)
        self.logger = setup_logging(self.config)

        self.calibrator = None
        self.trainer = None
        self.detector = None
        self.measurer = None

        self.logger.info("Sistema de Detecção e Medição iniciado")

    def run_calibration(self, method: str = "aruco", camera_index: int = 0):
        """
        Executa calibração do sistema

        Args:
            method: Método de calibração ("aruco", "chessboard")
            camera_index: Índice da câmera
        """
        self.logger.info(f"Iniciando calibração com método: {method}")

        calibration_config = self.config['calibration']
        self.calibrator = CameraCalibrator(calibration_config, self.logger)

        if method == "aruco":
            params = interactive_aruco_calibration(
                calibration_config,
                self.logger,
                camera_index
            )
            if params:
                self.logger.info("Calibração concluída com sucesso!")
                self.logger.info(f"Pixels por mm: {params['pixels_per_mm']:.2f}")
            else:
                self.logger.error("Falha na calibração")

        elif method == "chessboard":
            self.logger.info("Calibração com tabuleiro não implementada interativamente")
            self.logger.info("Use uma imagem do tabuleiro e chame calibrator.calibrate_with_chessboard()")

    def run_training(self, training_dir: str = "data/training"):
        """
        Executa treinamento com imagens de objetos

        Args:
            training_dir: Diretório com subpastas de objetos
        """
        self.logger.info(f"Iniciando treinamento de objetos de {training_dir}")

        training_config = self.config['training']
        self.trainer = ObjectTrainer(training_config, self.logger)

        trained_objects = self.trainer.train_from_directory(training_dir)

        if trained_objects:
            self.logger.info("Treinamento concluído!")
            self.logger.info(f"Objetos treinados: {list(trained_objects.keys())}")
        else:
            self.logger.error("Nenhum objeto foi treinado")

    def run_detection_and_measurement(
        self,
        video_path: str,
        save_video: bool = True,
        save_csv: bool = True,
        display: bool = True
    ):
        """
        Executa detecção e medição em vídeo

        Args:
            video_path: Caminho do vídeo
            save_video: Salvar vídeo anotado
            save_csv: Salvar medições em CSV
            display: Mostrar vídeo durante processamento
        """
        self.logger.info(f"Processando vídeo: {video_path}")

        # Carregar calibração
        if self.calibrator is None:
            calibration_config = self.config['calibration']
            self.calibrator = CameraCalibrator(calibration_config, self.logger)

        if not self.calibrator.is_calibrated():
            self.logger.error("Sistema não calibrado! Execute calibração primeiro.")
            return

        # Carregar modelos treinados
        if self.trainer is None:
            training_config = self.config['training']
            self.trainer = ObjectTrainer(training_config, self.logger)

        if not self.trainer.load_models():
            self.logger.error("Nenhum modelo treinado encontrado! Execute treinamento primeiro.")
            return

        # Criar detector
        detection_config = self.config['detection']
        self.detector = ObjectDetector(
            self.trainer.trained_objects,
            detection_config,
            self.logger
        )

        # Criar medidor
        measurement_config = self.config['measurement']
        self.measurer = ObjectMeasurer(
            self.calibrator,
            measurement_config,
            self.logger
        )

        # Criar processador
        video_config = self.config['video']
        processor = VideoMeasurementProcessor(
            self.detector,
            self.measurer,
            video_config,
            self.logger
        )

        # Preparar caminhos de saída
        output_video_path = None
        output_csv_path = None

        if save_video or save_csv:
            output_dir = create_output_directory(video_config.get('output_dir', 'data/output'))

            if save_video:
                video_name = Path(video_path).stem
                output_video_path = os.path.join(output_dir, f"{video_name}_annotated.mp4")

            if save_csv:
                output_csv_path = output_dir

        # Processar vídeo
        measurements, csv_path = processor.process_video(
            video_path,
            output_video_path,
            output_csv_path,
            display
        )

        self.logger.info("Processamento concluído!")
        if output_video_path:
            self.logger.info(f"Vídeo salvo em: {output_video_path}")
        if csv_path:
            self.logger.info(f"Medições salvas em: {csv_path}")

    def show_status(self):
        """Mostra status do sistema"""
        print("\n" + "="*60)
        print("STATUS DO SISTEMA")
        print("="*60)

        # Status da calibração
        if self.calibrator is None:
            calibration_config = self.config['calibration']
            self.calibrator = CameraCalibrator(calibration_config, self.logger)

        if self.calibrator.is_calibrated():
            info = self.calibrator.get_calibration_info()
            print(f"\n✓ CALIBRAÇÃO: OK")
            print(f"  Método: {info['method']}")
            print(f"  Pixels/mm: {info['pixels_per_mm']:.2f}")
        else:
            print(f"\n✗ CALIBRAÇÃO: Não calibrado")

        # Status do treinamento
        if self.trainer is None:
            training_config = self.config['training']
            self.trainer = ObjectTrainer(training_config, self.logger)
            self.trainer.load_models()

        trained_objects = self.trainer.get_trained_objects()
        if trained_objects:
            print(f"\n✓ TREINAMENTO: OK")
            print(f"  Objetos treinados: {len(trained_objects)}")
            for obj_name in trained_objects:
                info = self.trainer.get_object_info(obj_name)
                print(f"    - {obj_name}: {info['method']}, {info.get('num_features', info.get('num_templates', 0))} features")
        else:
            print(f"\n✗ TREINAMENTO: Nenhum objeto treinado")

        print("\n" + "="*60 + "\n")


def print_menu():
    """Imprime menu principal"""
    print("\n" + "="*60)
    print("SISTEMA DE DETECÇÃO E MEDIÇÃO DE OBJETOS INDUSTRIAIS")
    print("="*60)
    print("\n1. Calibrar sistema")
    print("2. Treinar objetos")
    print("3. Processar vídeo (detectar e medir)")
    print("4. Status do sistema")
    print("5. Sair")
    print("\n" + "="*60)


def main():
    """Função principal"""
    system = IndustrialObjectSystem()

    while True:
        print_menu()
        choice = input("\nEscolha uma opção: ").strip()

        if choice == "1":
            print("\nMétodos de calibração:")
            print("1. ArUco marker (recomendado)")
            print("2. Tabuleiro de xadrez")

            method_choice = input("Escolha o método: ").strip()

            if method_choice == "1":
                marker_size = input(f"Tamanho do marcador ArUco em mm (padrão: 50): ").strip()
                if marker_size:
                    system.config['calibration']['aruco_marker_size_mm'] = float(marker_size)

                system.run_calibration(method="aruco")

            elif method_choice == "2":
                print("Calibração com tabuleiro de xadrez requer uma imagem.")
                print("Use o código diretamente para esta opção.")

        elif choice == "2":
            training_dir = input(f"Diretório de treinamento (padrão: data/training): ").strip()
            if not training_dir:
                training_dir = "data/training"

            if not os.path.exists(training_dir):
                print(f"Diretório {training_dir} não encontrado!")
                continue

            system.run_training(training_dir)

        elif choice == "3":
            video_path = input("Caminho do vídeo: ").strip()

            if not os.path.exists(video_path):
                print(f"Vídeo {video_path} não encontrado!")
                continue

            save_video = input("Salvar vídeo anotado? (s/n, padrão: s): ").strip().lower() != 'n'
            save_csv = input("Salvar medições em CSV? (s/n, padrão: s): ").strip().lower() != 'n'
            display = input("Mostrar vídeo durante processamento? (s/n, padrão: s): ").strip().lower() != 'n'

            system.run_detection_and_measurement(
                video_path,
                save_video=save_video,
                save_csv=save_csv,
                display=display
            )

        elif choice == "4":
            system.show_status()

        elif choice == "5":
            print("\nEncerrando sistema...")
            break

        else:
            print("\nOpção inválida!")


if __name__ == "__main__":
    main()
