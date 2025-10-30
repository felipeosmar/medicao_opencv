"""
Módulo de treinamento para detecção de objetos
"""

import os
import cv2
import numpy as np
from typing import Dict, List, Optional, Tuple
import logging
from pathlib import Path
from .utils import save_pickle, load_pickle, get_image_files


class ObjectTrainer:
    """
    Classe para treinar modelos de detecção de objetos
    """

    def __init__(self, config: Dict, logger: Optional[logging.Logger] = None):
        """
        Inicializa treinador

        Args:
            config: Configurações de treinamento
            logger: Logger para mensagens
        """
        self.config = config
        self.logger = logger or logging.getLogger(__name__)
        self.method = config.get('method', 'orb')
        self.models_dir = config.get('models_dir', 'models/trained_models')
        self.trained_objects = {}

    def train_from_directory(self, training_dir: str = "data/training") -> Dict:
        """
        Treina modelos a partir de diretório com subpastas de objetos

        Estrutura esperada:
        training_dir/
            objeto1/
                img1.jpg
                img2.jpg
            objeto2/
                img1.jpg

        Args:
            training_dir: Diretório raiz com subpastas de objetos

        Returns:
            Dicionário com objetos treinados
        """
        self.logger.info(f"Iniciando treinamento a partir de {training_dir}")

        # Verificar se diretório existe
        if not os.path.exists(training_dir):
            self.logger.error(f"Diretório {training_dir} não encontrado")
            return {}

        # Iterar sobre subpastas (cada uma é um objeto)
        for object_name in os.listdir(training_dir):
            object_path = os.path.join(training_dir, object_name)

            if not os.path.isdir(object_path):
                continue

            self.logger.info(f"Treinando objeto: {object_name}")

            # Obter imagens do objeto
            image_files = get_image_files(object_path)

            if len(image_files) < self.config.get('min_images_per_object', 5):
                self.logger.warning(
                    f"Poucas imagens para {object_name} ({len(image_files)}). "
                    f"Mínimo recomendado: {self.config.get('min_images_per_object', 5)}"
                )

            # Treinar modelo para este objeto
            if self.method == 'orb':
                model = self._train_orb(image_files)
            elif self.method == 'sift':
                model = self._train_sift(image_files)
            elif self.method == 'template':
                model = self._train_template(image_files)
            else:
                self.logger.error(f"Método {self.method} não suportado")
                continue

            if model:
                self.trained_objects[object_name] = model
                self.logger.info(f"Objeto {object_name} treinado com sucesso")

        # Salvar modelos
        self.save_models()

        return self.trained_objects

    def _train_orb(self, image_files: List[str]) -> Optional[Dict]:
        """
        Treina usando ORB features

        Args:
            image_files: Lista de caminhos de imagens

        Returns:
            Dicionário com modelo treinado
        """
        orb = cv2.ORB_create(nfeatures=self.config.get('orb_features', 2000))

        all_keypoints = []
        all_descriptors = []
        image_shapes = []

        for img_path in image_files:
            img = cv2.imread(img_path)
            if img is None:
                self.logger.warning(f"Não foi possível ler {img_path}")
                continue

            gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
            keypoints, descriptors = orb.detectAndCompute(gray, None)

            if descriptors is not None:
                all_keypoints.append(keypoints)
                all_descriptors.append(descriptors)
                image_shapes.append(gray.shape)

        if not all_descriptors:
            self.logger.error("Nenhum descriptor ORB encontrado")
            return None

        # Concatenar todos os descriptors
        descriptors_array = np.vstack(all_descriptors)

        return {
            'method': 'orb',
            'descriptors': descriptors_array,
            'num_images': len(image_files),
            'num_features': len(descriptors_array),
            'image_shapes': image_shapes,
            'reference_images': image_files
        }

    def _train_sift(self, image_files: List[str]) -> Optional[Dict]:
        """
        Treina usando SIFT features

        Args:
            image_files: Lista de caminhos de imagens

        Returns:
            Dicionário com modelo treinado
        """
        sift = cv2.SIFT_create(nfeatures=self.config.get('sift_features', 1000))

        all_keypoints = []
        all_descriptors = []
        image_shapes = []

        for img_path in image_files:
            img = cv2.imread(img_path)
            if img is None:
                self.logger.warning(f"Não foi possível ler {img_path}")
                continue

            gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
            keypoints, descriptors = sift.detectAndCompute(gray, None)

            if descriptors is not None:
                all_keypoints.append(keypoints)
                all_descriptors.append(descriptors)
                image_shapes.append(gray.shape)

        if not all_descriptors:
            self.logger.error("Nenhum descriptor SIFT encontrado")
            return None

        # Concatenar todos os descriptors
        descriptors_array = np.vstack(all_descriptors)

        return {
            'method': 'sift',
            'descriptors': descriptors_array,
            'num_images': len(image_files),
            'num_features': len(descriptors_array),
            'image_shapes': image_shapes,
            'reference_images': image_files
        }

    def _train_template(self, image_files: List[str]) -> Optional[Dict]:
        """
        Treina usando Template Matching

        Args:
            image_files: Lista de caminhos de imagens

        Returns:
            Dicionário com modelo treinado
        """
        templates = []
        scales = self.config.get('template_scales', [0.5, 0.75, 1.0, 1.25, 1.5])

        for img_path in image_files:
            img = cv2.imread(img_path)
            if img is None:
                self.logger.warning(f"Não foi possível ler {img_path}")
                continue

            gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

            # Criar templates em múltiplas escalas
            for scale in scales:
                if scale != 1.0:
                    width = int(gray.shape[1] * scale)
                    height = int(gray.shape[0] * scale)
                    resized = cv2.resize(gray, (width, height))
                    templates.append({
                        'template': resized,
                        'scale': scale,
                        'source': img_path
                    })
                else:
                    templates.append({
                        'template': gray,
                        'scale': scale,
                        'source': img_path
                    })

        if not templates:
            self.logger.error("Nenhum template criado")
            return None

        return {
            'method': 'template',
            'templates': templates,
            'num_templates': len(templates),
            'scales': scales,
            'reference_images': image_files
        }

    def save_models(self) -> None:
        """Salva modelos treinados em arquivo"""
        if not self.trained_objects:
            self.logger.warning("Nenhum objeto treinado para salvar")
            return

        os.makedirs(self.models_dir, exist_ok=True)
        filepath = os.path.join(self.models_dir, 'trained_objects.pkl')

        save_pickle(self.trained_objects, filepath)
        self.logger.info(f"Modelos salvos em {filepath}")
        self.logger.info(f"Total de objetos treinados: {len(self.trained_objects)}")

    def load_models(self) -> bool:
        """
        Carrega modelos treinados salvos

        Returns:
            True se carregou com sucesso, False caso contrário
        """
        filepath = os.path.join(self.models_dir, 'trained_objects.pkl')
        models = load_pickle(filepath)

        if models is not None:
            self.trained_objects = models
            self.logger.info(f"Modelos carregados de {filepath}")
            self.logger.info(f"Objetos disponíveis: {list(self.trained_objects.keys())}")
            return True

        self.logger.warning(f"Nenhum modelo encontrado em {filepath}")
        return False

    def add_object(
        self,
        object_name: str,
        image_files: List[str]
    ) -> bool:
        """
        Adiciona novo objeto ao treinamento

        Args:
            object_name: Nome do objeto
            image_files: Lista de caminhos de imagens

        Returns:
            True se bem-sucedido
        """
        self.logger.info(f"Adicionando objeto: {object_name}")

        if self.method == 'orb':
            model = self._train_orb(image_files)
        elif self.method == 'sift':
            model = self._train_sift(image_files)
        elif self.method == 'template':
            model = self._train_template(image_files)
        else:
            self.logger.error(f"Método {self.method} não suportado")
            return False

        if model:
            self.trained_objects[object_name] = model
            self.save_models()
            return True

        return False

    def get_trained_objects(self) -> List[str]:
        """
        Retorna lista de objetos treinados

        Returns:
            Lista de nomes de objetos
        """
        return list(self.trained_objects.keys())

    def get_object_info(self, object_name: str) -> Optional[Dict]:
        """
        Retorna informações sobre objeto treinado

        Args:
            object_name: Nome do objeto

        Returns:
            Dicionário com informações ou None
        """
        if object_name not in self.trained_objects:
            return None

        model = self.trained_objects[object_name]
        info = {
            'name': object_name,
            'method': model.get('method'),
            'num_images': model.get('num_images', 0)
        }

        if model['method'] in ['orb', 'sift']:
            info['num_features'] = model.get('num_features', 0)
        elif model['method'] == 'template':
            info['num_templates'] = model.get('num_templates', 0)

        return info
