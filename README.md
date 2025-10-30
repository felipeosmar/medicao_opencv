# Sistema de Detecção e Medição de Objetos Industriais

Sistema completo em Python utilizando OpenCV para detectar e medir objetos industriais em vídeos, com conversão de pixels para milímetros.

## 📋 Características

- **Calibração Precisa**: Conversão pixel→mm usando ArUco markers ou tabuleiro de xadrez
- **Treinamento Flexível**: Suporte para múltiplos métodos de detecção (ORB, SIFT, Template Matching)
- **Detecção em Vídeo**: Processamento frame-a-frame com tracking de objetos
- **Medição Automática**: Cálculo de largura, altura, área e diagonal em milímetros
- **Exportação de Dados**: Vídeo anotado + CSV com todas as medições

## 🗂️ Estrutura do Projeto

```
medicao_opencv/
├── config/
│   └── settings.yaml           # Configurações gerais
├── data/
│   ├── calibration/            # Imagens para calibração
│   ├── training/               # Imagens dos objetos para treinar
│   │   ├── objeto1/
│   │   ├── objeto2/
│   │   └── ...
│   └── videos/                 # Vídeos para processamento
├── models/
│   ├── calibration_params.pkl  # Parâmetros de calibração salvos
│   └── trained_models/         # Modelos treinados
│       └── trained_objects.pkl
├── src/
│   ├── __init__.py
│   ├── calibration.py          # Módulo de calibração
│   ├── training.py             # Módulo de treinamento
│   ├── detection.py            # Módulo de detecção
│   ├── measurement.py          # Módulo de medição
│   └── utils.py                # Funções auxiliares
├── main.py                     # Interface principal
├── requirements.txt
└── README.md
```

## 🚀 Instalação

### 1. Pré-requisitos

- Python 3.8 ou superior
- Webcam (para calibração interativa)

### 2. Instalar Dependências

```bash
pip install -r requirements.txt
```

### 3. Verificar Instalação

```bash
python -c "import cv2; print(cv2.__version__)"
```

## 📖 Guia de Uso

### 1. Executar o Sistema

```bash
python main.py
```

### 2. Fluxo de Trabalho Completo

#### **Passo 1: Calibração**

A calibração é essencial para converter pixels em milímetros.

##### Opção A: Usando ArUco Marker (Recomendado)

1. Imprima um marcador ArUco (disponível em https://chev.me/arucogen/)
   - Tipo: 4x4
   - ID: 0
   - Tamanho: 50mm (ou outro conhecido)

2. Execute a calibração:
   - Escolha opção `1. Calibrar sistema`
   - Escolha `1. ArUco marker`
   - Informe o tamanho real do marcador em mm
   - Posicione o marcador na frente da câmera
   - Pressione `ESPAÇO` para capturar
   - Pressione `ESC` para cancelar

3. Parâmetros salvos em `models/calibration_params.pkl`

##### Opção B: Usando Tabuleiro de Xadrez

1. Imprima um tabuleiro de xadrez 9x6
2. Use o código Python diretamente (não há interface no menu)

#### **Passo 2: Treinamento**

Treine o sistema com imagens dos objetos que deseja detectar.

1. **Organize as imagens**:
   ```
   data/training/
   ├── parafuso/
   │   ├── img001.jpg
   │   ├── img002.jpg
   │   └── ...
   ├── porca/
   │   ├── img001.jpg
   │   └── ...
   └── engrenagem/
       └── ...
   ```

2. **Execute o treinamento**:
   - Escolha opção `2. Treinar objetos`
   - Informe o diretório (padrão: `data/training`)
   - O sistema processará automaticamente todas as subpastas

3. **Recomendações**:
   - Mínimo 5-10 imagens por objeto
   - Imagens em diferentes ângulos e iluminações
   - Objetos bem visíveis e focados

4. Modelos salvos em `models/trained_models/trained_objects.pkl`

#### **Passo 3: Detecção e Medição**

Processe vídeos para detectar e medir objetos.

1. **Coloque o vídeo** em `data/videos/`

2. **Execute o processamento**:
   - Escolha opção `3. Processar vídeo (detectar e medir)`
   - Informe o caminho do vídeo
   - Configure opções de salvamento

3. **Saída**:
   - Vídeo anotado: `data/output/TIMESTAMP/video_annotated.mp4`
   - Medições CSV: `data/output/TIMESTAMP/measurements_TIMESTAMP.csv`

#### **Passo 4: Verificar Status**

- Escolha opção `4. Status do sistema`
- Mostra informações sobre calibração e objetos treinados

## ⚙️ Configuração

Edite `config/settings.yaml` para personalizar:

```yaml
# Método de detecção: "orb", "sift", "template"
training:
  method: "orb"
  orb_features: 2000

# Thresholds de confiança
detection:
  confidence_threshold: 0.7
  match_threshold: 50

# Visualização
measurement:
  show_bounding_box: true
  show_dimensions: true
  show_area: true
  color_box: [0, 255, 0]  # Verde
```

## 🔬 Métodos de Detecção

### 1. ORB (Oriented FAST and Rotated BRIEF)

**Melhor para**: Objetos com texturas e padrões distintos

- ✅ Rápido e eficiente
- ✅ Invariante a rotação e escala
- ✅ Bom para objetos com cantos e bordas
- ❌ Não funciona bem com superfícies lisas

### 2. SIFT (Scale-Invariant Feature Transform)

**Melhor para**: Objetos complexos com muitos detalhes

- ✅ Muito robusto
- ✅ Excelente invariância a escala e rotação
- ✅ Funciona bem com mudanças de iluminação
- ❌ Mais lento que ORB

### 3. Template Matching

**Melhor para**: Objetos com forma bem definida e pouca variação

- ✅ Simples e direto
- ✅ Funciona bem para objetos rígidos
- ❌ Sensível a rotação e escala
- ❌ Menos robusto a mudanças de iluminação

## 📊 Formato do CSV de Saída

```csv
frame,timestamp,object_name,width_mm,height_mm,area_mm2,diagonal_mm,center_x,center_y,confidence
1,1698765432.123,parafuso,12.5,45.3,566.25,47.2,320,240,0.85
2,1698765432.156,parafuso,12.6,45.1,568.26,47.1,322,242,0.87
...
```

## 🛠️ Uso Programático

### Exemplo: Calibração

```python
from src.calibration import CameraCalibrator
from src.utils import load_config

config = load_config('config/settings.yaml')
calibrator = CameraCalibrator(config['calibration'])

# Calibrar com ArUco
import cv2
image = cv2.imread('data/calibration/aruco_marker.jpg')
params = calibrator.calibrate_with_aruco(image, marker_id=0, marker_size_mm=50.0)

# Converter pixels para mm
width_mm = calibrator.pixels_to_mm(150)  # 150 pixels → mm
```

### Exemplo: Treinamento

```python
from src.training import ObjectTrainer

trainer = ObjectTrainer(config['training'])
trained_objects = trainer.train_from_directory('data/training')

# Adicionar novo objeto
image_files = ['obj1.jpg', 'obj2.jpg', 'obj3.jpg']
trainer.add_object('novo_objeto', image_files)
```

### Exemplo: Detecção e Medição

```python
from src.detection import ObjectDetector, VideoProcessor
from src.measurement import ObjectMeasurer, VideoMeasurementProcessor

# Carregar modelos
trainer.load_models()
calibrator.load_calibration()

# Criar detector e medidor
detector = ObjectDetector(trainer.trained_objects, config['detection'])
measurer = ObjectMeasurer(calibrator, config['measurement'])

# Processar vídeo
processor = VideoMeasurementProcessor(detector, measurer, config['video'])
measurements, csv_path = processor.process_video('video.mp4')
```

## 🔍 Dicas e Troubleshooting

### Calibração

- ✅ Use uma superfície plana para o marcador
- ✅ Evite sombras e reflexos
- ✅ Mantenha a câmera perpendicular ao marcador
- ⚠️ Recalibre se mudar a distância ou lente da câmera

### Treinamento

- ✅ Use imagens de alta qualidade
- ✅ Varie ângulos e condições de iluminação
- ✅ Evite imagens borradas ou com motion blur
- ⚠️ Mínimo 5 imagens por objeto (ideal: 10-20)

### Detecção

- ✅ Ajuste `confidence_threshold` se houver muitos falsos positivos
- ✅ Ajuste `match_threshold` se objetos não forem detectados
- ✅ Use `orb` para rapidez, `sift` para precisão
- ⚠️ Objetos muito pequenos (<50 pixels) são difíceis de detectar

## 📈 Melhorias Futuras

- [ ] Integração com YOLO/SSD para deep learning
- [ ] Calibração automática de distorção de lente
- [ ] Interface gráfica (GUI)
- [ ] Suporte para múltiplas câmeras
- [ ] Detecção 3D com câmeras estéreo
- [ ] API REST para integração com outros sistemas

## 📝 Licença

Este projeto é fornecido como código aberto para uso educacional e comercial.

## 👤 Autor

Desenvolvido para medição de objetos industriais.

## 🤝 Contribuições

Contribuições são bem-vindas! Sinta-se livre para abrir issues ou pull requests.

## 📧 Suporte

Para questões e suporte, abra uma issue no repositório.
