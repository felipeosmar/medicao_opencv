# Guia Rápido de Início

## 🚀 Setup Inicial (5 minutos)

### 1. Instalar Dependências

```bash
pip install -r requirements.txt
```

### 2. Verificar Instalação

```bash
python -c "import cv2; print('OpenCV:', cv2.__version__)"
```

## 📝 Passos para Uso

### Passo 1: Calibração (2 minutos)

**Opção Rápida - ArUco Marker:**

1. Imprima um marcador ArUco: https://chev.me/arucogen/
   - Tipo: 4x4, ID: 0, Tamanho: 50mm

2. Execute:
```bash
python main.py
# Escolha: 1 (Calibrar sistema)
# Escolha: 1 (ArUco marker)
# Informe: 50 (tamanho em mm)
# Posicione o marcador na webcam
# Pressione ESPAÇO para capturar
```

✅ **Calibração concluída!** Parâmetros salvos em `models/calibration_params.pkl`

---

### Passo 2: Treinamento (5 minutos)

1. **Organize suas imagens:**

```bash
data/training/
├── parafuso/          # 5-10 fotos de parafusos
├── porca/             # 5-10 fotos de porcas
└── engrenagem/        # 5-10 fotos de engrenagens
```

2. **Execute o treinamento:**

```bash
python main.py
# Escolha: 2 (Treinar objetos)
# Pressione ENTER (usa data/training/)
```

✅ **Treinamento concluído!** Modelos salvos em `models/trained_models/`

---

### Passo 3: Processar Vídeo (2 minutos)

1. **Coloque seu vídeo em** `data/videos/`

2. **Execute:**

```bash
python main.py
# Escolha: 3 (Processar vídeo)
# Informe: data/videos/seu_video.mp4
# Sim para salvar vídeo e CSV
```

✅ **Resultados em** `data/output/TIMESTAMP/`
- Vídeo anotado: `seu_video_annotated.mp4`
- Medições: `measurements_TIMESTAMP.csv`

---

## 🎯 Exemplo Completo de Uso

```bash
# 1. Calibrar
python main.py
> 1 → 1 → 50 → [ESPAÇO]

# 2. Treinar (com suas imagens em data/training/)
python main.py
> 2 → [ENTER]

# 3. Processar
python main.py
> 3 → data/videos/teste.mp4 → s → s → s

# 4. Ver status
python main.py
> 4
```

---

## 💡 Dicas Rápidas

### Calibração
- ✅ Superfície plana, boa iluminação
- ✅ Marcador bem enquadrado
- ⚠️ Recalibre se mudar distância/câmera

### Treinamento
- ✅ Mínimo 5 imagens por objeto
- ✅ Variar ângulos e iluminação
- ✅ Imagens nítidas

### Detecção
- ✅ Usar mesma câmera e distância da calibração
- ✅ Boa iluminação e foco
- ⚠️ Objetos muito pequenos (<50px) são difíceis

---

## 🔧 Solução de Problemas

### "Sistema não calibrado"
```bash
python main.py → Opção 1 (Calibrar)
```

### "Nenhum modelo treinado"
```bash
python main.py → Opção 2 (Treinar)
# Certifique-se de ter imagens em data/training/
```

### "Objetos não detectados"
1. Ajuste `confidence_threshold` em `config/settings.yaml`
2. Use mais imagens de treinamento
3. Tente método `sift` ao invés de `orb`

### "Muitos falsos positivos"
1. Aumente `confidence_threshold` em `config/settings.yaml`
2. Aumente `match_threshold` para 70-100

---

## 📊 Verificar Resultados

### Vídeo Anotado
Abra `data/output/TIMESTAMP/video_annotated.mp4`

### CSV de Medições
```bash
# Ver em Excel ou LibreOffice
libreoffice data/output/TIMESTAMP/measurements_*.csv

# Ou via Python
import pandas as pd
df = pd.read_csv('data/output/.../measurements_*.csv')
print(df.head())
```

---

## 🎓 Próximos Passos

1. ✅ Execute `python example_usage.py` para ver exemplos de código
2. ✅ Leia `README.md` para documentação completa
3. ✅ Ajuste `config/settings.yaml` para suas necessidades
4. ✅ Experimente diferentes métodos de detecção (orb/sift/template)

---

**Dúvidas?** Consulte `README.md` ou abra uma issue!
