# Diretório de Vídeos

Coloque aqui os vídeos que deseja processar.

## Formatos Suportados

- MP4
- AVI
- MOV
- MKV
- Qualquer formato suportado pelo OpenCV

## Recomendações

- **Resolução**: Mínimo 640x480 pixels
- **FPS**: 24-30 fps
- **Qualidade**: Boa iluminação e foco
- **Estabilidade**: Câmera fixa ou estável
- **Distância**: Mantenha a mesma distância usada na calibração

## Processamento

O sistema irá:
1. Detectar objetos frame-a-frame
2. Medir dimensões em milímetros
3. Gerar vídeo anotado
4. Exportar medições em CSV

Os resultados serão salvos em `data/output/`
