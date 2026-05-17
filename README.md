# Chatterbox Voice Cloning con SRT

Herramienta para generar audio clonado a partir de archivos de subtítulos SRT.

## Instalación

```bash
pip install chatterbox-tts
```

## Uso del CLI

El script `clon-voice-srt.py` genera archivos de audio WAV desde subtítulos SRT con control avanzado de timing y calidad.

### Sintaxis básica

```bash
python3 clon-voice-srt.py [opciones]
```

## Opciones principales

### Archivos de entrada y salida
- `--subtitles`: Archivo SRT de subtítulos (por defecto: `./assets/subtitles/subtitles_video_fr.srt`)
- `--voice`: Archivo de voz de referencia WAV (por defecto: `./assets/audio/voice-reference.wav`)
- `--output`: Directorio de salida (por defecto: `./output-srt`)

### Selección de modelo
- `--model`: Modelo a usar (`turbo` o `multilingual`)
  - `turbo`: Solo inglés, más rápido y eficiente (por defecto)
  - `multilingual`: Soporte para 23+ idiomas

### Control de idioma (solo modo multilingual)
- `--language-id`: Código de idioma (ej: `en`, `es`, `fr`, `de`)
- `--multilingual-t3-model`: Checkpoint específico (ej: `v3`)

### Control de generación
- `--attempts-per-segment`: Número de intentos por segmento (por defecto: 3)
- `--temperature`: Control de creatividad (por defecto: 0.8)
- `--top-p`: Control de muestreo (por defecto: 0.95)
- `--top-k`: Límite de tokens candidatos (por defecto: 1000)
- `--repetition-penalty`: Penalización por repetición (por defecto: 1.2)

### Control de acento y expresividad (solo multilingual)
- `--cfg-weight` / `--accent-strength`: Fuerza del acento (0.0-1.5, por defecto: 0.5)
  - Valores altos siguen más la voz de referencia
  - Valores bajos siguen más el idioma seleccionado
- `--exaggeration`: Control de expresividad (por defecto: 0.5)
- `--min-p`: Control de muestreo mínimo (por defecto: 0.05)

### Control de silencio
- `--keep-silence`: Mantener silencios originales del modelo
- `--silence-threshold-ratio`: Umbral para detectar silencio (por defecto: 0.02)
- `--trim-padding`: Margen de silencio en segundos (por defecto: 0.05)

## Ejemplos de uso

### Uso básico (modelo Turbo, inglés)
```bash
python3 clon-voice-srt.py
```

### Con archivos personalizados en ingles
```bash
python3 clon-voice-srt.py \
  --subtitles assets/subtitles/subtitles_video_en.srt \
  --voice assets/audio/voice-reference-en.wav \
  --output output
```

#### Predeterminado
```bash
python3 clon-voice-srt.py \
  --subtitles assets/subtitles/subtitles_video.en.srt \
  --voice assets/audio/voice-reference.wav \
  --cfg-weight 0 \
  --output output.en
```

### Modo multilingüe en ingles
```bash
python3 clon-voice-srt.py \
  --model multilingual \
  --language-id en \
  --subtitles assets/subtitles/subtitles_video_en.srt \
  --output output-en
```

### Francés con checkpoint v3
```bash
python3 clon-voice-srt.py \
  --model multilingual \
  --language-id fr \
  --multilingual-t3-model v3 \
  --subtitles assets/subtitles/subtitles_video_en.srt 
```

### Control de acento y expresividad
```bash
python3 clon-voice-srt.py \
  --model multilingual \
  --language-id en \
  --accent-strength 0.3 \
  --exaggeration 0.7
```

### Más intentos para mejor timing
```bash
python3 clon-voice-srt.py \
  --attempts-per-segment 5 \
  --temperature 0.9
```

### Control de silencio personalizado
```bash
python3 clon-voice-srt.py \
  --keep-silence \
  --silence-threshold-ratio 0.03 \
  --trim-padding 0.1
```

### Configuración para voz dramática/expresiva
```bash
python3 clon-voice-srt.py \
  --model multilingual \
  --cfg-weight 0.3 \
  --exaggeration 0.8 \
  --temperature 0.9
```

## Formato de archivo SRT

El archivo SRT debe seguir el formato estándar:

```
1
00:00:00,040 --> 00:00:06,009
There's a guy who, in 2014, opened a laptop in a cafe in Thailand.

2
00:00:06,280 --> 00:00:08,960
No team, no investors, no office.

3
00:00:09,000 --> 00:00:12,150
And today it brings in almost 3 million dollars a year.
```

**Elementos requeridos:**
- Número de segmento
- Timestamps en formato `HH:MM:SS,mmm --> HH:MM:SS,mmm`
- Texto del subtítulo

## Estructura de directorios recomendada

```
proyecto/
├── clon-voice-srt.py
├── assets/
│   ├── subtitles/
│   │   ├── subtitles_video_en.srt
│   │   ├── subtitles_video_es.srt
│   │   └── subtitles_video_fr.srt
│   └── audio/
│       └── voice-reference.wav
└── output-srt/
    ├── segment_000_000.04-006.01.wav
    ├── segment_001_006.28-008.96.wav
    └── segments_manifest.json
```

## Archivos de salida

El script genera:

1. **Archivos de audio**: Un WAV por segmento con timing optimizado
   - Formato: `segment_XXX_inicio-fin.wav`
   - Duración ajustada al timing original del SRT

2. **Manifest detallado**: `segments_manifest.json` con métricas completas:
   - Duración original vs generada
   - Perfil de generación usado
   - Deltas de timing
   - Configuración aplicada

## Idiomas soportados

**Modelo Multilingual**: Arabic (ar) • Danish (da) • German (de) • Greek (el) • English (en) • Spanish (es) • Finnish (fi) • French (fr) • Hebrew (he) • Hindi (hi) • Italian (it) • Japanese (ja) • Korean (ko) • Malay (ms) • Dutch (nl) • Norwegian (no) • Polish (pl) • Portuguese (pt) • Russian (ru) • Swedish (sv) • Swahili (sw) • Turkish (tr) • Chinese (zh)

**Modelo Turbo**: Solo inglés (optimizado para velocidad)

## Consejos de optimización

### Para mejor timing:
- Aumentar `--attempts-per-segment` a 5-7
- Ajustar `--temperature` entre 0.7-1.0
- Usar `--trim-padding` menor (0.02-0.03)

### Para mejor calidad de voz:
- Usar voz de referencia de 5-15 segundos
- Audio limpio, sin ruido de fondo
- Coincidir idioma de referencia con `--language-id`

### Para control de acento:
- `--accent-strength` bajo (0.2-0.4): Sigue más el idioma seleccionado
- `--accent-strength` alto (0.6-0.8): Sigue más la voz de referencia

### Para voz dramática:
- `--exaggeration` alto (0.7-0.9)
- `--cfg-weight` bajo (0.2-0.4)
- `--temperature` alto (0.9-1.1)

## Requisitos del sistema

- Python 3.8+
- PyTorch con soporte CUDA/MPS (recomendado)
- 4GB+ VRAM para modelo multilingual
- 2GB+ VRAM para modelo turbo