# fluent-speak

Asistente de programación por voz, en construcción. Ver [PLAN.md](PLAN.md) para
el diseño en tres cajas y el estado de cada una.

Ahora mismo está montada la **caja 2, el transcriptor**: recibe audio y devuelve
texto, sin tocar hardware ni guardar estado de conversación.

## Empezar

Todo corre en Docker. No hace falta instalar Python ni modelos en el host.

```bash
make            # lista lo que se puede hacer
make data       # descarga las muestras de audio con su transcripción (~530 MB)
make bench      # mide todas las combinaciones, una a una
make up         # abre el benchmark en http://localhost:8501
```

Para GPU hacen falta el driver de NVIDIA y `nvidia-container-toolkit`. Sin ellos,
quitá el bloque `deploy.resources` de `docker-compose.yml` y se mide solo en CPU.

## La caja 2 por dentro

```
transcriber/
  audio.py         detección de formato, a mono 16 kHz, ganancia, nivel
  config.py        qué modelo, dónde y con qué precisión
  engine.py        faster-whisper detrás de un protocolo, para poder doblarlo
  models.py        Transcription y Segment
  diagnostics.py   tiempos, contadores y últimos intentos
  module.py        Transcriber: la caja
```

```python
from fluent_speak.transcriber import Transcriber, TranscriberConfig

t = Transcriber(TranscriberConfig(model="large-v3-turbo", device="cuda"))
r = await t.transcribe(open("frase.wav", "rb").read())

print(r.text, r.elapsed_s, r.speed_ratio)
print(t.diagnostics.summary())
```

Acepta ficheros ya codificados (WAV, MP3, Ogg, FLAC, WebM) y también PCM crudo
envuelto en `RawAudio(pcm, sample_rate, channels)`, porque quien graba no siempre
puede entregar 16 kHz mono: casi ningún dispositivo ALSA abre así.

El motor está detrás de un protocolo, así que los tests corren con un doble y
sin descargar nada.

## El benchmark

Sin transcripción de referencia no se mide fidelidad, solo se mira el resultado
a ojo. Las muestras salen de [OpenSLR SLR61](https://www.openslr.org/61/):
español rioplatense grabado por personas, con su texto exacto.

Se mide, para cada combinación de modelo, dispositivo y precisión:

| Métrica | Qué dice |
|---|---|
| WER | Error de transcripción: sustituciones, inserciones y borrados sobre las palabras reales |
| Veces tiempo real | Cuánto audio se procesa por segundo. Por debajo de 1 no sirve para conversar |
| Carga | Lo que tarda el modelo en estar listo. Se paga una vez por proceso |
| VRAM | Memoria de GPU ocupada |

Antes de comparar se normaliza: minúsculas, sin puntuación y sin tildes. Que
Whisper escriba «¿qué?» donde la referencia dice «que» no es un error de
transcripción para lo que nos interesa.

### La regla de decisión

Rápido pero impreciso no sirve, y no suele existir uno que gane en las dos cosas.
Así que:

1. Se descarta todo lo que supere el techo de WER (10% por defecto).
2. De lo que queda, gana el más rápido.
3. Si nadie baja del techo, no se elige: se dice.

```bash
make bench MAX_WER=0.10 SAMPLES=20
make winner MAX_WER=0.05      # rehace la elección sin volver a medir
```

Los resultados quedan en `data/benchmark.json`, con la transcripción de cada
muestra para poder ver *en qué* se equivocó cada modelo, no solo cuánto.

## Desarrollo

```bash
make test      # tests, sin modelos ni red
make lint      # estilo y formato
make fmt       # formatea
make shell     # una shell dentro del contenedor
```

Los tests no descargan nada ni necesitan GPU: el motor de transcripción se
sustituye por un doble y las medidas de audio se comprueban con señales
generadas.
