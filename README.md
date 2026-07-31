# fluent-speak

Asistente de programación por voz, en construcción. Ver [PLAN.md](PLAN.md) para
el diseño en tres cajas y el estado de cada una.

Montadas la **caja 2, el transcriptor** (audio a texto) y la **caja 3, la voz**
(texto a audio). Ninguna toca hardware ni guarda estado de conversación, y
ninguna sabe que la otra existe. Falta la caja 1, el grabador.

## Empezar

Todo corre en Docker. No hace falta instalar Python ni modelos en el host.

```bash
make            # lista lo que se puede hacer
make data       # descarga las muestras de audio con su transcripción (~530 MB)
make bench        # mide los modelos de transcripción, uno a uno
make bench-voice  # mide los motores de voz
make up           # abre los benchmarks en http://localhost:8501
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

## La caja 3 por dentro

```
voice/
  config.py        motor, voz, velocidad
  engines.py       Piper, edge-tts y XTTS tras el mismo protocolo
  models.py        Speech, con el primer audio aparte del total
  diagnostics.py   contadores y esperas medias
  module.py        Voice: la caja
```

```python
from fluent_speak.voice import Voice, VoiceConfig

v = Voice(VoiceConfig(engine="edge", voice="es-AR-TomasNeural"))
habla = await v.say("Hola, ¿cómo va?")

open("salida.mp3", "wb").write(habla.audio)
print(habla.first_chunk_s, habla.speed_ratio)
```

No reproduce: solo genera. Reproducir es cosa de quien la use.

`first_chunk_s` va aparte del total a propósito. Al conversar lo que se nota es
cuánto tardás en **empezar** a oír, no cuánto tarda el audio completo: edge-tts
entrega en trozos y se puede reproducir mientras sintetiza.

### Cómo se mide una voz

La calidad no tiene métrica objetiva, pero la inteligibilidad sí: se sintetiza
una frase conocida, se transcribe de vuelta con la caja 2 y se compara con el
original. Si el transcriptor no la entiende, una persona tampoco.

Lo que eso no dice es si suena natural. Para eso el benchmark deja una muestra
de cada motor y se escuchan en la interfaz.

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
