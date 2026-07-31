# fluent-speak

Asistente de programación por voz, en construcción. Ver [PLAN.md](PLAN.md) para
el diseño en módulos y el estado de cada uno.

Montadas tres: el **módulo 2, el transcriptor** (audio a texto), el **módulo 3, la
voz** (texto a audio) y el **módulo 4, el cerebro** (texto a texto, con memoria).
Ninguno toca hardware y ninguno sabe que los otros existen. Falta el módulo 1, el
grabador.

## Empezar

Todo corre en Docker. No hace falta instalar Python ni modelos en el host.

```bash
make            # lista lo que se puede hacer
make data       # descarga las muestras de audio con su transcripción (~530 MB)
make bench        # mide los modelos de transcripción, uno a uno
make bench-voice  # mide los motores de voz
make bench-brain  # mide los modelos que razonan (descarga los de Ollama)
make up           # abre los benchmarks en http://localhost:8501
```

Para GPU hacen falta el driver de NVIDIA y `nvidia-container-toolkit`. Sin ellos,
quitá el bloque `deploy.resources` de `docker-compose.yml` y se mide solo en CPU.

## El módulo 2 por dentro

```
transcriber/
  audio.py         detección de formato, a mono 16 kHz, ganancia, nivel
  config.py        qué modelo, dónde y con qué precisión
  engine.py        faster-whisper detrás de un protocolo, para poder doblarlo
  models.py        Transcription y Segment
  diagnostics.py   tiempos, contadores y últimos intentos
  module.py        Transcriber: el módulo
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

## El módulo 3 por dentro

```
voice/
  config.py        motor, voz, velocidad
  engines.py       Piper, edge-tts y XTTS tras el mismo protocolo
  models.py        Speech, con el primer audio aparte del total
  diagnostics.py   contadores y esperas medias
  module.py        Voice: el módulo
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
una frase conocida, se transcribe de vuelta con el módulo 2 y se compara con el
original. Si el transcriptor no la entiende, una persona tampoco.

Lo que eso no dice es si suena natural. Para eso el benchmark deja una muestra
de cada motor y se escuchan en la interfaz.

## El módulo 4 por dentro

```
brain/
  config.py        motor, modelo y el prompt de sistema
  engines.py       Ollama por HTTP, tras un protocolo
  models.py        Message y Reply, con la primera frase aparte del total
  text.py          cortar en frases y comprobar que se pueda pronunciar
  diagnostics.py   contadores, mediana y peor caso
  module.py        Brain: el módulo
```

```python
from fluent_speak.brain import Brain, BrainConfig

cerebro = Brain(BrainConfig(model="qwen2.5:7b-instruct"))
respuesta = await cerebro.think("se me cayó el deploy")
print(respuesta.text, respuesta.first_sentence_s)

# o, para ir hablando mientras el modelo todavía escribe
async for frase in cerebro.think_aloud("contame algo"):
    await voz.say(frase)
```

Es la única con estado: se acuerda de lo que se dijo antes. El historial es
suyo, lo que permite tener dos cerebros distintos conversando sobre el mismo
motor.

Entrega **frases enteras**, no tokens sueltos, porque es lo que el módulo 3
necesita para empezar a sintetizar. Por eso el número que importa es
`first_sentence_s` y no el primer token: un modelo que suelta palabras durante
dos segundos todavía no dijo nada que se pueda pronunciar.

### Cómo se mide un cerebro

"Qué tan inteligente es" no tiene métrica. Tres cosas sí:

- **Cuándo se puede empezar a hablar**, mediana y peor caso.
- **Si la respuesta se puede pronunciar**: sin markdown, viñetas, bloques de
  código ni emojis, en castellano y en tres frases. Una respuesta correcta con
  viñetas es inservible dicha en voz alta.
- **Si sobrevive al viaje de vuelta**: se sintetiza con el módulo 3, se transcribe
  con el módulo 2 y se compara. Caza al que contesta con identificadores en código.

La entrada del banco no es texto limpio: son frases dichas por el módulo 3 y
transcritas por el módulo 2, con los errores que eso deja. Es lo que va a recibir.

El motor vive en un contenedor aparte (`ollama`) y se queda cargado entre
llamadas: cargar un modelo de 8B cuesta segundos, y pagarlos en cada turno haría
la conversación inservible.

## El simulador: dos agentes hablando solos

Dos cerebros (módulo 4) conversando **a través de los módulos 2 y 3**: lo que uno dice
se sintetiza en audio, se vuelve a transcribir, y lo que el otro recibe es la
transcripción — no el texto original. Por eso el error del transcriptor se acumula
a lo largo de la charla, y por eso cada turno muestra *lo que el otro oyó* cuando
no coincide con lo que se dijo.

```bash
make simulate APERTURA="se me cayó el deploy y no sé por dónde mirar" TURNOS=10
docker compose up -d            # o desde la web, en /simulador
```

La página no carga ningún modelo. Encarga la conversación por Redis y el servicio
`simulador` —que es quien tiene la GPU— la levanta y va publicando los turnos uno
a uno. Se puede parar a mitad, borrar, y arrancar otra sin reiniciar nada.

Tres cosas que hacen que la conversación no se degenere:

- **Perfiles con objetivos que chocan**, no caracteres distintos. Dos temperamentos
  convergen igual en veinte turnos; dos objetivos incompatibles, no.
- **Empujón cada N turnos**: un aviso invisible para que el que habla cambie de
  tercio. No le dice de qué hablar, solo que deje de dar vueltas.
- **Frase de cierre**: si un turno la contiene, la conversación termina ahí. Es lo
  que permite dejarla sin límite de turnos sin que sigan hablando después de haber
  decidido.

Medido sobre dos corridas de la misma apertura, añadir a la apertura la
instrucción de evitar el bucle de acuerdo bajó los turnos que empiezan asintiendo
del **58% al 21%**, y en la segunda mitad de la charla del **66% al 0%**.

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
