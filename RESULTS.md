# Resultados del benchmark

Medido el 2026-07-31 sobre 20 frases de español rioplatense con su
transcripción real ([OpenSLR SLR61](https://www.openslr.org/61/)), 95 segundos de
audio, en una RTX A5000 de 16 GB. Reproducible con `make bench`.

| Modelo | Dónde | Precisión | WER | Veces tiempo real | Carga | VRAM |
|---|---|---|---|---|---|---|
| `large-v3-turbo` | cuda | int8_float16 | **2.0%** | 19.1x | 2.0s | 1056 MB |
| `large-v3-turbo` | cuda | float16 | **2.0%** | 18.8x | 1.5s | 2080 MB |
| `medium` | cuda | float16 | **2.4%** | 18.0x | 1.3s | 1919 MB |
| `medium` | cuda | int8_float16 | **2.4%** | 18.0x | 1.7s | 894 MB |
| `large-v3` | cuda | float16 | **2.7%** | 12.2x | 2.3s | 3776 MB |
| `small` | cuda | float16 | **5.5%** | 29.2x | 0.5s | 640 MB |
| `small` | cpu | int8 | **5.5%** | 3.8x | 0.8s | — |
| `small` | cuda | int8_float16 | **6.2%** | 27.6x | 0.8s | 288 MB |
| `base` | cuda | float16 | **13.4%** | 34.5x | 0.3s | 224 MB |
| `base` | cpu | int8 | **13.4%** | 9.2x | 0.5s | — |
| `tiny` | cuda | float16 | **19.0%** | 33.5x | 3.1s | 298 MB |
| `tiny` | cpu | int8 | **19.3%** | 14.8x | 0.4s | — |

## Lo elegido

**`large-v3-turbo` en GPU con int8_float16**: 2,0% de error a 19x tiempo real y
1 GB de VRAM. Está en `config/transcriber.toml`.

No es lo que dictaba la regla. La regla —descartar por encima del 10% de WER y,
de lo que quede, el más rápido— elegía `small`, y se descartó a conciencia por
lo que sigue.

## Por qué la regla no bastaba

Al elegir «el más rápido de los que aciertan lo suficiente», el criterio de
velocidad deja de discriminar en cuanto todo va sobrado. Para una frase de tres
segundos:

| | WER | Tiempo de proceso |
|---|---|---|
| `small` | 5,5% | 0,10 s |
| `large-v3-turbo` | 2,0% | 0,16 s |

Seis centésimas de diferencia, imperceptibles en una conversación. A cambio,
`large-v3-turbo` comete **menos de la mitad de errores**. Con `int8_float16`
además ocupa 1 GB de VRAM en vez de 2, y sigue a 19x.

Cuando todo va sobrado de velocidad, «el más rápido» deja de discriminar y solo
paga precisión. Con un techo del 3% en vez del 10% (`make winner MAX_WER=0.03`)
la regla llega sola a la misma conclusión.

## Otras cosas que se ven en la tabla

**Los modelos pequeños no compensan.** `tiny` y `base` rondan el 19% y el 13% de
error: uno de cada seis palabras mal. En una conversación eso es inservible, y
solo ganan unos milisegundos.

**int8 apenas cuesta calidad y ahorra memoria.** `large-v3-turbo` da el mismo 2,0%
en float16 que en int8_float16, con la mitad de VRAM. Cuando la GPU esté
compartida con el modelo que razona, esa mitad importa.

**`large-v3` no mejora a `large-v3-turbo`.** Es más lento, ocupa casi el doble y
transcribe algo peor (2,7% contra 2,0%). Turbo lo domina en las tres columnas.

**La CPU es viable para lo pequeño.** `small` en CPU da el mismo 5,5% de error a
3,8x tiempo real: usable si no hay GPU, aunque una frase de tres segundos pase
de 0,1 s a 0,8 s.

---

# Resultados del benchmark de voz

Medido el 2026-07-31. **Todas** las voces publicadas en los tres locales de
acento cercano —es-AR, es-UY y es-ES— con los dos motores que las tienen. Nada
clonado. Ocho frases: cinco con vocabulario técnico y tres preguntas.
Sintetizadas y transcritas de vuelta con el módulo 2 (`large-v3-turbo`) para medir
inteligibilidad. Reproducible con `make bench-voice`.

| Motor | Voz | WER de vuelta | Inglés | Se le pierde | Primer audio | Veces tiempo real |
|---|---|---|---|---|---|---|
| `edge` | es-ES-AlvaroNeural | **0.0%** | **12/12** | — | 0.29s | 9.1x |
| `edge` | es-ES-ElviraNeural | **0.0%** | **12/12** | — | 0.29s | 9.5x |
| `edge` | es-ES-XimenaNeural | **1.2%** | 11/12 | deploy | 0.30s | 9.3x |
| `edge` | es-AR-TomasNeural | **1.4%** | 11/12 | tests | 0.31s | 9.1x |
| `edge` | es-UY-MateoNeural | **1.4%** | 11/12 | tests | 0.29s | 8.7x |
| `edge` | es-AR-ElenaNeural | **2.5%** | 11/12 | tests | 0.31s | 8.6x |
| `piper` | es_ES-sharvard-medium | **3.9%** | 10/12 | bucket, mergear | 0.10s | 28.1x |
| `edge` | es-UY-ValentinaNeural | **6.2%** | 9/12 | BigQuery, bucket, tests | 0.31s | 8.8x |
| `piper` | es_ES-carlfm-x_low | **6.6%** | 10/12 | Python, tests | 0.05s | 53.0x |
| `piper` | es_ES-davefx-medium | **7.7%** | 10/12 | bucket, tests | 0.09s | 29.1x |
| `piper` | es_ES-sharvard-medium#1 | **10.1%** | 8/12 | bucket, logs, mergear, tests | 0.09s | 31.2x |
| `piper` | es_AR-daniela-high | **10.4%** | 9/12 | bucket, pull request, ticket | 0.39s | 6.3x |
| `piper` | es_ES-mls_9972-low | **77.0%** | 6/12 | seis de los doce | 0.14s | 44.9x |

En edge-tts están las siete que existen en los tres locales, ni una más. En
Piper, la rioplatense Daniela —entrenada, no clonada— más las cuatro castellanas
publicadas: es todo lo que hay sin ponerse a entrenar.

Los números de Piper bailan entre ejecuciones hasta tres puntos, porque su
síntesis lleva ruido aleatorio dentro. Los de edge son estables. El orden entre
motores no cambia, pero no hay que leer las décimas de Piper como exactas.

## Las que pronuncian bien el inglés

Es la columna que decide, porque una conversación de programación está llena de
extranjerismos. Con el transcriptor configurado como se despliega, seis voces
recuperan 11 o 12 de los 12 términos: las dos castellanas de arriba enteros, y
Ximena, Tomás, Mateo y Elena todos menos uno.

Por debajo empieza la caída. **Valentina** pierde tres, y las de Piper entre dos
y seis: *bucket* no lo salva ninguna de las cinco.

## Ojo con este número: el transcriptor va con chuleta

Hay una trampa en la tabla de arriba y conviene tenerla presente, porque cambia
lo que significa.

`config/transcriber.toml` lleva un `initial_prompt` con el vocabulario del
dominio —*Python, bucket, BigQuery, backlog, pull request, deploy…*— que es
justo la lista de términos que mide la columna de inglés. O sea que al
transcriptor se le está diciendo de antemano qué palabras esperar.

Se ve midiendo lo mismo con el transcriptor sin cebar:

| Voz | Sin chuleta | Con chuleta |
|---|---|---|
| edge · es-AR-TomasNeural | 1.4% · 11/12 | 1.4% · 11/12 |
| edge · es-AR-ElenaNeural | 10.0% · 7/12 | 2.5% · 11/12 |
| piper · es_ES-sharvard-medium | 11.4% · 7/12 | 3.9% · 10/12 |

A Tomás no le cambia nada: pronuncia bien y no necesita ayuda. A Elena y a
sharvard les cambia todo, porque el prompt les rescata las palabras que dicen
mal. **El número con chuleta mide la tubería entera; el número sin chuleta mide
la voz.** Y el oído de una persona no lleva `initial_prompt`: si la voz dice
*Baki TV Keri*, quien escucha oye eso, por mucho que Whisper lo recupere.

Los dos números son ciertos y responden a preguntas distintas. Para elegir voz
manda el de sin chuleta.

## Lo elegido

**edge-tts con `es-AR-TomasNeural`**, en `config/voice.toml`. Es la única que
sale primera en las dos mediciones: 1,4% de WER y 11 de 12 términos con chuleta
y sin ella. No necesita que nadie le corrija la pronunciación.

**Sobre la regla del desempate.** La regla decía descartar por encima del 5% de
WER y, de lo que quede, la más rápida en empezar a sonar. Aplicada a la letra
sobre la tabla con chuleta elegiría **`piper · es_ES-sharvard-medium`**, que
empieza a sonar en 0,10 s contra los 0,31 s de edge y encima es local. No la
elijo por dos motivos, los dos comprobados arriba:

1. Solo entra por debajo del 5% gracias al `initial_prompt`. Sin él saca 11,4% y
   pierde cinco términos de doce. La velocidad es real; la inteligibilidad, no.
2. Es una voz masculina castellana. El acento no lo mide ninguna métrica, pero
   es la razón por la que se buscaban voces rioplatenses.

Si en algún momento pesa más cortar la red que el acento, sharvard es la
candidata y son dos líneas en el TOML. Entre las de edge el desempate por
velocidad no distingue nada: las siete empiezan a sonar entre 0,29 y 0,31 s,
que es tiempo de red y no una propiedad de la voz.

## El WER de vuelta, y qué no mide

La calidad de una voz no tiene métrica objetiva, pero la inteligibilidad sí: se
sintetiza una frase conocida, se transcribe con el módulo 2 y se compara. Si el
transcriptor no la entiende, una persona tampoco va a entenderla bien.

Lo que **no** mide es si suena natural, ni si levanta la entonación al preguntar.
Una voz puede leer una pregunta plana y sacar 0% igual. Por eso el benchmark
guarda dos muestras de cada voz —una frase con extranjerismos y una pregunta— y
la pestaña de voz las pone a la par para juzgarlas de oído.

## Piper: rapidísimo, y se le entiende peor

La apuesta era Piper: local, 60 MB, sin red. Empieza a sonar entre tres y seis
veces antes que edge —0,05 a 0,10 s— y eso es una ventaja de verdad.

Lo que no consigue es pronunciar el inglés. Ninguna de sus cinco voces recupera
*bucket*, y sin la chuleta del transcriptor ninguna baja del 8%. El patrón es
siempre el mismo:

| Dicho | Entendido |
|---|---|
| El **pull request** de ayer ya está **mergeado** | El **purre que esté** ayer ya está **enverdeado** |
| una lista por **comprensión** | una lista por **compensión** |

Son voces entrenadas solo en español, y las palabras inglesas las pronuncian
como si fueran españolas. Para hablar de tickets y sprints eso molesta, que es
exactamente lo que se va a hablar aquí.

**Daniela**, la rioplatense entrenada del sistema anterior, es de las peores del
grupo: 10,4% con chuleta y 15,1% sin ella. Es la única voz de Piper con el
acento correcto y no sirve por lo mismo que las demás.

`es_ES-mls_9972-low` es directamente inutilizable: 77%. Está entrenada sobre
audiolibros de dominio público con poco material, y se nota.

## Si algún día hace falta cortar la red

edge-tts sintetiza en servidores de Microsoft: hoy es la única parte del bucle
que sale a internet. El recambio local existe —XTTS clonando una referencia dio
un WER dentro del techo en barridos anteriores— pero cuesta cerca de 1 s hasta
el primer audio y 1,8 GB de VRAM que harán falta para el modelo que razone. Está
a tres líneas en el fichero de configuración.

---

# Resultados del benchmark del cerebro

Medido el 2026-07-31 sobre una RTX A5000 Laptop de 16 GB, con Ollama.
**Diecisiete modelos**, dieciséis turnos cada uno. Reproducible con
`make bench-brain`.

La entrada no es texto limpio: las dieciséis frases se dijeron con el módulo 3 y
se transcribieron con el módulo 2, y al modelo le llega lo que salió de ahí. Es lo
que va a recibir de verdad.

| Modelo | Primera frase | Peor caso | Disciplina | WER decible | Tokens/s | VRAM |
|---|---|---|---|---|---|---|
| `llama3.1:8b` ✅ | **0.75s** | 0.96s | **94%** | **0.4%** | 37 | 5027 MB |
| `phi4-mini` | **0.44s** | 0.67s | 88% ✗ | 1.1% | **68** | 2944 MB |
| `qwen2.5:7b-instruct` | **0.57s** | 0.83s | 94% | 5.5% ✗ | 36 | 4528 MB |
| `gemma3:4b` | **0.75s** | 1.04s | 88% ✗ | 0.3% | 38 | **2742 MB** |
| `aya-expanse:8b` | **0.75s** | 1.05s | 88% ✗ | 0.3% | 37 | 5436 MB |
| `gemma3:12b` | 1.09s ✗ | 1.51s | 69% ✗ | 0.6% | 21 | 7672 MB |
| `qwen3.5:0.8b` | 2.35s ✗ | 10.88s | 0% ✗ | — | 0 | 1057 MB |
| `qwen3.5:2b` | 3.59s ✗ | 3.78s | 0% ✗ | — | 0 | 2308 MB |
| `gemma4:e2b-it-qat` | 3.63s ✗ | 14.13s | 38% ✗ | 2.7% | 3 | 1573 MB |
| `qwen3:4b` | 4.41s ✗ | 5.04s | 0% ✗ | — | 0 | 3030 MB |
| `qwen3:8b` | 4.51s ✗ | 7.11s | 88% ✗ | 1.1% | 9 | 5319 MB |
| `jobautomation/OpenEuroLLM-Spanish` | 5.05s ✗ | 6.57s | 75% ✗ | 0.6% | 4 | 918 MB |
| `qwen3.5:4b` | 5.30s ✗ | 5.56s | 0% ✗ | — | 0 | 3054 MB |
| `gemma4:e4b-it-qat` | 5.81s ✗ | 6.43s | 25% ✗ | 2.5% | 2 | 2943 MB |
| `qwen3:14b` | 6.27s ✗ | 10.67s | 81% ✗ | 2.0% | 6 | 9199 MB |
| `qwen3.5:9b` | 8.11s ✗ | 8.73s | 0% ✗ | — | 0 | 5379 MB |
| `gemma4:12b-it-qat` | 10.90s ✗ | 12.31s | 12% ✗ | — | 0 | 7303 MB |

Fuera del barrido por tamaño, no por calidad: **qwen3.6** empieza en 27B (17 GB),
**qwen3-next** pesa 50 GB, **gemma4:31b** 20 GB y **mistral-small3.2** no publica
nada por debajo de 13 GB. Ninguno entra en 16 GB con el transcriptor al lado.

## Qué mide cada columna

**Primera frase**: cuándo se puede empezar a hablar. No el primer token — la
módulo 3 necesita una frase entera para sintetizar, así que un modelo que suelta
palabras sueltas durante dos segundos no ha empezado a contestar. Mediana, para
que un turno lento aislado no tiña el número, y peor caso al lado.

**Disciplina de formato**: qué proporción de respuestas se puede pronunciar tal
cual. Se cae por markdown, viñetas, bloques de código, emojis, irse al inglés o
pasarse de tres frases. Una respuesta correcta con viñetas es inservible dicha
en voz alta.

**WER decible**: la respuesta sintetizada con el módulo 3 y transcrita de vuelta
con el módulo 2. Caza al modelo que contesta con identificadores en código o URLs,
que se leen fatal aunque el contenido esté bien.

## Lo elegido

**`llama3.1:8b`**, en `config/brain.toml`. 0,75 s hasta la primera frase, 94% de
disciplina y 0,4% de WER de decibilidad. **El único de los diecisiete que pasa
los tres filtros.**

Y hay una razón más fuerte que esa, que sale de haber corrido el barrido cuatro
veces: **es el único que pasó los tres filtros en las cuatro pasadas**. Los demás
candidatos entraban y salían. Vale la pena mirarlo, porque explica por qué no
hay que fiarse del ganador de una sola ejecución:

| Modelo | Pasada 1 | Pasada 2 | Pasada 3 | Pasada 4 |
|---|---|---|---|---|
| `llama3.1:8b` | ✅ 100% / 0.8% | ✅ 100% / 0.0% | ✅ 100% / 1.0% | ✅ 94% / 0.4% |
| `qwen2.5:7b` | ✗ 88% | ✅ 100% / 3.3% | ✅ 94% / 4.1% | ✗ 5.5% de WER |
| `gemma3:4b` | ✅ 100% / 1.1% | ✗ 88% | ✅ 94% / 0.8% | ✗ 88% |

Los tres están rozando los umbrales, y el generador es aleatorio: con
`temperature 0.6` la misma pregunta da respuestas distintas, y una respuesta de
más de tres frases mueve la disciplina seis puntos de golpe. **La regla corta
justo donde está el ruido.** Con esa tabla delante, "el que aprueba siempre" es
mejor criterio que "el que aprobó hoy".

Los dos que valdría la pena mirar si algo cambia: **`phi4-mini`** es casi el
doble de rápido (0,44 s, 68 tokens por segundo) y ocupa 2,9 GB, pero se pasa de
largo demasiado seguido; y **`gemma3:4b`** ocupa la mitad de VRAM con un WER
excelente, y falla por lo mismo.

## Los modelos que razonan no sirven para hablar

Es el hallazgo más claro del barrido, y no es cosa de un modelo: **son ocho de
los diecisiete**, las familias qwen3, qwen3.5 y las variantes `qat` de gemma4.
Piensan antes de contestar y eso cuesta entre 2 y 11 segundos hasta la primera
frase. Contra los 0,75 s de llama, no hay comparación posible en una
conversación.

Peor todavía: **cinco de ellos devuelven la respuesta vacía**. Los cuatro
`qwen3.5` y `qwen3:4b` gastan el presupuesto entero de tokens razonando y no
llegan a decir nada. Cero de dieciséis. No es que contesten mal.

Y no se puede apagar desde la API. `"think": false` en Ollama 0.32 no desactiva
el razonamiento: lo que hace es dejar de separarlo, con lo cual el monólogo
interno del modelo aparece dentro de la respuesta —en inglés, además— y saldría
por el altavoz. Omitiendo el campo, al menos, Ollama lo manda a
`message.thinking` y la respuesta queda limpia; el retraso sigue estando.

## Los especializados en español no ganaron

Entraron dos al barrido por ser multilingües: **`aya-expanse:8b`**, entrenado
para eso, y **`jobautomation/OpenEuroLLM-Spanish`**, directamente para
castellano. Ninguno de los dos aporta nada aquí.

Aya empata con gemma3:4b en todo (0,75 s, 88%, 0,3%) y ocupa el doble de VRAM.
OpenEuroLLM-Spanish tarda 5,05 s en tener la primera frase y da 4 tokens por
segundo, lo cual lo descarta solo. Tiene sentido: el problema de este módulo no es
saber castellano —todos lo saben— sino contestar corto, rápido y sin markdown.

## Lo que se descartó por formato

`phi4-mini` es el más rápido de todos y se cae por disciplina. `gemma3:12b` baja
al 69%: el modelo grande de la familia obedece **peor** el formato que el chico,
que saca 88% siendo tres veces más liviano.

Vale la pena decir que **la disciplina es una proporción sobre dieciséis
turnos**, así que cada respuesta mal formada vale seis puntos. Empezó
midiéndose sobre ocho, donde valía doce, y ahí un mismo modelo se movía del 88%
al 100% entre dos pasadas seguidas. Con dieciséis el ruido baja, pero la
diferencia entre 88% y 94% sigue siendo una sola respuesta.

## Un fallo que invalidaba medidas anteriores

Montando esto salió que **`config/` no estaba ni copiado en la imagen ni montado
en el contenedor**. Todos los `.load("config/...")` de dentro caían en silencio
a los valores por defecto: el fichero no existía y la configuración devolvía
defectos sin quejarse.

El transcriptor tiene el mismo modelo por defecto que en el TOML, así que no se
notó, pero iba sin `initial_prompt` y en `float16` en vez de `int8_float16`. La
primera tabla de voz está medida así, sin la chuleta de vocabulario. Es lo que
explica la diferencia entre las dos columnas de la sección anterior.

Arreglado montando `./config:/app/config:ro` en el compose. Montado y no
copiado: tocar un TOML tiene que surtir efecto sin reconstruir la imagen.
