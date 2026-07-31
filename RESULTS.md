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
