# Plan

Dos módulos independientes, cada uno con su configuración, su diagnóstico y
sus tests. Se unen después con un modelo de razonamiento; hasta entonces ninguna
sabe que la otra existe.

```
┌─ MÓDULO 1: grabador ──────────────┐     ┌─ MÓDULO 2: transcriptor ─┐
│  abre el micrófono              │     │                        │
│  detecta cuándo hablás          │ ──> │  audio  ──>  texto     │
│  corta cuando te callás         │     │                        │
│  descarta lo que no sea tu voz  │     │  sin estado            │
└─────────────────────────────────┘     └────────────────────────┘
        entrega frases de audio                sin hardware

                                        ┌─ MÓDULO 4: cerebro ──────┐
                                        │  texto  ──>  texto     │
                                        │  con memoria propia    │
                                        └───────────┬────────────┘
                                                    v
                                        ┌─ MÓDULO 3: voz ──────────┐
                                        │  texto  ──>  audio     │
                                        └────────────────────────┘
```

## Por qué así

El módulo 2 no toca hardware ni guarda estado, así que se prueba con ficheros: le
tirás cien WAV y comparás textos. Eso es lo que permite dejarla perfecta antes
de seguir.

Lo único específico de plataforma es abrir el micrófono, y vive dentro de la
módulo 1. PortAudio ya cubre Linux, macOS y Windows con la misma API; hacen falta
implementaciones nativas solo si algún día molesta esa dependencia o la latencia.

Cortar por silencio no es específico de plataforma: es el mismo código sobre
buffers PCM en las tres. Va en el módulo 1 porque decidir dónde empieza y termina
una frase es parte de grabar, no de transcribir.

La verificación de locutor también va en el módulo 1: decide *qué* audio merece
pasar, no cómo se transcribe.

## Estado

- [x] Descartada la arquitectura anterior (6092 líneas)
- [x] **Módulo 2 — transcriptor**
  - [x] Normalización de audio (formatos, mono, 16 kHz, nivel)
  - [x] Configuración propia
  - [x] Modelos de resultado
  - [x] Motor faster-whisper, detrás de un protocolo para poder doblarlo
  - [x] Diagnóstico: tiempos, contadores, últimos intentos
  - [x] 50 tests, sin hardware ni red
  - [x] Benchmark con WER sobre habla real, en Streamlit y dentro de Docker
  - [x] Configuración por defecto elegida midiendo (ver RESULTS.md)
- [ ] **Módulo 1 — grabador**
  - [ ] Fuente de audio (PortAudio) y fuente desde fichero para tests
  - [ ] Corte por silencio
  - [ ] Verificación de locutor y enrolamiento
  - [ ] Diagnóstico: nivel, frases descartadas y por qué
- [x] **Módulo 3 — voz**
  - [x] Tres motores tras el mismo protocolo: Piper, edge-tts y XTTS
  - [x] Diagnóstico, con el tiempo hasta el primer audio aparte del total
  - [x] Benchmark de inteligibilidad: sintetizar y transcribir de vuelta con la
        módulo 2 para medir el WER contra el original, sobre todas las voces
        publicadas en es-AR, es-UY y es-ES
  - [x] Medida aparte de cuántos términos en inglés sobreviven: es la columna
        que separa unas voces de otras, no el WER general
  - [x] Dos muestras por voz en la interfaz —una con extranjerismos y una
        pregunta— para juzgar naturalidad y entonación a oído
  - [x] 16 tests, sin red ni GPU
  - [x] Configuración por defecto elegida midiendo (ver RESULTS.md)
  - [ ] Reproducción: vive fuera del módulo, es cosa de quien la use
- [x] **Módulo 4 — cerebro**
  - [x] Configuración propia, con el prompt de sistema dentro
  - [x] Motor Ollama por HTTP, detrás de un protocolo para poder doblarlo
  - [x] Entrega por frases enteras, no por tokens: es lo que el módulo 3 necesita
        para empezar a hablar antes de que el modelo termine
  - [x] Historial propio, recortado por los más viejos, con el prompt del
        sistema fuera del recorte
  - [x] Diagnóstico con la mediana y el peor caso hasta la primera frase
  - [x] 45 tests, sin GPU ni red
  - [x] Benchmark con entrada sucia de verdad —dicha por el módulo 3 y transcrita
        por el módulo 2— midiendo espera, disciplina de formato y decibilidad
  - [x] Configuración por defecto elegida midiendo (ver RESULTS.md)
- [ ] Simulador de dos actores: cada uno con su voz y su cerebro, hablándose por
      los módulos 2 y 3. No necesita el módulo 1 ni micrófono, así que se puede
      montar ya y sirve de banco de pruebas del bucle entero
- [ ] Unión con el módulo 1 para conversar de verdad
- [ ] Envoltorio de red, si hace falta. HTTP y WebSocket antes que gRPC: los
      navegadores no hablan gRPC sin un proxy delante, y a escala de localhost
      la ventaja de rendimiento no se nota

## Decisiones tomadas

**Transporte**: se pospone. Con una API de Python limpia, envolverla en HTTP o
gRPC son cien líneas. Decidirlo antes sería atarnos sin necesidad.

**n8n**: no para el bucle de voz, que necesita vuelta en menos de un segundo con
audio en streaming. Pero si los módulos hablan HTTP, n8n los consume como
cualquier otro cliente. No hay que elegir hoy.

## Lo que había que conservar

De la versión anterior se rescatan los detalles que costaron encontrarse, no el
código:

- El MP3 sin etiqueta ID3 empieza por el sincronismo de trama MPEG. Sin
  reconocerlo se trata como PCM y Whisper, sobre ruido, **inventa** muletillas
  ("Gracias.", "Y ya está.") en vez de callarse
- Casi ningún dispositivo ALSA abre a 16 kHz mono: hay que abrir en su formato
  nativo y convertir
- Los cascos bluetooth no existen como tarjeta ALSA, solo dentro de PulseAudio
- Defensas contra las alucinaciones: `vad_filter`, `condition_on_previous_text`
  en falso y `no_speech_threshold`
- La huella de voz depende del micrófono: cambiar de micro obliga a reenrolar
- En GPU, `large-v3-turbo` es más rápido que los modelos pequeños en CPU y
  además acierta. Medido: 0,3 s frente a 1,3 s de `small` en CPU
- El tiempo hasta el primer audio de edge-tts es tiempo de red, no una
  propiedad de la voz: la misma frase varía más entre repeticiones que entre
  voces distintas. No sirve para desempatar dentro de ese motor
- El `initial_prompt` del transcriptor le sopla el vocabulario, así que medir
  una voz con él puesto mide la tubería entera y no la voz. Una persona no
  lleva `initial_prompt`
- Los modelos con razonamiento (qwen3) tardan entre 4 y 7 s en empezar a
  contestar, y `"think": false` no lo apaga: solo deja de separar el monólogo
  interno del texto que se va a pronunciar
- Un `.load("config/...")` que no encuentra el fichero devuelve los valores por
  defecto sin decir nada. `config/` va montado en el contenedor por eso
