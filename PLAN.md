# Plan

Dos cajas negras independientes, cada una con su configuración, su diagnóstico y
sus tests. Se unen después con un modelo de razonamiento; hasta entonces ninguna
sabe que la otra existe.

```
┌─ CAJA 1: grabador ──────────────┐     ┌─ CAJA 2: transcriptor ─┐
│  abre el micrófono              │     │                        │
│  detecta cuándo hablás          │ ──> │  audio  ──>  texto     │
│  corta cuando te callás         │     │                        │
│  descarta lo que no sea tu voz  │     │  sin estado            │
└─────────────────────────────────┘     └────────────────────────┘
        entrega frases de audio                sin hardware

                                        ┌─ CAJA 3: voz ──────────┐
                                        │  texto  ──>  audio     │
                                        └────────────────────────┘
```

## Por qué así

La caja 2 no toca hardware ni guarda estado, así que se prueba con ficheros: le
tirás cien WAV y comparás textos. Eso es lo que permite dejarla perfecta antes
de seguir.

Lo único específico de plataforma es abrir el micrófono, y vive dentro de la
caja 1. PortAudio ya cubre Linux, macOS y Windows con la misma API; hacen falta
implementaciones nativas solo si algún día molesta esa dependencia o la latencia.

Cortar por silencio no es específico de plataforma: es el mismo código sobre
buffers PCM en las tres. Va en la caja 1 porque decidir dónde empieza y termina
una frase es parte de grabar, no de transcribir.

La verificación de locutor también va en la caja 1: decide *qué* audio merece
pasar, no cómo se transcribe.

## Estado

- [x] Descartada la arquitectura anterior (6092 líneas)
- [x] **Caja 2 — transcriptor**
  - [x] Normalización de audio (formatos, mono, 16 kHz, nivel)
  - [x] Configuración propia
  - [x] Modelos de resultado
  - [x] Motor faster-whisper, detrás de un protocolo para poder doblarlo
  - [x] Diagnóstico: tiempos, contadores, últimos intentos
  - [x] 50 tests, sin hardware ni red
  - [x] Benchmark con WER sobre habla real, en Streamlit y dentro de Docker
  - [x] Configuración por defecto elegida midiendo (ver RESULTS.md)
- [ ] **Caja 1 — grabador**
  - [ ] Fuente de audio (PortAudio) y fuente desde fichero para tests
  - [ ] Corte por silencio
  - [ ] Verificación de locutor y enrolamiento
  - [ ] Diagnóstico: nivel, frases descartadas y por qué
- [x] **Caja 3 — voz**
  - [x] Tres motores tras el mismo protocolo: Piper, edge-tts y XTTS
  - [x] Diagnóstico, con el tiempo hasta el primer audio aparte del total
  - [x] Benchmark de inteligibilidad: sintetizar y transcribir de vuelta con la
        caja 2 para medir el WER contra el original
  - [x] Muestras de audio en la interfaz para juzgar la naturalidad a oído
  - [x] 16 tests, sin red ni GPU
  - [x] Configuración por defecto elegida midiendo (ver RESULTS.md)
  - [ ] Reproducción: vive fuera de la caja, es cosa de quien la use
- [ ] Unión con un modelo de razonamiento
- [ ] Envoltorio de red, si hace falta. HTTP y WebSocket antes que gRPC: los
      navegadores no hablan gRPC sin un proxy delante, y a escala de localhost
      la ventaja de rendimiento no se nota

## Decisiones tomadas

**Transporte**: se pospone. Con una API de Python limpia, envolverla en HTTP o
gRPC son cien líneas. Decidirlo antes sería atarnos sin necesidad.

**n8n**: no para el bucle de voz, que necesita vuelta en menos de un segundo con
audio en streaming. Pero si las cajas hablan HTTP, n8n las consume como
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
