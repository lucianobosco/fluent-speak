"""Canal entre procesos, para mirar una conversación mientras ocurre.

El simulador corre en su propio proceso, con los modelos y la GPU. La interfaz
corre en otro y no debe cargar nada. Así que hace falta un canal, y no vale ni
un fichero —tosco, y obliga a tocar disco para algo que es efímero— ni meter los
modelos en la página.

Redis hace de canal: el simulador empuja cada turno a una lista, la interfaz la
lee entera cada par de segundos. Sin servidor que escribir, sin ciclo de vida
que gestionar y sin exponer el socket de Docker a nadie.

Si Redis no está, todo esto se degrada a no hacer nada: el simulador sigue
funcionando por terminal y los tests no necesitan un servicio levantado.
"""

from __future__ import annotations

import json
import os
from typing import Any

# Cada conversación vive en su propio juego de claves, y hay un índice con
# todas para poder listarlas y borrarlas. Antes había una sola ranura y cada
# conversación pisaba a la anterior sin avisar.
INDICE = "fluent-speak:conversaciones"
ACTUAL = "fluent-speak:actual"
# Cola de encargos: la interfaz pide una conversación, el simulador la levanta.
# Así el botón de "Arrancar" no obliga a cargar un solo modelo en la página.
CLAVE_ENCARGOS = "fluent-speak:encargos"
CLAVE_PARAR = "fluent-speak:parar"
# Latido del simulador mientras trabaja. Caduca solo, y por eso sirve: si el
# proceso se muere o se reinicia a mitad de una charla, el latido se apaga y
# esa charla deja de contar como "en marcha". Sin esto quedaba "corriendo" para
# siempre y bloqueaba todas las siguientes.
CLAVE_LATIDO = "fluent-speak:latido"
LATIDO_S = 45

# Cuánto viven si nadie las borra. Un día: suficiente para volver a mirarlas
# mañana, poco como para que se acumulen sin control. Se pueden borrar a mano.
CADUCIDAD_S = 60 * 60 * 24

# Lo que como mucho se queda bloqueado `take_job` esperando un encargo
ESPERA_MAXIMA_S = 10

# De cuántos turnos se guarda el audio. El texto se conserva entero siempre;
# el audio son unos 60 KB por turno, así que una charla indefinida llenaría
# Redis sola. Los viejos ya se escucharon.
AUDIO_RECIENTE = 40


def _turnos(ident: str) -> str:
    return f"fluent-speak:conv:{ident}:turnos"


def _estado(ident: str) -> str:
    return f"fluent-speak:conv:{ident}:estado"


def host() -> str:
    return os.getenv("REDIS_HOST", "redis")


def _client() -> Any | None:
    """El cliente, o None si no se puede hablar con Redis.

    No es un error fatal que falte: el simulador tiene que poder correr por
    terminal en una máquina sin el servicio levantado.
    """
    try:
        import redis
    except ImportError:
        return None
    try:
        # El socket tiene que aguantar más que la espera bloqueante más larga
        # (`take_job`), o el propio cliente aborta antes con TimeoutError y
        # tumba al que esperaba.
        cliente = redis.Redis(
            host=host(),
            port=6379,
            decode_responses=True,
            socket_connect_timeout=2,
            socket_timeout=ESPERA_MAXIMA_S + 5,
        )
        cliente.ping()
        return cliente
    except Exception:  # noqa: BLE001 - sin canal se sigue trabajando igual
        return None


class Channel:
    """Publica y lee turnos. Si no hay Redis, se calla y no rompe nada."""

    def __init__(self, cliente: Any | None = None) -> None:
        self._cliente = cliente if cliente is not None else _client()

    @property
    def available(self) -> bool:
        return self._cliente is not None

    def _registrar(self, ident: str) -> None:
        """Mete la conversación en el índice una sola vez.

        Una encargada desde la interfaz se registra al encargarse y otra vez al
        arrancar; sin esto aparecería dos veces en la lista.
        """
        self._cliente.lrem(INDICE, 0, ident)
        self._cliente.lpush(INDICE, ident)
        self._cliente.expire(INDICE, CADUCIDAD_S)

    def start(self, meta: dict) -> str:
        """Abre una conversación nueva. No pisa las anteriores."""
        ident = meta.get("id") or _nuevo_id()
        if not self._cliente:
            return ident
        self._registrar(ident)
        self._cliente.set(ACTUAL, ident, ex=CADUCIDAD_S)
        self._cliente.set(
            _estado(ident),
            json.dumps({**meta, "id": ident, "estado": "corriendo"}),
            ex=CADUCIDAD_S,
        )
        return ident

    def _vive(self, ident: str) -> bool:
        """Si la conversación sigue en el índice, o sea si nadie la borró.

        Hay que preguntarlo antes de escribir: si se borra una conversación
        mientras el simulador todavía la está corriendo, el turno siguiente
        recrearía sus claves y quedaría un zombi fuera del índice, invisible en
        la lista y ocupando Redis igual.
        """
        return bool(self._cliente) and self._cliente.lpos(INDICE, ident) is not None

    def publish(self, turno: dict, ident: str | None = None) -> None:
        if not self._cliente:
            return
        ident = ident or self.current()
        if not ident or not self._vive(ident):
            return
        self._cliente.rpush(_turnos(ident), json.dumps(turno, ensure_ascii=False))
        self._cliente.expire(_turnos(ident), CADUCIDAD_S)
        self._olvidar_audio_viejo(ident)

    def _olvidar_audio_viejo(self, ident: str) -> None:
        """Le saca el audio a los turnos que ya quedaron atrás.

        Sin esto una conversación sin límite crece indefinidamente: el texto de
        un turno son unos cientos de bytes, su audio unos sesenta mil.
        """
        indice = self._cliente.llen(_turnos(ident)) - AUDIO_RECIENTE - 1
        if indice < 0:
            return
        crudo = self._cliente.lindex(_turnos(ident), indice)
        if not crudo:
            return
        viejo = json.loads(crudo)
        if not viejo.get("audio_b64"):
            return
        viejo["audio_b64"] = ""
        self._cliente.lset(_turnos(ident), indice, json.dumps(viejo, ensure_ascii=False))

    def finish(self, resumen: dict, ident: str | None = None) -> None:
        if not self._cliente:
            return
        ident = ident or self.current()
        if not ident or not self._vive(ident):
            return
        anterior = self.state(ident)
        self._cliente.set(
            _estado(ident),
            json.dumps({**anterior, **resumen, "id": ident, "estado": "terminada"}),
            ex=CADUCIDAD_S,
        )
        # La señal de parada muere con la conversación: si sobrevive, mata a la
        # siguiente en su primer turno
        self._cliente.delete(CLAVE_PARAR, CLAVE_LATIDO)

    def current(self) -> str | None:
        return self._cliente.get(ACTUAL) if self._cliente else None

    def conversations(self) -> list[dict]:
        """Todas las conversaciones vivas, de la más nueva a la más vieja."""
        if not self._cliente:
            return []
        sueltas = []
        for ident in self._cliente.lrange(INDICE, 0, -1):
            estado = self.state(ident)
            if not estado:
                # Caducó su contenido: se limpia del índice al pasar
                self._cliente.lrem(INDICE, 0, ident)
                continue
            sueltas.append({**estado, "id": ident, "turnos_dados": self.count(ident)})
        return sueltas

    def delete(self, ident: str) -> None:
        """Borra una conversación entera: sus turnos, su estado y su entrada.

        Si estaba corriendo se le pide que pare, además de quitarla del índice.
        Lo segundo basta para que no reviva —`_vive` lo comprueba antes de cada
        escritura— pero dejarla hablando sola para nadie sería tirar GPU.
        """
        if not self._cliente:
            return
        corriendo = self.running(ident)
        self._cliente.lrem(INDICE, 0, ident)
        self._cliente.delete(_turnos(ident), _estado(ident))
        if self.current() == ident:
            self._cliente.delete(ACTUAL)
        if corriendo:
            self.ask_stop()

    def sweep(self) -> int:
        """Barre claves de conversaciones que ya no están en el índice.

        Red de seguridad para lo que hubiera quedado suelto antes de que
        `_vive` existiera. Devuelve cuántas limpió.
        """
        if not self._cliente:
            return 0
        vivos = set(self._cliente.lrange(INDICE, 0, -1))
        sueltas = {k.split(":")[2] for k in self._cliente.scan_iter("fluent-speak:conv:*")} - vivos
        for ident in sueltas:
            self._cliente.delete(_turnos(ident), _estado(ident))
        return len(sueltas)

    def delete_all(self) -> None:
        for conversacion in self.conversations():
            self.delete(conversacion["id"])

    def turns(self, desde: int = 0, ident: str | None = None) -> list[dict]:
        """Los turnos publicados a partir del que se pida.

        Con `desde` la interfaz pide solo lo nuevo. Traerlos todos en cada
        refresco significaba mover el audio entero cada dos segundos, y con las
        voces que devuelven WAV eso son megas por sondeo.
        """
        ident = ident or self.current()
        if not self._cliente or not ident:
            return []
        return [json.loads(x) for x in self._cliente.lrange(_turnos(ident), desde, -1)]

    def count(self, ident: str | None = None) -> int:
        ident = ident or self.current()
        return self._cliente.llen(_turnos(ident)) if self._cliente and ident else 0

    def state(self, ident: str | None = None) -> dict:
        ident = ident or self.current()
        if not self._cliente or not ident:
            return {}
        crudo = self._cliente.get(_estado(ident))
        return json.loads(crudo) if crudo else {}

    def running(self, ident: str | None = None) -> bool:
        return self.state(ident).get("estado") == "corriendo"

    # ── Encargos ────────────────────────────────────────────────────

    def latir(self) -> None:
        """El simulador avisa que sigue vivo. Se llama en cada turno."""
        if self._cliente:
            self._cliente.set(CLAVE_LATIDO, "1", ex=LATIDO_S)

    def vivo(self) -> bool:
        """Si hay un simulador trabajando de verdad ahora mismo."""
        return bool(self._cliente and self._cliente.get(CLAVE_LATIDO))

    def busy(self) -> bool:
        """Si ya hay algo encargado o corriendo **de verdad**.

        Los encargos se atienden de a uno —comparten la GPU—, así que aceptar
        otro mientras hay uno en curso solo llena la cola. Y de paso hace
        inofensivo el doble clic: Streamlit puede reenviar el envío de un
        formulario cuando se pide una reejecución justo después.

        Una en "corriendo" **sin latido** no cuenta: es una que se quedó a
        medias porque el proceso se reinició, y dejarla bloquear el sistema es
        peor que ignorarla.
        """
        if self.pending():
            return True
        return self.vivo() and any(x.get("estado") == "corriendo" for x in self.conversations())

    def request(self, encargo: dict) -> bool:
        """Pide una conversación. La levanta el simulador, no la interfaz."""
        if not self._cliente or self.busy():
            return False
        self._cliente.delete(CLAVE_PARAR)
        # El identificador va PUESTO antes de encolar. Si no, el encargo viaja
        # sin id, el simulador se lo inventa al arrancar y quedan dos entradas:
        # la que registró la interfaz, encargada para siempre, y la que de
        # verdad corre. Eso es lo que se veía como conversaciones duplicadas.
        ident = encargo.setdefault("id", _nuevo_id())
        self._cliente.rpush(CLAVE_ENCARGOS, json.dumps(encargo, ensure_ascii=False))
        self._cliente.expire(CLAVE_ENCARGOS, CADUCIDAD_S)
        self._registrar(ident)
        self._cliente.set(ACTUAL, ident, ex=CADUCIDAD_S)
        self._cliente.set(
            _estado(ident),
            json.dumps({**encargo, "estado": "encargada"}),
            ex=CADUCIDAD_S,
        )
        return True

    def pending(self) -> bool:
        """Si hay un encargo esperando a que alguien lo levante."""
        return bool(self._cliente and self._cliente.llen(CLAVE_ENCARGOS))

    def take_job(self, timeout: int = ESPERA_MAXIMA_S) -> dict | None:
        """Espera un encargo. Lo usa el simulador, no la interfaz."""
        if not self._cliente:
            return None
        respuesta = self._cliente.blpop(CLAVE_ENCARGOS, timeout=timeout)
        return json.loads(respuesta[1]) if respuesta else None

    def ask_stop(self) -> None:
        if self._cliente:
            self._cliente.set(CLAVE_PARAR, "1", ex=CADUCIDAD_S)

    def should_stop(self) -> bool:
        """Lo consulta el simulador entre turno y turno."""
        return bool(self._cliente and self._cliente.get(CLAVE_PARAR))

    def rescatar_colgadas(self) -> list[str]:
        """Cierra las que quedaron en marcha sin nadie corriéndolas.

        Se llama al arrancar el simulador: si el proceso murió a mitad de una
        charla, esa charla se quedó en "corriendo" y bloquea las nuevas.
        """
        if not self._cliente or self.vivo():
            return []
        rescatadas = []
        for conversacion in self.conversations():
            if conversacion.get("estado") in ("corriendo", "encargada"):
                self.finish(
                    {"error": "se interrumpió: el simulador se reinició"}, conversacion["id"]
                )
                rescatadas.append(conversacion["id"])
        self._cliente.delete(CLAVE_PARAR)
        return rescatadas


def _nuevo_id() -> str:
    """Identificador legible y ordenable.

    Con los segundos solos no alcanza: encargar dos conversaciones seguidas
    desde la interfaz cae en el mismo segundo y las dos comparten id, con lo
    cual una pisa a la otra. El sufijo aleatorio lo evita sin perder que el
    nombre se lea y se ordene por fecha.
    """
    from datetime import UTC, datetime
    from secrets import token_hex

    return datetime.now(UTC).strftime("%Y%m%d-%H%M%S") + "-" + token_hex(2)
