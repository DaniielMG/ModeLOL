"""
01_recolectar.py
Descarga partidas clasificatorias en solitario (EUW, Hierro a Platino) de la API de Riot.

Pasos:
  1. Jugadores "semilla" de cada tier y división (league-v4).
  2. Una partida reciente de cada semilla (match-v5): detalle + minuto 10 del timeline.
  3. Rango real de los 10 jugadores de cada partida (league-v4 por PUUID).

Todo se guarda en data/raw/ a medida que se descarga. Si el script se corta
(o caduca la clave), al volver a ejecutarlo continúa donde se quedó.
"""
import json
import os
import sys
import time

import pandas as pd
import requests
from dotenv import load_dotenv

# ------------------------------------------------------------------
# Configuración
# ------------------------------------------------------------------
load_dotenv()  # lee el archivo .env y carga RIOT_API_KEY como variable de entorno
API_KEY = os.getenv("RIOT_API_KEY")

URL_PLATAFORMA = "https://euw1.api.riotgames.com"  # league-v4 usa el servidor (EUW)
URL_REGION = "https://europe.api.riotgames.com"    # match-v5 usa la región (Europa)

TIERS = ["IRON", "BRONZE", "SILVER", "GOLD", "PLATINUM"]
DIVISIONES = ["IV", "III", "II", "I"]
COLA = "RANKED_SOLO_5x5"   # nombre de la cola en league-v4
ID_COLA = 420              # la misma cola, pero con su número en match-v5

PARTIDAS_POR_TIER = 280    # 5 tiers x 280 = 1400 partidas, unas 14.000 filas
DIAS_ATRAS = 14            # solo partidas de las últimas 2 semanas (1 o 2 parches)
DURACION_MINIMA = 15 * 60  # en segundos; más cortas suelen ser remakes
PAUSA = 1.3                # límite: 100 peticiones / 120 s = 1 cada 1,2 s (+ margen)
SEMILLA = 42               # semilla aleatoria para que todo sea reproducible

# Rutas (relativas a la carpeta del proyecto, esté donde esté el terminal)
RAIZ = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CARPETA_RAW = os.path.join(RAIZ, "data", "raw")
CARPETA_PARTIDAS = os.path.join(CARPETA_RAW, "partidas")
CARPETA_TIMELINES = os.path.join(CARPETA_RAW, "timelines")
FICHERO_SEMILLAS = os.path.join(CARPETA_RAW, "jugadores_semilla.csv")
FICHERO_PROCESADAS = os.path.join(CARPETA_RAW, "semillas_procesadas.csv")
FICHERO_RANGOS = os.path.join(CARPETA_RAW, "rangos_jugadores.csv")


# ------------------------------------------------------------------
# Funciones auxiliares
# ------------------------------------------------------------------
def pedir(url, params=None):
    """Hace un GET a la API de Riot. Devuelve el JSON, o None si no existe o falla."""
    for intento in range(5):
        time.sleep(PAUSA)  # pausa fija entre peticiones para no pasar del límite
        try:
            respuesta = requests.get(url, headers={"X-Riot-Token": API_KEY},
                                     params=params, timeout=15)
        except requests.exceptions.RequestException as error:
            print("  Error de conexión:", error, "-> reintento en 10 s")
            time.sleep(10)
            continue

        codigo = respuesta.status_code
        if codigo == 200:
            return respuesta.json()
        elif codigo == 429:
            # Nos hemos pasado del límite: Riot nos dice cuántos segundos esperar
            espera = int(respuesta.headers.get("Retry-After", 10))
            # Tipo de límite: "application"/"method" (nuestra clave) o "service" (Riot saturado)
            tipo = respuesta.headers.get("X-Rate-Limit-Type", "desconocido")
            print(f"  429 (demasiadas peticiones, límite '{tipo}') -> espero {espera} s")
            time.sleep(espera)
        elif codigo in (401, 403):
            print(f"Error {codigo}: la clave no es válida o ha caducado.")
            print("Genera una nueva en developer.riotgames.com, cámbiala en .env y vuelve a ejecutar.")
            sys.exit(1)
        elif codigo == 404:
            return None
        else:
            # 500, 503...: fallo temporal en los servidores de Riot
            print(f"  Error {codigo} -> reintento en 10 s")
            time.sleep(10)
    return None


def anadir_fila(ruta, fila):
    """Añade una fila al final de un CSV (si no existe, lo crea con cabecera)."""
    pd.DataFrame([fila]).to_csv(ruta, mode="a", header=not os.path.exists(ruta), index=False)


def guardar_json(ruta, datos):
    with open(ruta, "w", encoding="utf-8") as f:
        json.dump(datos, f)


def recortar_timeline(timeline):
    """El timeline completo ocupa ~1 MB por partida. Solo guardamos hasta el minuto 10."""
    frames = timeline["info"]["frames"]  # un frame por minuto: el índice 10 es el minuto 10
    tipos_utiles = ["CHAMPION_KILL", "ELITE_MONSTER_KILL", "BUILDING_KILL"]
    eventos = []
    for frame in frames[:11]:
        for evento in frame["events"]:
            if evento["type"] in tipos_utiles and evento["timestamp"] <= 10 * 60 * 1000:
                eventos.append(evento)
    return {
        "participantes": timeline["metadata"]["participants"],
        "frame_10": frames[10]["participantFrames"],
        "eventos_hasta_10": eventos,
    }


# ------------------------------------------------------------------
# Paso 1: jugadores semilla por tier y división
# ------------------------------------------------------------------
def obtener_semillas():
    if os.path.exists(FICHERO_SEMILLAS):
        print("Paso 1: las semillas ya estaban descargadas, las leo del disco.")
        return pd.read_csv(FICHERO_SEMILLAS)

    print("Paso 1: descargando jugadores semilla...")
    filas = []
    for tier in TIERS:
        for division in DIVISIONES:
            url = f"{URL_PLATAFORMA}/lol/league/v4/entries/{COLA}/{tier}/{division}"
            jugadores = pedir(url, params={"page": 1}) or []  # una página ~ 205 jugadores
            print(f"  {tier} {division}: {len(jugadores)} jugadores")
            for jugador in jugadores:
                filas.append({"puuid": jugador["puuid"], "tier": tier, "division": division})

    semillas = pd.DataFrame(filas).drop_duplicates("puuid")
    semillas.to_csv(FICHERO_SEMILLAS, index=False)
    return semillas


# ------------------------------------------------------------------
# Paso 2: una partida por semilla, hasta tener PARTIDAS_POR_TIER en cada tier
# ------------------------------------------------------------------
def descargar_una_partida(puuid, inicio, partidas_hechas):
    """Busca una partida reciente del jugador que aún no tengamos y la guarda.
    Devuelve su matchId, o None si no encuentra ninguna válida."""
    url = f"{URL_REGION}/lol/match/v5/matches/by-puuid/{puuid}/ids"
    ids = pedir(url, params={"queue": ID_COLA, "startTime": inicio, "count": 5}) or []

    for match_id in ids:
        if match_id in partidas_hechas:
            continue  # duplicado: ya la descargamos a través de otro jugador

        partida = pedir(f"{URL_REGION}/lol/match/v5/matches/{match_id}")
        if partida is None:
            continue
        info = partida["info"]
        if info["queueId"] != ID_COLA or info["gameDuration"] < DURACION_MINIMA:
            continue

        timeline = pedir(f"{URL_REGION}/lol/match/v5/matches/{match_id}/timeline")
        if timeline is None:
            continue

        guardar_json(os.path.join(CARPETA_PARTIDAS, match_id + ".json"), partida)
        guardar_json(os.path.join(CARPETA_TIMELINES, match_id + ".json"), recortar_timeline(timeline))
        return match_id

    return None


def descargar_partidas(semillas):
    # Leemos lo ya hecho en ejecuciones anteriores (para poder reanudar)
    if os.path.exists(FICHERO_PROCESADAS):
        procesadas = pd.read_csv(FICHERO_PROCESADAS)
    else:
        procesadas = pd.DataFrame(columns=["puuid", "tier", "match_id"])
    puuids_hechos = set(procesadas["puuid"])
    partidas_hechas = set(procesadas["match_id"].dropna())

    inicio = int(time.time()) - DIAS_ATRAS * 24 * 3600  # fecha en segundos (formato Unix)

    print(f"Paso 2: descargando {PARTIDAS_POR_TIER} partidas por tier "
          f"(~3 peticiones por partida, unos {len(TIERS) * PARTIDAS_POR_TIER * 3 * PAUSA / 60:.0f} min)")
    for tier in TIERS:
        conseguidas = procesadas.loc[procesadas["tier"] == tier, "match_id"].notna().sum()
        # Semillas del tier en orden aleatorio, así se mezclan las 4 divisiones
        semillas_tier = semillas[semillas["tier"] == tier].sample(frac=1, random_state=SEMILLA)

        for puuid in semillas_tier["puuid"]:
            if conseguidas >= PARTIDAS_POR_TIER:
                break
            if puuid in puuids_hechos:
                continue

            match_id = descargar_una_partida(puuid, inicio, partidas_hechas)
            anadir_fila(FICHERO_PROCESADAS, {"puuid": puuid, "tier": tier, "match_id": match_id})
            puuids_hechos.add(puuid)
            if match_id is not None:
                partidas_hechas.add(match_id)
                conseguidas += 1
                print(f"  {tier}: {conseguidas}/{PARTIDAS_POR_TIER}  ({match_id})")

        if conseguidas < PARTIDAS_POR_TIER:
            print(f"  AVISO: en {tier} solo hay {conseguidas} partidas (se acabaron las semillas).")


# ------------------------------------------------------------------
# Paso 3: rango real de los 10 jugadores de cada partida
# ------------------------------------------------------------------
def descargar_rangos():
    # Todos los PUUID que aparecen en las partidas descargadas
    puuids = set()
    for nombre in os.listdir(CARPETA_PARTIDAS):
        with open(os.path.join(CARPETA_PARTIDAS, nombre), encoding="utf-8") as f:
            partida = json.load(f)
        puuids.update(partida["metadata"]["participants"])

    hechos = set()
    if os.path.exists(FICHERO_RANGOS):
        hechos = set(pd.read_csv(FICHERO_RANGOS)["puuid"])
    pendientes = sorted(puuids - hechos)
    print(f"Paso 3: rango de {len(pendientes)} jugadores pendientes "
          f"(unos {len(pendientes) * PAUSA / 60:.0f} min)")

    for i, puuid in enumerate(pendientes, start=1):
        entradas = pedir(f"{URL_PLATAFORMA}/lol/league/v4/entries/by-puuid/{puuid}") or []
        # Valores vacíos por defecto (jugador sin rango en Solo/Duo)
        fila = {"puuid": puuid, "tier": None, "division": None, "lp": None,
                "victorias": None, "derrotas": None, "racha": None,
                "veterano": None, "nuevo_en_division": None}
        for entrada in entradas:
            if entrada["queueType"] == COLA:  # ignoramos Flex y otras colas
                fila["tier"] = entrada["tier"]
                fila["division"] = entrada["rank"]
                fila["lp"] = entrada["leaguePoints"]
                fila["victorias"] = entrada["wins"]
                fila["derrotas"] = entrada["losses"]
                fila["racha"] = entrada["hotStreak"]
                fila["veterano"] = entrada["veteran"]
                fila["nuevo_en_division"] = entrada["freshBlood"]
        anadir_fila(FICHERO_RANGOS, fila)

        if i % 100 == 0:
            print(f"  {i}/{len(pendientes)} jugadores")


# ------------------------------------------------------------------
# Resumen final
# ------------------------------------------------------------------
def mostrar_resumen():
    procesadas = pd.read_csv(FICHERO_PROCESADAS)
    print("\nPartidas descargadas por tier de la semilla:")
    print(procesadas.dropna(subset=["match_id"]).groupby("tier").size())

    rangos = pd.read_csv(FICHERO_RANGOS)
    print("\nJugadores por tier real (todos los participantes):")
    print(rangos["tier"].value_counts(dropna=False))


def main():
    if not API_KEY:
        print("No encuentro RIOT_API_KEY. Crea el archivo .env (mira .env.example).")
        sys.exit(1)
    os.makedirs(CARPETA_PARTIDAS, exist_ok=True)
    os.makedirs(CARPETA_TIMELINES, exist_ok=True)

    semillas = obtener_semillas()
    descargar_partidas(semillas)
    descargar_rangos()
    mostrar_resumen()


# Esto hace que main() solo se ejecute al lanzar el script directamente
if __name__ == "__main__":
    main()
