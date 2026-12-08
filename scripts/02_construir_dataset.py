"""
02_construir_dataset.py
Construye el dataset final anonimizado a partir de los JSON y rangos de data/raw/.

Cada fila representa un jugador en una partida.
Se incluyen únicamente variables seguras (sin fuga de datos):
  - Antes de la partida: campeón, rol, lado, rango (tier/división), LP, winrate, etc.
  - Minuto 10 (timeline): oro, experiencia, nivel, súbditos (CS), kills, deaths y assists.

Salida: data/processed/dataset_kda.csv
"""
import hashlib
import json
import os

import pandas as pd

# ------------------------------------------------------------------
# Configuración
# ------------------------------------------------------------------
TIERS_VALIDOS = ["IRON", "BRONZE", "SILVER", "GOLD", "PLATINUM"]
DIVISIONES_VALIDAS = ["IV", "III", "II", "I"]

# Mapa para convertir (tier, división) en un número ordinal de 0 (Hierro IV) a 19 (Platino I)
ORDEN_RANGO = {}
indice = 0
for tier in TIERS_VALIDOS:
    for division in DIVISIONES_VALIDAS:
        ORDEN_RANGO[(tier, division)] = indice
        indice += 1

RAIZ = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CARPETA_PARTIDAS = os.path.join(RAIZ, "data", "raw", "partidas")
CARPETA_TIMELINES = os.path.join(RAIZ, "data", "raw", "timelines")
FICHERO_RANGOS = os.path.join(RAIZ, "data", "raw", "rangos_jugadores.csv")
FICHERO_SALIDA = os.path.join(RAIZ, "data", "processed", "dataset_kda.csv")


def anonimizar_puuid(puuid):
    """Convierte el PUUID en un hash SHA-256 corto para no exponer IDs reales."""
    return hashlib.sha256(puuid.encode("utf-8")).hexdigest()[:16]


def contar_kda_minuto_10(timeline):
    """Cuenta kills, deaths y assists de cada participantId hasta el minuto 10."""
    conteo = {i: {"kills": 0, "deaths": 0, "assists": 0} for i in range(1, 11)}
    for evento in timeline["eventos_hasta_10"]:
        if evento["type"] != "CHAMPION_KILL":
            continue
        asesino = evento.get("killerId", 0)
        victima = evento.get("victimId", 0)
        asistentes = evento.get("assistingParticipantIds", [])

        if asesino in conteo:
            conteo[asesino]["kills"] += 1
        if victima in conteo:
            conteo[victima]["deaths"] += 1
        for a in asistentes:
            if a in conteo:
                conteo[a]["assists"] += 1
    return conteo


def construir_dataset():
    # Cargar la tabla de rangos reales en un diccionario por PUUID
    df_rangos = pd.read_csv(FICHERO_RANGOS).drop_duplicates("puuid")
    rangos_por_puuid = df_rangos.set_index("puuid").to_dict(orient="index")

    filas = []
    descartadas_region = 0
    descartadas_rango = 0

    archivos = sorted(os.listdir(CARPETA_PARTIDAS))
    print(f"Procesando {len(archivos)} partidas...")

    for nombre in archivos:
        if not nombre.endswith(".json"):
            continue
        match_id = nombre.replace(".json", "")

        # Filtrar solo partidas del servidor EUW1
        if not match_id.startswith("EUW1_"):
            descartadas_region += 1
            continue

        ruta_partida = os.path.join(CARPETA_PARTIDAS, nombre)
        ruta_timeline = os.path.join(CARPETA_TIMELINES, nombre)
        if not os.path.exists(ruta_timeline):
            continue

        with open(ruta_partida, encoding="utf-8") as f:
            partida = json.load(f)
        with open(ruta_timeline, encoding="utf-8") as f:
            timeline = json.load(f)

        info = partida["info"]
        # Versión corta del parche (ej. "16.23")
        parche = ".".join(info["gameVersion"].split(".")[:2])
        kda_10_por_id = contar_kda_minuto_10(timeline)
        frames_10 = timeline["frame_10"]

        # Guardar oro al minuto 10 por (teamId, rol) para calcular la diferencia con el rival de línea
        oro_por_equipo_rol = {}
        for p in info["participants"]:
            rol = p.get("teamPosition") or p.get("individualPosition") or "UNKNOWN"
            pid = str(p["participantId"])
            oro_por_equipo_rol[(p["teamId"], rol)] = frames_10[pid]["totalGold"]

        for p in info["participants"]:
            puuid = p["puuid"]
            info_rango = rangos_por_puuid.get(puuid)

            # Quedarnos solo con jugadores entre Hierro IV y Platino I
            if not info_rango or info_rango["tier"] not in TIERS_VALIDOS:
                descartadas_rango += 1
                continue

            tier = info_rango["tier"]
            division = info_rango["division"]
            rango_num = ORDEN_RANGO.get((tier, division))
            if rango_num is None:
                descartadas_rango += 1
                continue

            # Variable objetivo: KDA = (kills + assists) / max(deaths, 1)
            kda = (p["kills"] + p["assists"]) / max(p["deaths"], 1)

            # Estadísticas de temporada (antes de la partida)
            victorias = int(info_rango["victorias"])
            derrotas = int(info_rango["derrotas"])
            partidas_temp = victorias + derrotas
            winrate_temp = victorias / partidas_temp if partidas_temp > 0 else 0.5

            # Estadísticas al minuto 10
            pid = p["participantId"]
            f10 = frames_10[str(pid)]
            oro_10 = f10["totalGold"]
            xp_10 = f10["xp"]
            nivel_10 = f10["level"]
            cs_10 = f10["minionsKilled"] + f10["jungleMinionsKilled"]

            rol = p.get("teamPosition") or p.get("individualPosition") or "UNKNOWN"
            equipo_rival = 200 if p["teamId"] == 100 else 100
            oro_rival = oro_por_equipo_rol.get((equipo_rival, rol))
            dif_oro_10 = (oro_10 - oro_rival) if oro_rival is not None else 0

            k10 = kda_10_por_id[pid]["kills"]
            d10 = kda_10_por_id[pid]["deaths"]
            a10 = kda_10_por_id[pid]["assists"]
            kda_10 = (k10 + a10) / max(d10, 1)

            filas.append({
                # Identificadores y control (NO usar como predictoras)
                "match_id": match_id,
                "puuid_hash": anonimizar_puuid(puuid),
                "parche": parche,

                # Variable objetivo
                "kda": round(kda, 4),

                # Variables previas a la partida (Escenario A)
                "campeon": p["championName"],
                "rol": rol,
                "lado": "azul" if p["teamId"] == 100 else "rojo",
                "tier": tier,
                "division": division,
                "rango_num": rango_num,
                "lp": int(info_rango["lp"]),
                "partidas_temporada": partidas_temp,
                "winrate_temporada": round(winrate_temp, 4),
                "racha": int(bool(info_rango["racha"])),
                "veterano": int(bool(info_rango["veterano"])),
                "nuevo_en_division": int(bool(info_rango["nuevo_en_division"])),

                # Variables al minuto 10 (Escenario B)
                "oro_10": oro_10,
                "dif_oro_10": dif_oro_10,
                "xp_10": xp_10,
                "nivel_10": nivel_10,
                "cs_10": cs_10,
                "kills_10": k10,
                "deaths_10": d10,
                "assists_10": a10,
                "kda_10": round(kda_10, 4),
            })

    df = pd.DataFrame(filas)
    os.makedirs(os.path.dirname(FICHERO_SALIDA), exist_ok=True)
    df.to_csv(FICHERO_SALIDA, index=False)

    print("\n--- RESUMEN DEL DATASET ---")
    print(f"Guardado en: {FICHERO_SALIDA}")
    print(f"Total de filas: {len(df)} (partidas únicas: {df['match_id'].nunique()})")
    print(f"Partidas descartadas por no ser EUW1: {descartadas_region}")
    print(f"Filas descartadas por rango > Platino I o sin rango: {descartadas_rango}")
    print("\nDistribución por tier:")
    print(df["tier"].value_counts().reindex(TIERS_VALIDOS))
    print("\nDistribución por rol:")
    print(df["rol"].value_counts())
    print("\nParches:")
    print(df["parche"].value_counts())
    print("\nValores nulos por columna:")
    print(df.isna().sum()[df.isna().sum() > 0])


if __name__ == "__main__":
    construir_dataset()
