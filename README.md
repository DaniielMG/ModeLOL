# Predicción del KDA de jugadores de League of Legends

Trabajo final de la asignatura Ciencia de Datos en Ingeniería (Máster SIANI, curso 2026/2027).

La idea es sencilla: intentar predecir lo bien o mal que le va a ir a un jugador en una partida clasificatoria de League of Legends, medido con su KDA, usando solo lo que se sabe antes de que empiece la partida o lo que ha pasado en los primeros 10 minutos. Todos los datos los he sacado directamente de la API oficial de Riot Games.

## De dónde sale la idea

Llevo más de una década jugando a League of Legends, y una de las cosas que más se miran al terminar una partida es el KDA de cada uno. Siempre me ha dado curiosidad saber cuánto de ese resultado se puede anticipar. ¿Un jugador de Oro con su campeón principal va a rendir mucho mejor que uno de Hierro? ¿Influye tanto el rol? ¿Si a los 10 minutos vas por delante en oro, ya está casi decidido cómo vas a acabar?

Para quien no conozca el juego: son partidas de 5 contra 5 que duran entre 20 y 40 minutos. Cada jugador elige un campeón y ocupa una posición (top, jungla, mid, tirador o soporte). En las clasificatorias, los jugadores están ordenados por rangos: Hierro, Bronce, Plata, Oro, Platino y así hacia arriba, y cada rango tiene cuatro divisiones (de la IV a la I).

## Qué quiero conseguir

El objetivo del trabajo es recorrer todo el proceso de un proyecto de ciencia de datos con un problema real y unos datos que he tenido que conseguir yo mismo, no un dataset ya preparado. En concreto:

- Montar un dataset propio de entre 10.000 y 15.000 filas, donde cada fila es un jugador en una partida.
- Ver cómo cambia el KDA según el rango, el rol y el campeón.
- Comparar varios modelos de regresión: una regresión lineal como punto de partida, Random Forest, Gradient Boosting y una red neuronal sencilla hecha con PyTorch.
- Comparar dos situaciones:
  - Predecir solo con lo que se sabe antes de la partida.
  - Predecir con eso más lo que ha pasado hasta el minuto 10.
- Averiguar qué variables pesan más y en qué rangos o roles se equivocan más los modelos.

Si funcionara bien, algo así podría servir, por ejemplo, para que un jugador compare su rendimiento con lo que cabría esperar para su rango y su campeón.

## La variable que predigo

El KDA se calcula así:

$$
\text{KDA} = \frac{\text{kills} + \text{assists}}{\max(\text{deaths},\ 1)}
$$

Uso `max(deaths, 1)` porque, si un jugador no muere en toda la partida, la división sería entre cero. Tengo en cuenta que el KDA suele estar muy sesgado: la mayoría de jugadores tienen valores bajos y unos pocos llegan a 15 o 20. En el análisis exploratorio veré si compensa transformarlo con `log(1 + KDA)`.

## Cómo he conseguido los datos

El profesor pidió que los datos se obtuvieran desde la fuente y no de Kaggle o similares, así que he usado la API de Riot (https://developer.riotgames.com/) con una clave de desarrollo personal. Estas son las condiciones de la recogida:

- Servidor EUW (plataforma `euw1` y región `europe`).
- Solo partidas clasificatorias en solitario (`RANKED_SOLO_5x5`, que en las partidas aparece como `queueId = 420`).
- Rangos de Hierro IV a Platino I. Nada por encima.
- Solo partidas de las dos semanas anteriores a la descarga, para que entren como mucho uno o dos parches del juego.
- 280 partidas por cada rango (Hierro, Bronce, Plata, Oro y Platino): unas 1.400 partidas y alrededor de 14.000 filas.

Estos son los endpoints que uso:

| Endpoint | Para qué lo uso |
|---|---|
| `league-v4 /entries/{cola}/{tier}/{división}` | Conseguir una lista de jugadores de cada rango y división |
| `match-v5 /matches/by-puuid/{puuid}/ids` | Ver las últimas partidas de cada uno de esos jugadores |
| `match-v5 /matches/{matchId}` | Descargar el detalle de una partida |
| `match-v5 /matches/{matchId}/timeline` | Ver cómo iba la partida minuto a minuto (solo me quedo hasta el minuto 10) |
| `league-v4 /entries/by-puuid/{puuid}` | Saber el rango real de los 10 jugadores de la partida |

La forma de elegir las partidas es esta. Primero descargo unos 205 jugadores de cada una de las 20 divisiones. A esos jugadores los llamo "semillas". Después, para cada rango, recorro sus semillas en orden aleatorio y descargo una partida reciente de cada una, hasta llegar a 280. Así todos los rangos tienen más o menos el mismo número de partidas.

Las partidas repetidas se descartan por su `matchId`. También descarto las de menos de 15 minutos, que casi siempre son remakes.

Un detalle importante: el emparejamiento mezcla jugadores de rangos parecidos, pero no idénticos. Por eso consulto el rango real de cada uno de los 10 participantes, y al construir el dataset quito a los que están por encima de Platino I.

La clave de desarrollo tiene límites: 20 peticiones por segundo y 100 cada dos minutos. Para no pasarme, el script espera 1,3 segundos entre petición y petición. Si aun así Riot devuelve un error 429, espera los segundos que indica la cabecera `Retry-After` y vuelve a intentarlo.

Como la recogida completa tarda unas seis horas y la clave caduca cada 24, el script va guardando todo en disco según lo descarga. Si se corta, basta con volver a lanzarlo y continúa donde se quedó.

## Qué variables uso y cuáles no (fuga de datos)

Este es probablemente el punto más delicado del trabajo. El KDA se calcula con las kills, muertes y asistencias del final de la partida. Si le diera al modelo esas mismas cifras, o cualquier otra cosa que solo se sabe al terminar, acertaría casi siempre, pero no estaría prediciendo nada. Es lo que se conoce como fuga de datos (*data leakage*).

Por eso me limito a información que existe antes de la partida o, como mucho, en el minuto 10:

| Variable | ¿La uso? | Por qué |
|---|---|---|
| Campeón, rol y lado del mapa (azul o rojo) | Sí, en los dos escenarios | Se conocen antes de empezar |
| Rango, división, LP, victorias y derrotas en la temporada | Sí, en los dos escenarios | Son historial del jugador, anterior a la partida (ver nota) |
| Parche | Sí, en los dos escenarios | Se conoce antes de empezar |
| Oro, experiencia, nivel y súbditos al minuto 10 | Solo en el escenario del minuto 10 | Ya han ocurrido en ese momento |
| Kills, muertes y asistencias al minuto 10 | Solo en el escenario del minuto 10 | Son legítimas en ese momento, pero se parecen mucho al objetivo; analizaré cuánto pesan |
| Kills, muertes y asistencias finales | No | Son literalmente la fórmula del KDA |
| Daño total, oro final, nivel final, súbditos finales | No | Solo se saben al final y van muy ligadas al KDA |
| Victoria o derrota | No | Es el resultado de la partida |
| Duración de la partida | No | Solo se sabe al terminar |
| Campos de `challenges` | No | Son estadísticas de final de partida (incluso traen un `kda` ya calculado) |

Nota: el rango lo consulto unos días después de cada partida, así que puede no coincidir exactamente con el que tenía el jugador al jugarla. Es una limitación que asumo, aunque en la práctica la diferencia debería ser pequeña.

Hay otro detalle importante: la separación entre entrenamiento y test la hago **por partida**, no por fila. Los 10 jugadores de una misma partida van siempre juntos al mismo conjunto. Si no fuese así, el modelo podría aprender de los compañeros y rivales de un jugador que luego aparece en el test, y los resultados saldrían mejores de lo que son en realidad.

## Cómo está planteado el trabajo

El proyecto avanza en cuatro scripts, cada uno usando el resultado del anterior:

1. **`01_recolectar.py`** descarga las partidas, los timelines y los rangos desde la API.
2. **`02_construir_dataset.py`**:
   - Crea una fila por jugador y partida.
   - Calcula el KDA y añade el rango real.
   - Filtra rangos y parches.
   - Sustituye los PUUID por un hash para anonimizarlos.
3. **`03_eda.ipynb`** es el análisis exploratorio: distribución del KDA, valores nulos, outliers, correlaciones y diferencias por rango, rol y campeón.
4. **`04_modelos.py`** se encarga del preprocesamiento, el entrenamiento y la evaluación.

En el preprocesamiento uso `Pipeline` y `ColumnTransformer` de scikit-learn:
- El campeón, el rol y el lado se codifican con *One-Hot Encoding*.
- El rango se codifica como variable ordinal (Hierro IV = 0, ..., Platino I = 19), porque tiene un orden natural.
- A las numéricas les relleno los nulos y las escalo.

Para evaluar los modelos me fijo en el MAE, el RMSE y el R², siempre con validación cruzada agrupada por partida. Además del resultado global, quiero ver qué variables pesan más y en qué rangos y roles se equivocan más los modelos.

## Organización de las carpetas

```
.
├── data/
│   ├── raw/            # Datos tal cual llegan de la API (no se suben a GitHub)
│   └── processed/      # Dataset final, ya anonimizado
├── scripts/            # Scripts de recolección, construcción del dataset y modelos
├── notebooks/          # Análisis exploratorio
├── outputs/            # Gráficos, tablas de resultados y logs
├── .env.example        # Plantilla para poner la clave de la API
├── requirements.txt    # Librerías y versiones exactas usadas
└── README.md
```

## Cómo ejecutarlo

Necesitas Python 3.10 o superior. Yo lo he desarrollado con la 3.11.

```powershell
# Crear y activar un entorno virtual
python -m venv .venv
.venv\Scripts\Activate.ps1          # en Windows
# source .venv/bin/activate         # en Linux o macOS

# Instalar las librerías
pip install -r requirements.txt

# Preparar la clave de la API
copy .env.example .env              # y pegar la clave después de RIOT_API_KEY=
```

La clave de desarrollo se saca gratis en https://developer.riotgames.com/ con una cuenta de Riot, y caduca cada 24 horas. El archivo `.env` está en el `.gitignore`, así que la clave no se sube nunca al repositorio ni aparece en el código.

Después, los pasos son estos:

```powershell
# 1. Recolección (unas 6 horas; se puede parar y reanudar)
python -u scripts\01_recolectar.py | Tee-Object -FilePath outputs\log_recoleccion.txt

# 2. Construir el dataset
python scripts\02_construir_dataset.py

# 3. Análisis exploratorio
jupyter notebook notebooks\03_eda.ipynb

# 4. Modelos y evaluación
python scripts\04_modelos.py
```

Si solo quieres reproducir los modelos, no necesitas clave: con el dataset de `data/processed/` puedes empezar directamente en el paso 3.

## Reproducibilidad

- He fijado la semilla aleatoria (42) en todo lo que tiene azar: la elección de jugadores, la separación entre entrenamiento y test y los propios modelos.
- Las versiones exactas de las librerías están fijadas en `requirements.txt`.
- La red neuronal la entreno en CPU para que dé los mismos resultados en cualquier ordenador.

Lo que no se puede repetir exactamente es la descarga. La API siempre devuelve las partidas más recientes, así que si alguien vuelve a ejecutar `01_recolectar.py` obtendrá partidas distintas. Por eso entrego también el dataset con el que he trabajado.

## Cómo va el proyecto

- [x] Estructura del proyecto y entorno
- [x] Script de recolección
- [x] Recolección completa (1.255 partidas válidas de EUW1, parche 16.23)
- [x] Construcción del dataset (11.829 filas anonimizadas en `data/processed/dataset_kda.csv`)
- [x] Análisis exploratorio (`notebooks/03_eda.ipynb`)
- [x] Preprocesamiento y modelos (`scripts/04_modelos.py`)
- [x] Evaluación y análisis de errores (`outputs/resultados_modelos.csv`)
- [ ] Memoria y presentación

## Resultados resumidos

| Escenario | Mejor modelo | MAE | RMSE | R² (Test) |
|---|---|---:|---:|---:|
| Antes de la partida | Gradient Boosting | 1,841 | 3,262 | -0,022 |
| Minuto 10 | Gradient Boosting | 1,604 | 2,903 | 0,191 |

Sin información de lo que ocurre dentro de la partida el KDA es prácticamente impredecible (`R² ≈ 0`). Con las estadísticas del minuto 10, Gradient Boosting explica alrededor del 19 % de la varianza (`R² = 0,191`, `0,197 ± 0,010` en validación cruzada de 5 pliegues).

Fecha de entrega: 10 de enero de 2027.

## Aspectos éticos y legales

Los datos se han obtenido con una clave de desarrollo personal, para un uso académico y sin ánimo de lucro, siguiendo las políticas de Riot Games (https://developer.riotgames.com/policies/general).

En el dataset final no aparece ningún nombre de jugador ni Riot ID. Los identificadores internos (PUUID) se sustituyen por un hash SHA-256, así que se puede saber si dos filas son del mismo jugador, pero no quién es. Los datos en bruto, que sí llevan los PUUID originales, no se publican.

*Este proyecto no está respaldado por Riot Games y no refleja la opinión de Riot Games ni de nadie que participe oficialmente en la producción o gestión de las propiedades de Riot Games. Riot Games y todas las propiedades asociadas son marcas comerciales o marcas registradas de Riot Games, Inc.*

## Librerías

| Librería | Para qué |
|---|---|
| `requests` | Hacer las peticiones a la API |
| `python-dotenv` | Leer la clave desde el archivo `.env` |
| `pandas` y `numpy` | Manejar los datos |
| `scikit-learn` | Preprocesamiento, modelos clásicos, validación y métricas |
| `torch` (PyTorch) | La red neuronal |
| `matplotlib` y `seaborn` | Los gráficos |
| `notebook` e `ipykernel` | Abrir el notebook del análisis exploratorio |

---

Autor: Daniel Medina González.
