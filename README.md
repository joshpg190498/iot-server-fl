# iot-server-fl — núcleo de aprendizaje federado (Sprint 1 · M0)

Nuevo submódulo Python de la plataforma, hermano de `iot-server-background`,
`iot-server-infra` y `iot-server-web-app`. Contiene el runtime de **aprendizaje
federado con Flower**. La contribución (agregación ponderada por telemetría de
hardware) se implementa como una estrategia intercambiable por configuración.

> El runtime FL es Python; **no** va dentro de `iot-server-background/modules/`
> (ese patrón es solo para los servicios Go). Es su propia imagen Docker.

## Objetivo del Sprint 1 (M0)

Cerrar una ronda **FedAvg** local end-to-end.

**Definition of Done:** `flwr run . local-sim` cierra 3 rondas, `central_acc` sube
ronda a ronda, y se genera `checkpoints/global_r{N}.tflite`.

En M0 **no** intervienen MQTT / Kafka / PostgreSQL: es simulación local pura. Esos
componentes entran en Sprint 2, cuando se conectan los SBCs reales.

## Estructura

```
iot-server-fl/
├── pyproject.toml            # uv + configuración de la Flower App y federaciones
├── Dockerfile                # imagen del runtime FL (Python + Flower + TF-CPU)
├── docker-compose.yml        # servicio de simulación (M0)
├── fl_edge/
│   ├── __init__.py
│   ├── task.py               # [paso 2] modelo Keras, datos, eval, export .tflite
│   ├── records.py            # [paso 3] ArrayRecord <-> ndarrays
│   ├── client_app.py         # [paso 3] ClientApp (entrenamiento local)
│   ├── server_app.py         # [paso 4] ServerApp (orquestación de rondas)
│   ├── strategy.py           # [paso 4] FedAvg + TelemetryWeighted (stub)
│   └── strategies/
│       ├── __init__.py
│       └── registry.py       # [paso 4] get_strategy(name, **cfg)
└── db/
    └── 002_fl_schema.sql     # [paso 5] esquema FL
```

## Pasos del Sprint 1

1. **Andamiaje + entorno + Docker** (hecho).
2. `task.py` — modelo, datos (Fashion-MNIST), eval centralizada, export `.tflite`.
3. `records.py` + `client_app.py` — cliente que entrena y reporta pesos + timestamps.
4. `server_app.py` + `strategy.py` + `strategies/registry.py` — cierra el DoD.
5. `db/002_fl_schema.sql` — esquema FL.

## Ejecución con Docker (recomendado, consistente con tu infra)

```bash
cd iot-server-fl
docker compose build          # construye la imagen (TF + Flower + Ray: tarda)
docker compose up             # ejecuta el command actual (validación de entorno)
```

A partir del paso 4, en `docker-compose.yml` se cambia el `command` por
`flwr run . local-sim --stream` para correr la simulación real.

## Ejecución en host (alternativa, con uv)

Requiere [uv](https://docs.astral.sh/uv/) y Python 3.10–3.12 (recomendado 3.11).

```bash
cd iot-server-fl
uv sync
uv run flwr --version
uv run python -c "import fl_edge, tensorflow as tf; print('fl_edge OK', tf.__version__)"
```

## Validación del paso 1

Aún NO corras la simulación completa (faltan los componentes, pasos 3–4). Valida
solo que el entorno construye y Flower está disponible:

```bash
docker compose build && docker compose up      # debe imprimir la versión de Flower
```

> Se usa la API nueva de Flower (basada en mensajes: `ServerApp`/`ClientApp`,
> `configure_train`/`aggregate_train`). Algunas firmas dependen de la versión
> instalada, así que comparte la versión de Flower que reporte el contenedor para
> afinar los pasos 3 y 4.

## Datasets de experimentación (Kaggle) — paso A3

Los datasets se descargan **una sola vez en el servidor** (zona IT) desde Kaggle, se
dividen por persona y se guardan en S3 (`fedsbc-datasets/<nombre>/<versión>/`). Los
dispositivos nunca acceden a Kaggle ni a S3: en cada corrida el servidor hace la
partición Dirichlet con la semilla de la corrida, sube un archivo por dispositivo
(`runs/<run_id>/<DEVICE>/train.npz`) y cada SBC descarga **solo el suyo** por la
pasarela de artefactos (mTLS, puerto 8443), verificando el sha256.

| Dataset | Kaggle | Modelo | División |
|---|---|---|---|
| `har` | [uciml/human-activity-recognition-with-smartphones](https://www.kaggle.com/datasets/uciml/human-activity-recognition-with-smartphones) | MLP 561→128→64→6 (~80 k parámetros) | test oficial (9 personas) intacto; 3 personas del train oficial como validación (semilla fija); 18 personas para entrenar |

Preparar (una vez, en cmd):

```cmd
docker compose -f docker-compose.deploy.yml exec superlink uv run python -m fl_edge.datasets.prepare har
```

Sin internet en el servidor: descarga el zip desde la página de Kaggle y pásalo con
`--source /app/data/archive.zip`. Si Kaggle pide autenticación, pasa el token solo en
ese comando (`docker compose ... exec -e KAGGLE_API_TOKEN=... superlink ...`), nunca en
el `.env`.

Ajustes de experimento (`--run-config`, nunca `.env`): `dirichlet-alpha` (0 = IID) y
`leave-one-out` (calidad de cada actualización en el conjunto de validación del
servidor: `LOO_DELTA_LOSS` / `LOO_DELTA_ACC` en `UPDATES_FL`).

## Campaña experimental (paso A5)

`experiments/campaign.yaml` define todas las corridas de la tesis (bloques, estrategias,
semillas, equipos y parámetros fijos). El programa las ejecuta en orden intercalado por
semilla, se puede retomar, exige siempre los mismos equipos y repite las corridas que
pierden un nodo (`invalid`).

```cmd
docker compose -f docker-compose.deploy.yml exec superlink uv run python -m fl_edge.campaign plan experiments/campaign.yaml
docker compose -f docker-compose.deploy.yml exec -d superlink uv run python -m fl_edge.campaign run experiments/campaign.yaml
docker compose -f docker-compose.deploy.yml exec superlink uv run python -m fl_edge.campaign status experiments/campaign.yaml
docker compose -f docker-compose.deploy.yml exec superlink uv run python -m fl_edge.campaign stop experiments/campaign.yaml
```

Log: `results/<campaña>/campaign.log`; log de cada corrida en `results/<campaña>/logs/`.
El bloque `dose` (dosis-respuesta) es manual: requiere el perfil `steps` en los equipos
de prueba y se lanza con `--block dose`.

**Por sesiones** (si el servidor no puede quedar encendido): `--hours` limita la sesión; no
lanza una corrida que no alcance a terminar y se detiene sola. El próximo `run` retoma donde
quedó. Si el servidor se apaga en medio de una corrida, esa corrida queda `invalid` al
siguiente arranque y se repite sin gastar intento.

```cmd
docker compose -f docker-compose.deploy.yml exec -d superlink uv run python -m fl_edge.campaign run experiments/campaign.yaml --hours 5
```

**Servidor en una laptop:** si el equipo se suspende, la máquina virtual de Docker también, y
la corrida en curso se pierde (queda `invalid` con la nota "servidor suspendido"; se repite
sin gastar uno de los `max_attempts`, hasta 5 veces). Mientras dure la campaña, en el host
(fuera de Docker, solo Python estándar):

```cmd
python scripts/keep_awake.py
```

No cambia la configuración de energía: es un pedido temporal al sistema operativo que se
retira al terminar el script, y el script termina solo cuando termina la campaña. En
Windows mantiene la pantalla encendida (con Modern Standby el equipo puede suspenderse al
apagarse la pantalla) y cerrar la tapa puede suspenderlo igual. En un servidor no hace falta.

## Análisis de la campaña (paso A6)

Figuras (PDF vectorial para LaTeX y PNG), tablas LaTeX/CSV y estadística de las corridas
completas, en `results/<campaña>/report/`. Se puede ejecutar en cualquier momento: con pocas
corridas dibuja lo que puede y lista lo pendiente en `README.md` del informe.

```cmd
docker compose -f docker-compose.deploy.yml exec superlink uv run --extra analysis python -m fl_edge.analysis experiments/campaign.yaml
```

Estadística pre-registrada (`claude/hipotesis-y-plan-v2.md`): pareada por semilla, Wilcoxon
exacto, correlación biserial de rangos e IC 95 % por bootstrap; una prueba confirmatoria
(propuesta vs FedAvg en precisión final) y el resto exploratorio con Holm.


## Registro de modelos (paso B1)

Postgres (`MODEL`, `MODEL_VERSION`) es el registro de la plataforma y S3 guarda los
archivos: `fedsbc-models/<modelo>/<versión>/model.tflite`, `model.keras` y `model.json`
(ficha del modelo: entrada y salida, etiquetas, dataset, linaje y métricas). MLflow guarda
el modelo junto a su corrida (`MLFLOW_RUN_ID`). Los dispositivos nunca acceden a S3:
descargan la versión asignada por la pasarela mTLS.

Ciclo de vida: `candidate` → `approved` → `published` → `archived`. Al registrarse, una
versión se aprueba sola si `test_accuracy ≥ REGISTRY_MIN_ACCURACY` y no empeora más de
`REGISTRY_MAX_DROP` frente a la publicada (`.env`). Publicar es siempre manual; como máximo
hay una versión publicada por modelo. Cada cambio queda en `MODEL_VERSION_EVENT`.

```cmd
docker compose -f docker-compose.deploy.yml exec superlink uv run python -m fl_edge.registry.models list
docker compose -f docker-compose.deploy.yml exec superlink uv run python -m fl_edge.registry.models register --model har-mlp --tflite checkpoints/global_r20.tflite --keras checkpoints/global_r20.keras --run-id <RUN_ID>
docker compose -f docker-compose.deploy.yml exec superlink uv run python -m fl_edge.registry.models show --model har-mlp --version 1
docker compose -f docker-compose.deploy.yml exec superlink uv run python -m fl_edge.registry.models publish --model har-mlp --version 1 --reason "..."
```

Al final de cada `flwr run` con `register-model=true`, el ServerApp registra el modelo
global con su linaje. Las corridas de la campaña usan `register-model=false`.
