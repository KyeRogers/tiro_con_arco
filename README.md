# Práctica 3 SIPC: seis juegos

Control de una simulación física 2D (Pymunk) con gestos de la mano (MediaPipe). Cada versión está en su carpeta, con su propio README (controles, física y estructura del código).

```bash
pip install -r requirements.txt   # versiones probadas, Python 3.13
```

| Versión | Ejecutar | Manos |
|---|---|---|
| Arco en primera persona | `python 1_arco_primera_persona/archery_hands.py` (`--camera N`) | 2 |
| Arco a dos manos | `python 2_arco_dos_manos/tiro_con_arco.py` (sin cámara: `--mouse`; en ventana: `--ventana`) | 2 (también funciona con 1) |
| Aparcar | `python 3_aparcar/juego_aparcar.py` (`--camera N`; sin cámara: `--no-camera`) | 2 |
| Marioneta | `python 4_marioneta/marioneta.py` (`--camera N`; sin cámara: `--mouse`) | 1 |
| Camarero equilibrista | `python 5_camarero/camarero.py` (`--camera N`; sin cámara: `--mouse`) | 1 |
| Grúa de demolición | `python 6_grua/grua.py` (`--camera N`; sin cámara: `--mouse`) | 1 |

Todas arrancan a pantalla completa (F11 alterna). Cada script descarga `hand_landmarker.task` en su carpeta la primera vez; también se puede copiar el del campus.

Probadas con una webcam real (Insta360 Ace Pro en modo webcam, 640×360). Para grabar, conviene buena luz sobre las manos: casi todos los fallos de detección vienen de manos borrosas por poca luz o de una mano tapando a la otra.

En la raíz siguen las versiones iniciales (`archery_hands.py` y `juego_aparcar.py`); su README está a continuación.

---

# Tiro con arco

Juego de tiro con arco controlado con la mano detectada por la webcam.

## Requisitos

- Python 3.10, 3.11 o 3.12.
- Una webcam y permiso para que Python la use.
- Conexión a Internet la primera vez que se inicia, para descargar el modelo de detección de manos.

## Instalación y ejecución

Clona el repositorio y entra en su carpeta:

```bash
git clone https://github.com/KyeRogers/tiro_con_arco.git
cd tiro_con_arco
```

En Linux o macOS, crea el entorno e instala las dependencias una sola vez:

```bash
python3 -m venv .venv
./.venv/bin/python -m pip install -r requirements.txt
```

En Windows PowerShell:

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

Después, inicia el juego con este comando en Linux o macOS:

```bash
./.venv/bin/python archery_hands.py
```

En Windows, usa `\.venv\Scripts\python.exe archery_hands.py`. La primera ejecución descarga `hand_landmarker.task` en la carpeta del proyecto; las siguientes usan ese archivo local.

## Controles

- Abre la mano y luego junta el pulgar con el índice para agarrar la cuerda.
- Aleja la mano para tensar; mueve la mano para apuntar.
- Separa el pulgar y el índice para disparar.
- Pulsa `R` para reiniciar y `Esc` para salir.

## Solución de problemas

- **No se abre la cámara:** cierra otras aplicaciones que la estén usando y concede permiso de cámara a la terminal o a Python. En Linux, comprueba también que tu usuario tenga acceso al dispositivo `/dev/video0`.
- **No se descarga el modelo:** comprueba la conexión a Internet y vuelve a ejecutar el programa. También puedes descargar el modelo desde el enlace definido en `archery_hands.py` y guardarlo junto al script con el nombre `hand_landmarker.task`.
- **Falla la instalación de MediaPipe:** confirma que estás usando Python 3.10, 3.11 o 3.12 y que el entorno virtual está activado antes de instalar los requisitos.