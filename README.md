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