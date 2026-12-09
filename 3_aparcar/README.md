# Tilt Park: aparcar con las manos

Juego de aparcar un coche visto desde arriba, controlado con **dos manos**. La base es la versión inicial de este repo (commit `dcddebe`, `juego_aparcar.py` en la raíz).

## Ejecutar
```bash
pip install -r ../requirements.txt
python juego_aparcar.py               # webcam 0, pantalla completa (F11 alterna)
python juego_aparcar.py --camera 1    # otra webcam
python juego_aparcar.py --no-camera   # solo teclado (para desarrollo)
```
La primera vez se descarga `hand_landmarker.task` en esta carpeta.

## Controles
Al empezar, la mano de la izquierda de la imagen controla la velocidad y la de la derecha hace de volante. Después cada mano conserva su rol aunque cruce el centro.

| Mano / gesto / tecla | Acción |
|---|---|
| Las dos palmas quietas un momento, la de velocidad a media altura | Calibración |
| Mano de velocidad: subirla / bajarla | Avanzar / marcha atrás. En la banda dorada se frena |
| Mano del volante: girarla como un volante, con la muñeca quieta | Girar. El tope llega antes hacia fuera (12º) que hacia dentro (25º), porque la muñeca se dobla menos hacia fuera |
| Mantener la pinza 0,8 s (cualquier mano) | Con el coche aparcado: siguiente nivel. Con el coche frenado: intercambiar las manos (y recalibrar) |
| Tab o el botón "Swap hands" | Intercambiar las manos |
| C | Recalibrar |
| R / Enter | Repetir el nivel / pasar al siguiente |
| Flechas o WASD, espacio | Teclado (solo para desarrollo) |
| F11 / Esc | Pantalla completa / salir |

Seguridad: si una mano se pierde menos de 0,35 s, se conserva su último valor. Si tarda más, el coche frena o el volante se centra. El volante responde en cuanto la mano vuelve; la mano de velocidad tiene que pasar antes por la banda de freno para que el coche vuelva a moverse. Los errores de cámara se muestran en rojo en el panel.

## Niveles

Los niveles se cargan desde `levels.json`, en esta carpeta. Puedes añadir,
quitar o modificar niveles editando ese archivo, sin cambiar el código. Cada
nivel es un objeto con estos campos:

- `name`: nombre del nivel.
- `spawn`: posición y orientación inicial del coche, `[x, y, ángulo]`.
- `bay`: posición y orientación de la plaza, `[x, y, ángulo]`.
- `obstacles`: coches aparcados, cada uno como `[x, y, ángulo]`.
- `cones`: conos, cada uno como `[x, y]`. Es opcional y puede ser una lista
  vacía.

Las posiciones están en píxeles y los ángulos en radianes.

Para terminar el nivel, el coche tiene que estar entero dentro de la plaza, alineado con la flecha (±13º) y parado durante 0,7 s. Se cuentan los golpes contra las paredes y los coches aparcados, y los conos tocados.

## Flujo: cámara → controles → física
1. **`HandCamera`** (dos hilos): uno lee la webcam y guarda el último fotograma, y otro le pasa siempre el más reciente al `HandLandmarker` de MediaPipe en modo VIDEO. Así la cola de la cámara no acumula fotogramas viejos (eso retrasaba el control). `read_palm` calcula el centro, la altura, el ángulo muñeca→nudillos y la pinza de cada palma, y se publica un `Frame` con su timestamp.
2. **`Controls`:** roles con memoria (`_assign`), calibración, filtro exponencial, zonas muertas (`SPEED_DEAD`, `STEER_DEAD`), volante asimétrico, tolerancia a pérdidas y rearme de la mano de velocidad. Devuelve `drive` y `steer`, entre −1 y 1, y el gesto de la pinza (`pinch_gesture`).
3. **`ParkingLot.step`:**
   - el coche es un `pymunk.Body` dinámico;
   - se le fija la velocidad longitudinal y se amortigua la lateral (modelo arcade, no simula motor ni neumáticos);
   - la velocidad angular es `steer × velocidad / TURN_RADIUS`, así que parado no gira; con el acelerador pisado cuenta al menos `TURN_MIN_SPEED`, para que ir despacio no anule el volante;
   - Pymunk integra la posición y la orientación y resuelve los choques.
4. **Colisiones:**
   - coche–sólidos: `post_solve` cuenta los golpes fuertes;
   - coche–conos: `begin` marca el cono como tocado. Los conos son cuerpos dinámicos con rozamiento simulado en `velocity_func`.

## Nota sobre la rúbrica
La mano controla la **velocidad** y el **giro** del coche, no su posición y su ángulo directamente. Conviene preguntar al profesor si eso cuenta para los 7 puntos.
