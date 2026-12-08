# Arco en primera persona

Tiro con arco en primera persona controlado con **dos manos**. La base es la versión inicial de este repo (commit `e52a246`, `archery_hands.py` en la raíz), rehecha con dos manos y un vuelo en 3D simulado con Pymunk.

## Ejecutar
```bash
pip install -r ../requirements.txt
python archery_hands.py            # pantalla completa (F11 alterna); --camera N para otra webcam
```
La primera vez se descarga `hand_landmarker.task` en esta carpeta.

## Controles
| Mano / gesto | Acción |
|---|---|
| **Mano del arco** (la más adelantada, la más cercana a la cámara): moverla | Apuntar: la mira sigue a la mano |
| Inclinar la palma del arco | Inclinar el arco: la flecha se desvía hacia ese lado. Cuenta desde la postura natural de la mano, con 12º de zona muerta |
| **Mano de la cuerda** (la otra): abrirla y después hacer pinza | Coger la cuerda |
| Llevarla hacia atrás, hacia ti (la palma se ve más pequeña) | Tensar: barra DRAW POWER. Potencia máxima cuando la palma se ve un 38 % más pequeña |
| Abrir un poco la pinza | Disparar, con la potencia máxima de los últimos 0,4 s |
| Adelantar la otra mano y mantenerla así 0,4 s (sin tensar) | Cambiar el arco de mano |
| R / F11 / Esc | Reiniciar / pantalla completa / salir |

**Roles de las manos.** Al principio se asignan por profundidad: el arco es la mano cuya palma se ve más grande y, si están igual de cerca, la izquierda del jugador. Después cada rol tiene memoria de 1,5 s, así que si una mano se pierde un momento o las manos se cruzan, conservan su rol por cercanía. Mientras tensas, los roles no cambian.

**Seguridad del disparo.** Si se pierde una mano mientras tensas, la tensión se congela; si no vuelve en 0,35 s, se cancela sin disparar. Para soltar hacen falta dos resultados seguidos con la pinza abierta: por encima de lo más cerrada que estuvo esa pinza más 0,18, y nunca por debajo de 0,40. Soltar con menos de un 10 % de potencia no dispara.

## Física (Pymunk)
El campo de tiro es 3D, en metros, y se dibuja en perspectiva desde los ojos del arquero (1,6 m de altura). Hay dos espacios de Pymunk:

- **Plano de la pantalla, sin gravedad: el arco (`Bow`).** Es un cuerpo dinámico. Su posición es el punto de mira y su ángulo es la inclinación. La mano mueve un cuerpo cinemático de control y el arco lo sigue con un `PivotJoint` y un `GearJoint` de fuerza limitada. El disparo usa la pose del cuerpo físico.
  En pantalla se ve como la **retícula**, que gira con la inclinación; la marca dorada indica la parte de arriba del arco. La inclinación cuenta desde la postura natural de la mano al aparecer, con una zona muerta de 12º. La mira y la inclinación pasan por un **filtro One Euro** (`OneEuroFilter`): con la mano quieta suaviza el temblor de MediaPipe y al moverla rápido apenas añade retraso.
- **Plano vertical del vuelo (profundidad × altura), con gravedad real de 9,8 m/s².** Aquí están la flecha, las dianas, el péndulo, los globos y el suelo. El desplazamiento lateral de la flecha es una velocidad constante que se integra aparte.

Las piezas del vuelo:
- **Flecha (`Arrow`):** cuerpo dinámico de 30 g. Su forma es un segmento de 75 cm con la punta en el origen del cuerpo, así que en cada subpaso de 1/240 s barre su recorrido y no atraviesa una diana sin tocarla. Las plumas la mantienen alineada con su velocidad (`align`). Sale a 14–38 m/s según la potencia, desde la flecha del arco hacia el punto de la mira situado a 10 m, como un visor calibrado a la distancia de la diana fija. Con poca potencia cae más: **el anillo rojo** muestra, mientras tensas, dónde llegaría a esa distancia.
- **Colisiones (`Range`):** `on_collision(..., begin=...)` para flecha–diana, flecha–globo y flecha–suelo. En el plano vertical, Pymunk detecta que la flecha cruza la cara. El callback calcula el punto exacto con `segment_query` y la posición lateral en ese instante, y decide si hay acierto y cuántos puntos da. Al acertar, la flecha se clava con dos `PivotJoint`, que se crean después del `step`, y en la diana queda una marca en el punto de impacto. Si falla, cae y **se clava en el suelo**.
- **Filtros de colisión:** los objetivos y el suelo solo chocan con las flechas, nunca entre sí.

Los objetivos son:

| Objetivo | Distancia | Puntos | Cómo funciona |
|---|---|---|---|
| Diana fija | 10 m | 10 / 5 / 2 | Cuerpo estático; radio 0,6 m |
| Péndulo | 16 m | ×2 | Cuerpo dinámico rígido (cuerda y diana) que gira en el punto de cuelgue con un `PivotJoint`, con rozamiento del aire; el impulso de la flecha lo balancea hacia el fondo |
| Diana móvil | 7 m | ×2 | Cuerpo cinemático que sube y baja; además se mueve de lado. Aparece a partir de 20 puntos y puede tapar a la diana fija |
| Globos | 6–14 m | 3 | Suben con su propio empuje (`velocity_func`) y se mecen de lado; explotan y la flecha sigue volando (`process_collision = False`) |


## Rendimiento
La cámara y MediaPipe van en hilos aparte (`HandThread`): uno solo lee la cámara y guarda el último fotograma, y otro pasa a MediaPipe siempre el más reciente. Así la cola de la cámara no se llena de fotogramas viejos (lo que daba un retraso enorme) y el juego se dibuja a 60 FPS. Con la Insta360 en este equipo llegan unos 30 resultados por segundo. Los gestos se evalúan una vez por cada resultado nuevo; entre resultados, la mira, la inclinación y la potencia se deslizan en cada fotograma. Si no llega ningún resultado en 0,4 s, no hay manos.

Probado sobre grabaciones reales: la resolución de la cámara (640×360 a 1920×1080), los umbrales de confianza de MediaPipe y recortar el centro de la imagen no cambian la detección (95–100 % de fotogramas con las dos manos). Lo que falla son manos borrosas por poca luz al moverlas rápido y manos que se tapan entre sí: **grabad con buena luz sobre las manos y con la mano de la cuerda a un lado de la cara**.

El tamaño de la palma y la pinza usan también los puntos 3D de MediaPipe (`hand_world_landmarks`), así que girar la mano no cuenta como alejarla ni abre la pinza. Para disparar basta con separar un poco los dedos respecto a lo más cerrada que estuvo la pinza.

La física avanza con el tiempo real de cada frame, en subpasos de 1/240 s como máximo. Si el juego baja de **15 FPS**, cada frame se limita a 1/15 s y la simulación se ralentiza un poco. Comprobad los FPS en el equipo con el que vayáis a grabar.
