# Arquero: tiro con arco controlado con las manos
Práctica 3 de SIPC: interacción con un motor de física 2D (Pymunk) mediante reconocimiento de gestos (MediaPipe).

## Instalación y ejecución
```bash
pip install -r ../requirements.txt
python tiro_con_arco.py            # con webcam, a pantalla completa (F11 alterna; --ventana arranca en ventana)
python tiro_con_arco.py --mouse    # sin cámara: ratón = arco, rueda = inclinar,
                                   # mantener clic izq. = cargar, soltar = disparar
```
Usa `hand_landmarker.task` (el del campus). Si no está en la carpeta del script, se descarga la primera vez.

## Cómo se juega
Se juega como un arquero de verdad, con las dos manos:

| Mano / gesto | Acción |
|---|---|
| **Mano del arco** (la más adelantada, la más cercana a la cámara) | Su posición mueve el arco. Su inclinación (vector muñeca → nudillo del dedo corazón) cambia el ángulo de tiro: al inclinar la mano hacia atrás, el arco apunta más alto. |
| **Mano de la cuerda**: pinza cerca del arco | Coge la cuerda |
| Alejar esa mano hacia atrás (hacia ti o hacia un lado) | Tensa la cuerda: cuanto más se aleja, más potencia (barra verde → amarilla → roja) |
| Abrir un poco la pinza | Dispara la flecha |
| Solo una mano visible | Mantén la pinza con la mano del arco para cargar y ábrela para disparar |
| Pantalla final: mantener la pinza 2 s | Jugar otra vez sin teclado |
| R / D / F11 / ESC | Reiniciar / modo depuración / pantalla completa / salir |

**Seguridad del disparo:**
- Si se pierde de vista una mano mientras tensas, la tensión se congela; si no vuelve en 0,35 s, se cancela y **no se dispara**. La pinza conserva su estado durante la pérdida, así que volver con la pinza cerrada no cuenta como soltar.
- Para disparar, la mano tiene que seguir detectada con la pinza abierta. Basta con separar los dedos un poco respecto a lo más cerrada que estuvo esa pinza (0,18 más, nunca menos de 0,40), porque cada orientación de la mano da una medida distinta.
- La flecha sale con la tensión máxima de los últimos 0,4 s: al abrir la pinza la mano se mueve y la tensión medida baja justo antes del disparo.
- Para volver a coger la cuerda hay que ver antes la mano abierta.
- Si la cámara falla o MediaPipe se retrasa más de 0,4 s, el juego considera que no hay manos y lo avisa en rojo.

Los roles de las manos se asignan al principio por profundidad: el arco es la mano más cercana a la cámara (su palma se ve más grande) y, si están igual de cerca, la de más a la derecha. No importa si es la izquierda o la derecha, así que funciona igual para diestros y zurdos. Después cada rol tiene memoria: si una mano se pierde y reaparece en menos de 1,5 s, o si se cruzan, conserva su rol por cercanía a donde estaba. Para **cambiar el arco de mano**, sin tensar, adelanta la otra mano hacia la cámara y mantenla así 0,4 s. Mientras tensas, los roles no cambian.

**Medidas robustas al giro de la mano.** El tamaño de la palma se calcula comparando varios segmentos de la palma en la imagen con los mismos segmentos en 3D (`hand_world_landmarks`), así que solo cambia al acercar o alejar la mano, no al girarla. La pinza usa la menor entre la distancia pulgar–índice en 3D y la de la imagen.

Tienes 15 flechas. La puntuación es:
- **Diana:** de 2 a 10 puntos según el anillo donde se clave la flecha.
- **Péndulo:** 5 puntos.
- **Globo:** 3 puntos, o 10 si es dorado.

El viento cambia cada 3 tiros. Cada 30 puntos se sube de nivel: la diana empieza a subir y bajar, el viento es más fuerte, salen más globos dorados y la guía de puntería se acorta. Al hacer diana hay cámara lenta.

## Relación con los criterios de evaluación
| Criterio | Dónde está |
|---|---|
| **Posición + orientación de un elemento dinámico (7 pts)** | El arco (`Bow`) es un `pymunk.Body` dinámico con masa e inercia. La mano mueve un cuerpo cinemático de control, al que se le da velocidad y no posición, y el arco lo sigue mediante un `PivotJoint` (posición) y un `GearJoint` (ángulo) con fuerza limitada. La orientación sale de `HandTracker._measure` y se filtra y "desenrolla" en `HandInfo.update`. |
| **Colisiones de Pymunk (+2)** | `Game._register_collisions` registra `space.on_collision` para 4 pares:<br>• flecha–diana: se clava y puntúa según el punto de contacto (`arbiter.contact_point_set`).<br>• flecha–péndulo: se clava y le transmite el impulso, así que el péndulo se balancea.<br>• flecha–globo: el globo explota y `process_collision = False` deja que la flecha siga volando.<br>• flecha–suelo: se clava.<br>Solo se clava si choca con la punta y a suficiente velocidad (`_tip_first`); si no, rebota. Para clavarla se usan dos `PivotJoint`, creados fuera del callback, después de cada `step`. |
| **Complejidad (+2)** | • Interacción con dos manos y roles automáticos.<br>• Tensado proporcional a la distancia entre manos (lateral) o a cuánto se aleja la mano de la cámara (profundidad, por el tamaño aparente de la palma), normalizado para que no dependa de lo lejos que estés.<br>• Aerodinámica de la flecha: las plumas la orientan según su trayectoria.<br>• Viento.<br>• Péndulo con `PinJoint`.<br>• Globos con gravedad propia (`velocity_func`).<br>• Niveles, guía de trayectoria, cámara lenta, partículas y la cámara con el esqueleto de cada mano etiquetado dentro del juego. |

## Estructura del código (para repartir la explicación del vídeo)
El código está dividido en 5 bloques numerados en los comentarios:

1. **Reconocimiento de las manos**: `HandInfo`, `Controls` y `HandTracker`. Cubre el modo LIVE_STREAM con 2 manos, las medidas de cada mano (centro, ángulo, tamaño de la palma, pinza), la asignación de roles, el filtro exponencial, el desenrollado del ángulo y la histéresis de la pinza.
2. **Objetos físicos**: `Bow` (cuerpo dinámico más restricciones), `Arrow` (con `apply_aerodynamics`), `Board`, `Pendulum` y `Balloon`. Explica los tres tipos de cuerpo: dinámico, cinemático y estático.
3. **Colisiones y puntuación**: `_register_collisions`, los cuatro `_hit_*`, `_tip_first` y `_stick`. Explica por qué los cambios en el espacio se hacen después del `step` y no dentro del callback.
4. **Gestos → disparo y lógica**: `_update_drawing`, `_start_draw`, `_release`, `_fire`, `update` (niveles, viento, globos, subpasos, cámara lenta, fin de partida) y `trajectory_preview`.
5. **Renderizado y bucle principal**: `Renderer` y `main`.

Reparto sugerido para el vídeo. **Con 2 personas:** A explica los bloques 1 y 4, y B explica los bloques 2, 3 y 5. **Con 3 personas:** A explica 1, B explica 2 y 3, y C explica 4 y 5.

Guion para la demostración:
1. Mueve e inclina la mano del arco para que se vea que sigue la posición y el ángulo.
2. Coge la cuerda con la otra mano y tensa poco y mucho para enseñar la barra de potencia.
3. Dispara a la diana y luego al péndulo, que se balancea con las flechas clavadas.
4. Revienta un globo y enseña que la flecha sigue su vuelo.
5. Dispara contra el suelo para mostrar el rebote frente al clavado.
6. Si podéis, haced una diana para enseñar la cámara lenta.
7. Activa D para ver los datos de depuración.

## Rendimiento
La física avanza con el tiempo real de cada frame, en subpasos de 1/240 s como máximo. Si el juego baja de **15 FPS**, cada frame se limita a 1/15 s y la simulación se ralentiza un poco. Comprobad los FPS en el equipo con el que vayáis a grabar.
