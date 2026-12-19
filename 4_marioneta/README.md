# La marioneta

Teatro de marionetas controlado con **una mano**. La mano del jugador es la **cruceta** de madera de una marioneta, vista de lado en un pequeño escenario. De la cruceta cuelga con hilos un muñeco articulado de diez piezas, y hay que conseguir que haga cosas: chutar un balón, tocar una campana, guardar una llave en un cofre y mantener el equilibrio sobre una plataforma que se mueve.

## Ejecutar

```bash
pip install -r ../requirements.txt
python marioneta.py               # webcam 0, pantalla completa (F11 alterna)
python marioneta.py --camera 1    # otra webcam
python marioneta.py --ventana     # arrancar en ventana
python marioneta.py --mouse       # sin cámara: el ratón hace de mano
```

`hand_landmarker.task` tiene que estar en esta carpeta; si falta, se descarga la primera vez. Si la cámara no se abre, el juego arranca igualmente y lo avisa abajo.

## Controles

| Mano / gesto / tecla | Acción |
|---|---|
| Mover la palma | Mueve la cruceta por el escenario: el muñeco la sigue |
| Subir / bajar la mano | El muñeco salta / se agacha |
| Girar la mano (desde su postura natural) | Inclina la cruceta: sube un brazo y una pierna y baja los del otro lado |
| **Pinza** (pulgar + índice) | La acción del reto: patada en el 1, manotazo en el 2 y coger la llave en el 3 (al abrir los dedos la suelta). Para repetir un golpe hay que abrir la pinza |
| Adelantar la otra mano 0,5 s | Cambiar de mano |
| Pinza mantenida 0,8 s (barra de progreso) | En los menús: empezar, siguiente reto, jugar otra vez. Hay que abrir la mano antes de que cuente |
| Ratón (`--mouse`) | Posición = cruceta, rueda = inclinar, clic izquierdo mantenido = pinza |
| Enter / espacio | Igual que la pinza mantenida en los menús |
| R | Repetir el reto actual |
| D | Depuración (marca el cuerpo de control) |
| F11 / Esc | Pantalla completa / salir |

Al aparecer la mano, el juego mide su postura natural durante unas pocas muestras («Calibrando»): la inclinación cuenta desde ahí. Si la mano se pierde, la cruceta se queda donde estaba; un corte de menos de 0,35 s no suelta la pinza. Con dos manos en la imagen se usa la más grande (la más cercana a la cámara). Después se distingue la izquierda de la derecha (`palm_side`) y solo se acepta esa misma mano, cerca de la última posición y con un tamaño parecido (`same_hand`): si se pierde un momento, por ejemplo al pasar por delante de la cara, el juego espera en vez de saltar a otra.

## Retos

Cada reto da 1000 puntos si se supera antes de su tiempo de referencia (20, 25, 30 y 30 s). Después pierde 12 puntos por segundo y 100 por cada reintento (balón o llave que vuelven a su sitio), con un mínimo de 100. De 850 puntos en adelante son tres estrellas, y de 550, dos. La pantalla final muestra el tiempo, los puntos y las estrellas de cada reto y el total.

1. **¡Gol!** El balón espera sobre un soporte a la altura de la rodilla. Hay que colocar al muñeco detrás y hacer la pinza: la pierna de delante lanza el balón a la portería (`Puppet.strike`, un impulso en el pie en cada subpaso). Andando no se mueve el balón: solo lo toca una patada. Si el balón se queda parado fuera del soporte, vuelve a él (cuenta un reintento).
2. **La campana.** Una campana cuelga de un péndulo. Hay que golpearla con fuerza tres veces: se coloca al muñeco a su izquierda, a su altura, y cada pinza da un manotazo. Rozarla o empujarla despacio no cuenta.
3. **La llave.** Hay que coger la llave del estante con la pinza, llevarla hasta el cofre y abrir los dedos encima. Si cae al suelo fuera del cofre y se queda quieta, vuelve al estante (cuenta un reintento).
4. **Equilibrio.** Una plataforma con ruedas va y viene, cambiando de ritmo. Hay que subir al muñeco y mantenerlo de pie encima 6 s. Si un pie toca el suelo, el tiempo baja deprisa; si se sienta o se cae, baja despacio.

## Física (Pymunk)

Coordenadas en píxeles, con la y hacia abajo (como la pantalla) y gravedad de 900 px/s². La física avanza en subpasos de 1/240 s como máximo, y el `dt` real se limita a 1/15 s.

### Cuerpos
- **Cruceta:** cuerpo **dinámico** (barra de 200 px y masa 1). Su forma no choca con nada (`ShapeFilter` con máscara 0).
- **Cuerpo de control:** cinemático e invisible. Recibe la velocidad necesaria para llegar a la pose de la mano, con velocidad y aceleración limitadas.
- **Muñeco:** 10 cuerpos dinámicos: cabeza (círculo), torso (caja), dos brazos, dos antebrazos, dos muslos y dos piernas (segmentos). Cada pierna lleva el pie como segunda forma.
- **Escenario:** suelo y paredes como `Segment` estáticos con rozamiento.
- **Retos:** balón con soporte y portería (larguero y fondo estáticos), campana dinámica, estante, llave dinámica de tres formas, cofre estático y plataforma cinemática.

### Restricciones
- **Cruceta ← mano:** `PivotJoint` (posición) y `GearJoint` (ángulo) entre el cuerpo de control y la cruceta, los dos con `max_force` y `max_bias` limitados, como el arco del juego 2. La cruceta tiene inercia y nota el peso del muñeco. Además, el cuerpo de control limita su aceleración (`CROSS_MAX_ACCEL`) y frena a tiempo: el `PivotJoint` también iguala velocidades, y un tirón brusco de la mano lanzaba al muñeco por encima de la cruceta, como un péndulo.
- **Articulaciones:** `PivotJoint` en cuello, hombros, codos, caderas y rodillas, `RotaryLimitJoint` con límites anatómicos (la rodilla solo se dobla hacia atrás y el codo hacia delante) y `DampedRotarySpring` sin rigidez, que solo amortigua para que el muñeco no tiemble.
- **Hilos:** seis `SlideJoint` con longitud mínima 0 y máxima la del hilo en la pose de reposo: tiran pero no empujan, como un hilo de verdad. Van de la cruceta a la cabeza (centro), a la parte baja de la espalda, a las dos manos (extremos) y a las dos rodillas (puntos intermedios). Por eso, al inclinar la cruceta sube un lado y baja el otro.
- **Amortiguación:** cada pieza del muñeco tiene su propio integrador de velocidad (`velocity_func`), con resistencia del aire y una tendencia a igualar la velocidad horizontal de la cruceta. Es más fuerte en el tronco y la cabeza que en las extremidades, que quedan libres para chutar. Es lo que haría un titiritero para que el muñeco no se columpie.
- **Agarre:** al cerrar la pinza, la mano del muñeco más cercana a la llave (a menos de 45 px) la coge con un `PivotJoint` nuevo. Mientras se sujeta, la llave pasa al grupo del muñeco para no pelearse con el brazo; al abrir los dedos se quita la restricción. Estos cambios se hacen siempre **después** de `space.step`.
- **Campana:** `PivotJoint` a un punto fijo (péndulo), con un poco de amortiguación.

### Colisiones (`space.on_collision`)
- Las piezas del muñeco comparten **grupo** de `ShapeFilter`, así que no chocan entre sí. Sí chocan con el suelo, las paredes y los objetos.
- **Balón – sensor de la portería (`begin`):** gol, una sola vez.
- **Balón – muñeco (`post_solve`):** si el impulso supera un umbral, se dibuja la patada.
- **Campana – muñeco (`post_solve`):** suena solo si `arbiter.total_impulse` supera `BELL_IMPULSE`, con 0,35 s entre campanadas. Además tiembla y salen ondas de sonido.
- **Llave – sensor del cofre (`begin` / `separate`):** se lleva la cuenta de las formas de la llave que están dentro. El reto se supera con la llave dentro y suelta.
- **Llave – suelo (`begin` / `separate`):** para devolverla al estante si queda tirada.
- **Pie – plataforma y pie – suelo (`begin` / `separate`):** cuentan los contactos de cada pie para saber si está de pie en la plataforma.
- El soporte del balón solo choca con el balón (máscara sin la categoría del muñeco).

## Relación con la rúbrica

| Criterio | Cómo se cumple |
|---|---|
| Posición y orientación de un elemento dinámico con la mano (7) | La cruceta es un cuerpo dinámico. La posición de la palma da su posición, y la inclinación de la palma (relativa a la postura natural, con zona muerta, límites y filtro One Euro) da su ángulo, mediante `PivotJoint` + `GearJoint` de fuerza limitada |
| Sistema de colisiones (+2) | Manejadores de los tres tipos: `begin` en sensores (gol, cofre), `begin`/`separate` para contar contactos (pies, llave), `post_solve` con umbral de impulso (campana, patada) y filtros de grupo y categoría |
| Complejidad (+2) | Muñeco articulado de 10 cuerpos con 35 restricciones (27 en las articulaciones, 6 hilos y 2 de control), agarre con restricciones creadas y destruidas en tiempo real, 4 retos de dificultad creciente con puntuación, tolerancia a pérdidas de la mano y navegación por gestos |

## Estructura del código (para repartir la explicación del vídeo)

El fichero está dividido en bloques numerados. Un reparto posible para tres personas: **A** los bloques 0 y 1, **B** los bloques 2 y 3 y **C** los bloques 4, 5 y 6. Con dos personas: **A** los bloques 0, 1 y 2, y **B** los bloques 3 a 6.

0. **Configuración:** constantes de la mano, la cruceta, el muñeco, los retos, los tipos de colisión y los colores.
1. **Seguimiento de la mano:** `palm_sample` (centro, escala robusta al giro, inclinación y pinza 2D/3D), `OneEuroFilter`, `HandThread` (cámara y MediaPipe en dos hilos), `HandController` (elección de la mano, calibración de la inclinación, pinza con histéresis y suelta relativa, pérdidas breves), `MouseController` y `PinchHold` (pinza mantenida 0,8 s).
2. **Física del escenario y la marioneta:** suelo y paredes, `Crossbar` (control con `PivotJoint` y `GearJoint`) y `Puppet` (cuerpos, articulaciones, hilos y amortiguación).
3. **Retos:** `GoalLevel`, `BellLevel`, `KeyLevel` y `PlatformLevel`, cada uno con sus cuerpos y sus manejadores de colisión.
4. **Juego:** `Game` (estados título → reto → reto superado → final, subpasos de física, agarre con la pinza y puntuación) y `Effects`.
5. **Dibujo:** `Renderer` (telón, tablas, foco de luz, muñeco con cara, hilos, cruceta, objetos, marcador, miniatura de la webcam y menús).
6. **Bucle principal:** argumentos, apertura de la cámara y bucle con el `dt` real limitado.

## Guion para la demostración

1. Arrancar `python marioneta.py` con la cámara de frente y buena luz. Enseñar la mano y esperar a que acabe «Calibrando». En la pantalla de título, mover al muñeco: andar, saltar y agacharse subiendo y bajando la mano, y girar la mano para que levante un brazo y una pierna. Señalar la miniatura de la webcam con el esqueleto de la mano.
2. Hacer la pinza 0,8 s (se ve la barra) para empezar.
3. **Reto 1:** colocar al muñeco a la izquierda del balón y hacer la pinza. Si falla, el balón vuelve al soporte. Celebrar el gol.
4. **Reto 2:** acercarse a la campana, subir un poco la mano y hacer la pinza para dar manotazos. Enseñar que un roce no cuenta y un golpe fuerte sí (ondas y «¡DING!»).
5. **Reto 3:** girar la mano hacia la derecha para subir la mano de atrás del muñeco hasta la llave, hacer la pinza, llevarla sobre el cofre (brilla mientras se lleva) y abrir los dedos.
6. **Reto 4:** subir al muñeco a la plataforma y seguirla con la mano hasta llenar el contador.
7. Pantalla final con la tabla de puntos. Hacer la pinza para jugar otra vez.
8. Opcional: sacar la mano de la imagen para enseñar que la cruceta se queda quieta y el aviso de abajo, y meter una segunda mano para enseñar que el juego no salta a ella, salvo que se adelante 0,5 s.

## Parámetros para la primera prueba con cámara

| Constante | Qué ajusta |
|---|---|
| `HAND_BOX` | Ancho y alto, en fracción de la imagen, del recorrido de la mano; la zona de la mano es pequeña y se coloca donde el jugador la pone (recuadro verde de la miniatura), sin salirse de lo que la cámara ve bien (`HAND_VIEW`). Si cuesta llegar a los bordes, se estrecha |
| `CROSS_Y_RANGE` | Altura de la cruceta arriba (salto) y abajo (agachado) |
| `TILT_GAIN`, `TILT_DEADZONE`, `MAX_TILT` | Sensibilidad de la inclinación: con `TILT_GAIN = 1.4`, 34º de mano dan el tope de 42º |
| `CROSS_MAX_ACCEL`, `CROSS_MAX_SPEED` | Rapidez de la cruceta. Si se nota lenta, se sube la aceleración en x; si el muñeco se columpia, se baja |
| `CORE_FOLLOW`, `LIMB_FOLLOW`, `PUPPET_DAMPING`, `JOINT_DAMPING` | Cuánto se balancea el muñeco |
| `BELL_IMPULSE` | Fuerza del golpe que hace sonar la campana |
| `STAND_TORSO_HEIGHT` | Exigencia de «estar de pie» en el reto 4 |
| `GRAB_RADIUS` | Distancia a la que la mano del muñeco coge la llave |
| `PINCH_CLOSE`, `RELEASE_DELTA`, `RELEASE_FLOOR` | Pinza, igual que en los juegos 1 y 2 |
