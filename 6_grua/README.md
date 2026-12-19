# Grúa de demolición

Práctica 3 de Sistemas de Interacción Persona-Computador: controlar una simulación física 2D de **Pymunk** con gestos de la mano detectados con **MediaPipe**.

Vista lateral de una obra. La mano del jugador maneja la **pluma de una grúa telescópica**. Del extremo de la pluma cuelga una **cadena con una bola de demolición** que hay que balancear para derribar edificios de madera, ladrillo y hormigón sin dañar los edificios protegidos: un hospital, una guardería y la casa del vecino.

## Cómo ejecutarlo

Desde la carpeta del proyecto, con el entorno virtual (Python 3.13, pygame 2.6, pymunk 7.3, mediapipe 0.10.32, opencv):

```bash
.venv/bin/python 6_grua/grua.py               # webcam 0, pantalla completa
.venv/bin/python 6_grua/grua.py --camera 1    # otra webcam
.venv/bin/python 6_grua/grua.py --ventana     # en ventana (F11 alterna)
.venv/bin/python 6_grua/grua.py --mouse       # sin cámara, con el ratón
```

El modelo `hand_landmarker.task` tiene que estar junto a `grua.py`. Si falta, se descarga la primera vez.

Consejos para la cámara: buena luz, la palma mirando a la cámara y la mano a unos 50-70 cm. Al aparecer la mano, déjala quieta medio segundo en su postura natural: así se calibra la inclinación (en pantalla pone «Calibrando»).

## Controles

| Gesto o tecla | Acción |
|---|---|
| Mover la palma | Mueve la cabeza del mástil, es decir, la base de la pluma: izquierda/derecha y arriba/abajo |
| Inclinar la palma | Gira la pluma: dedos hacia la izquierda la suben y hacia la derecha la bajan. Cuenta desde la postura natural de la mano |
| Pinza (pulgar + índice) mantenida durante el juego | Cabrestante: recoge cadena y levanta la bola; al abrir, la cadena vuelve a su longitud |
| Pinza mantenida 0,8 s en un menú | Empezar, siguiente nivel, reintentar o volver al título (con barra de progreso) |
| Intro / espacio | Igual que la pinza del menú |
| R | Reintentar el nivel |
| D | Depuración: cuerpo de control, zona de la base, ángulos, cadena, valor de la pinza |
| F11 / ESC | Pantalla completa / salir |
| `--mouse` | Ratón = posición, rueda = ángulo de la pluma, clic izquierdo mantenido = pinza |

La pinza del juego y la del menú no chocan: en los menús el cabrestante no funciona. Al empezar un nivel, una pinza que ya venía cerrada no recoge cadena hasta abrirla. En los menús, la pinza solo cuenta si antes se ha visto la mano abierta, y tras cada uso hay que soltarla.

## Niveles

| Nivel | Edificios | Reto | Meta | Tiempo |
|---|---|---|---|---|
| 1. Torre de madera | Dos torres de madera ligera | Aprender a balancear la bola | 70 % | 90 s |
| 2. El hospital en medio | Dos torres de ladrillo con el hospital entre ellas | Pasar por encima del hospital recogiendo cadena y apuntar el balanceo | 70 % | 100 s |
| 3. Hormigón con viento | Bloque de hormigón; casa del vecino detrás | El hormigón solo se rompe con golpes fuertes; el viento empuja hacia el vecino | 60 % | 80 s |
| 4. Rascacielos y guardería | Torre alta de hormigón, ladrillo y madera, con la guardería delante | Pasar por encima de la guardería; el viento cambia de sentido | 75 % | 90 s |

**Puntuación:** 100 puntos por bloque derribado, 10 por segundo sobrante si se supera el nivel y −200 por cada daño a un edificio protegido.

**Estrellas:**
- una por superar el nivel;
- otra si no hay daños;
- otra si se cumple la meta antes del tiempo de referencia del nivel.

El nivel termina 3 s después de cumplir la meta, para que los derribos de esos segundos cuenten, al derribarlo todo o al acabarse el tiempo. La pantalla final resume los puntos y las estrellas de cada nivel.

## Pantalla

- **Consola** en la franja del suelo, por debajo de todo lo físico: nivel, tiempo, daños y total a la izquierda; mensaje de estado y barra de derribo con la meta en el centro; viento y cadena a la derecha. No tapa nunca la grúa, la bola ni los edificios.
- **Miniatura de la webcam** arriba a la derecha, con el esqueleto de la mano que manda en dorado. Si la bola o la cadena pasan por detrás, se vuelve casi transparente.
- **Paneles de menú** (título a la derecha, resultado y final en el centro): se vuelven más transparentes si la pluma, la cadena o la bola quedan detrás.

## Física

### Cuerpos

- **Pluma**: un cuerpo dinámico (segmento de 380 px con contrapeso: 310 px por delante del pivote; 6 de masa) que no choca con nada. Su base está en el origen local.
- **Límites de la grúa**: la base se mueve en x 140-640 e y 290-440, y la pluma entre −0,8 y +0,2 rad, así que la punta nunca sube de y = 68 (en el código, `highest_angle` lo garantiza aunque se cambien los límites: la punta no pasa de `TIP_TOP` = 60). Sin mano, la grúa empieza con la bola colgando a la vista a media altura (x ≈ 605, y ≈ 500).
- **Techo invisible**: un segmento estático en el borde superior (`CEILING_Y` = 12) en el que rebota la bola si se balancea muy alto, para que nunca salga de la pantalla. Por los lados la bola no puede salir: el alcance va de x ≈ 64 a 1220.
- **Cuerpo de control**: un cuerpo cinemático que recibe la pose pedida por la mano como **velocidad**, no como posición. La velocidad tiene tope (1000 px/s y 3 rad/s).
- **Cadena**: 6 eslabones dinámicos (círculos de 0,6 de masa) que no chocan, para que no se enganchen en los edificios.
- **Bola**: un círculo de 24 px y 10 de masa, con rozamiento.
- **Bloques**: cajas `Poly` dinámicas con masa = densidad × área y el rozamiento de su material.

| Material | Densidad | Impulso de rotura | Color |
|---|---|---|---|
| Madera | 0,0009 | 500 | marrón claro con vetas |
| Ladrillo | 0,0018 | 1300 | rojo con ventanas |
| Hormigón | 0,0035 | 3600 | gris con ventanas |

- **Edificios protegidos**: formas estáticas (cuerpo y tejado) con un tipo de colisión propio.
- **Suelo**: un segmento estático.

### Restricciones

- **`PivotJoint`** (fuerza máxima 3·10⁵, corrección máxima de 1500 px/s) entre el control y la base de la pluma, y **`GearJoint`** (par máximo 2·10⁸, 5 rad/s) para el ángulo. Es el mismo esquema que el arco del juego 2: la pluma tiene masa y nota el tirón de la bola, pero sigue a la mano sin teletransportarse. El par es alto porque una bola de 10 a 310 px del pivote pesa mucho. Con él, la pluma se desvía menos de 0,3° con movimientos rápidos de la mano.
- **`SlideJoint`(0, L) entre nodos consecutivos de la cadena**: punta de la pluma, 6 eslabones y gancho de la bola. Una cadena tira pero no empuja. Con `PinJoint` rígidos, al bajar la pluma con la bola apoyada en el suelo la cadena empujaba la bola contra el suelo y luchaba con la pluma hasta descontrolarla. Con `SlideJoint`, la cadena se afloja.
- **`SlideJoint` de seguridad** de la punta a la bola, con la longitud total de la cadena: aunque el solver no converja del todo, la cadena no se estira. En las pruebas, el estiramiento máximo es de 1-6 px sobre 230 con movimientos realistas.
- **Cabrestante**: cambia la longitud máxima de todos los `SlideJoint` a 220 px/s, entre 80 y 230 px.
- **Estabilidad**:
  - subpasos de 1/240 s como máximo y 30 iteraciones;
  - amortiguación propia de eslabones y bola en `velocity_func`;
  - tope de 1600 px/s para la bola y los eslabones, que evita latigazos si se sacude la mano;
  - bloques con 0,5 px de radio en las esquinas y el tamaño exacto, sin solaparse.

  Los edificios se quedan quietos si no se tocan: en 30 s se desplazan 0,000 px después de asentarse (0,17 px).

### Colisiones (`space.on_collision`)

| Tipos | Callback | Efecto |
|---|---|---|
| bola / bloque | `post_solve` | Si `arbiter.total_impulse` supera el umbral del material, el bloque se rompe. En el primer contacto fuerte salta polvo y tiembla la pantalla |
| bloque / bloque | `post_solve` | Los escombros pesados también rompen, con un umbral 1,6 veces mayor |
| bloque / suelo | `begin` | Un bloque objetivo que no empezó en el suelo y lo toca cuenta como **derribado**, una sola vez |
| bloque / suelo | `post_solve` | Una caída fuerte rompe el bloque |
| bola / protegido | `begin` | Daño colateral: −200 y destello rojo, como mucho uno por segundo por edificio |
| escombro / protegido | `begin` | Daño si el trozo llega a más de 80 px/s. Cada trozo daña cada edificio una vez, y un derrumbe cuenta como mucho un daño cada 0,6 s |

**Rotura:** los callbacks solo apuntan la rotura. Después de cada `space.step` el bloque se sustituye por 2 o 4 trozos que lo cubren exactamente, con la velocidad que tenía en cada punto y un pequeño empujón hacia fuera del impacto. Un trozo no se parte si su lado quedaría por debajo de 14 px (`MIN_FRAGMENT`), así que un bloque se rompe como mucho una vez: no hay cascadas infinitas. Los trozos recién creados no se rompen durante 0,25 s. Por seguridad, como mucho hay 160 trozos a la vez.

**Derribados:** un bloque cuenta como derribado si toca el suelo, se rompe o sale de la zona. Los de la planta baja, que ya tocan el suelo, cuentan si vuelcan más de 35° o se desplazan más que su ancho.

## Relación con la rúbrica

| Criterio | Cómo se cumple |
|---|---|
| Posición y orientación de un elemento dinámico con la mano (7 puntos) | La **pluma** es un cuerpo dinámico. La posición de la palma mueve su base y la inclinación de la palma su ángulo, a través de `PivotJoint` y `GearJoint`. La bola y la cadena reaccionan físicamente a ese movimiento |
| Sistema de colisiones de Pymunk (+2) | Cuatro tipos propios y cinco manejadores con `begin` y `post_solve`: rotura por impulso, derribo al tocar el suelo y daño a edificios protegidos. Los cambios en el espacio se hacen después del `step` |
| Complejidad (hasta +2) | Cadena de cuerpos con restricciones de longitud variable (cabrestante), rotura en trozos con tamaño mínimo, tres materiales, viento, cuatro niveles, estrellas y pantalla final. Seguimiento robusto: dos hilos, One Euro, calibración, memoria de identidad y pinza 2D/3D |
| Originalidad | Una grúa de demolición con péndulo: el jugador no golpea directamente, sino que **balancea** la bola, así que hay que dominar el ritmo del péndulo |

## Seguimiento de la mano

Se ha adaptado del juego 1 (`archery_hands.py`) y del juego 2:

- **`HandThread`**: un hilo lee la cámara y guarda el último fotograma, y otro pasa siempre el más reciente a MediaPipe. Así se evita el retraso de la cola de V4L2.
- **`palm_sample`**: centro de la palma; escala robusta al giro con los `hand_world_landmarks`; inclinación (vector muñeca → nudillo del corazón, en espejo); y pinza = mín(2D, 3D).
- **`HandControl`**:
  - Con dos manos manda la **más grande** (la más cercana a la cámara). Después solo se sigue a esa misma mano (izquierda o derecha), cerca de su última posición.
  - La inclinación cuenta desde la **mediana de los primeros 0,6 s** de la mano, con zona muerta de 4°. Los topes son distintos a cada lado, porque la muñeca se inclina menos hacia un lado.
  - Se aplica un filtro **One Euro** al recibir cada muestra y un deslizamiento en cada fotograma (60 FPS), porque MediaPipe da resultados a saltos.
  - Los cortes de menos de 0,35 s conservan la mano y su pinza. Si se pierde la mano, la grúa se queda donde estaba.
  - Pinza con histéresis y suelta relativa a su punto más cerrado (`RELEASE_DELTA`, `RELEASE_FLOOR`).
- **`PinchHold`**: pinza mantenida 0,8 s para los menús. Exige ver la mano abierta antes y no se corta por una muestra perdida.

## Estructura del código (para repartir la explicación)

El fichero `grua.py` está dividido en seis bloques numerados. Reparto propuesto para tres personas (con dos, la persona B se queda también el bloque 5 y la C, el 4 y el 6):

| Bloque | Contenido | Persona |
|---|---|---|
| 1. Configuración | Constantes de mano, grúa, rotura, puntuación y tipos de colisión. Clase `Material` y los tres materiales | A |
| 2. Seguimiento de la mano | `palm_sample`, `OneEuroFilter`, `track_hands`, `HandThread`, `HandControl` (elección de mano, calibración, posición, ángulo y pinza), `roll_to_boom`, `CameraSource`, `MouseSource` | A |
| 3. Mundo físico | `damped_velocity`; `Crane` (control cinemático, `PivotJoint` y `GearJoint`, cadena con `SlideJoint`, cabrestante, viento); `Block`; `ProtectedBuilding`; `tower` y `LEVELS` | B |
| 4. Juego | `PinchHold`; `Game`: `load_level`, `_register_collisions` y los cinco callbacks, `_queue_break`, `_break_block`, `_apply_space_changes`, `update` (subpasos), `_drive_crane`, `_update_level`, `_finish_level`, `_update_menu` | C |
| 5. Dibujo | `Renderer`: fondo, grúa de celosía, cadena, bloques con ventanas, edificios protegidos con cartel y grietas, consola en la franja del suelo, miniatura de la webcam (se desvanece si la bola pasa por detrás), pantallas de título, resultado y final (más transparentes si la grúa queda detrás) | B |
| 6. Bucle principal | `parse_args`, `main` (pantalla completa escalada, liberar la cámara) y `run` (eventos, `dt` real limitado a 1/15 s) | C |

## Guion para la demostración

1. **Título:** se enseña la mano y aparece «Calibrando» unos instantes; en la miniatura se ve el esqueleto en dorado. Mover la mano y la grúa la sigue; inclinarla y la pluma sube y baja. Mantener la pinza hasta llenar la barra.
2. **Nivel 1:** balancear la bola moviendo la mano a izquierda y derecha al ritmo del péndulo y derribar la torre de madera. Se ven:
   - la madera partiéndose en trozos y el polvo;
   - los «+100» al tocar el suelo;
   - la barra de progreso pasando la meta.
3. **Nivel 2:**
   - derribar la primera torre de ladrillo;
   - mantener la pinza para recoger cadena y pasar la bola por encima del hospital;
   - soltar sobre la segunda torre.
   
   Enseñar qué pasa al tocar el hospital: destello rojo, −200 y una grieta.
4. **Nivel 3:** golpes flojos rebotan en el hormigón; hace falta un balanceo amplio. El viento empuja hacia el vecino.
5. **Pantalla de resultado** con las estrellas, y **pantalla final**. Tecla D para enseñar el cuerpo de control y los ángulos mientras se explica la física.
6. En la parte de código, seguir el reparto de la tabla anterior.

## Parámetros para ajustar con la cámara real

| Constante | Valor | Qué hace |
|---|---|---|
| `ROLL_RANGE_DOWN`, `ROLL_RANGE_UP` | 14°, 18° | Grados de mano que llevan la pluma a cada tope. Si un lado cuesta, bajar ese valor |
| `ROLL_DEADZONE` | 4° | Zona muerta de la inclinación |
| `HAND_BOX` | 0,34 × 0,24 | Parte de la imagen que recorre toda la zona de la grúa; la zona de la mano es pequeña y se coloca donde el jugador la pone (recuadro verde de la miniatura), sin salirse de lo que la cámara ve bien (`HAND_VIEW`) |
| `POS_MIN_CUTOFF`, `POS_BETA`, `ANGLE_MIN_CUTOFF`, `ANGLE_BETA` | 1,2 / 0,02 / 0,8 / 0,4 | Filtro One Euro de posición y ángulo |
| `PINCH_CLOSE`, `PINCH_OPEN`, `RELEASE_DELTA` | 0,30 / 0,55 / 0,18 | Umbrales de la pinza |
| `CALIBRATION_TIME` | 0,6 s | Medida de la postura natural |
| `BALL_DAMPING`, `CHAIN_MAX`, `WINCH_SPEED` | 0,9 / 230 / 220 | Cuánto dura el balanceo, periodo del péndulo (~3,3 s) y velocidad del cabrestante |
| `WOOD`, `BRICK`, `CONCRETE` (umbral) | 500 / 1300 / 3600 | Impulso que rompe cada material |
| `LEVELS[...]["goal"]`, `["time"]`, `["wind"]` | por nivel | Dificultad |

## Pruebas hechas sin cámara

Todas son simulaciones con manos sintéticas o con el control directo; falta probarlo con una webcam real.

- **Estabilidad:** los cuatro niveles se dejan 30 s sin tocar y no se derriba ni se rompe nada (deriva de 0,000 px).
- **Pluma y cadena:**
  - con movimientos rápidos de la mano, la pluma se desvía menos de 0,3° del control;
  - la cadena se estira como mucho 1-6 px;
  - con sacudidas extremas, con `dt` variable de 1/60 a 1/15 s, no explota.
- **Niveles:** un bot sencillo que balancea la bola moviendo la base al ritmo del péndulo supera los cuatro, en 12, 21, 26 y 76 s. El nivel 4 es el más difícil: el bot se queda en el 71 % durante un minuto hasta que derriba el hormigón.
- **Visibilidad:** durante 6 s en cada pose alcanzable (esquinas y centro de la zona, ángulos extremos y fuera de rango, cadena recogida y suelta, con el balanceo al llegar), la punta nunca sube de y = 67,6, la bola no sale de la pantalla y nada pasa por debajo del suelo. Revisado también en capturas.
- **Rotura:** con golpes de 1600 px/s repetidos contra todos los bloques, las roturas terminan (no queda ningún trozo rompible) y el número de cuerpos queda acotado.
- **Seguimiento con manos sintéticas:**
  - la inclinación natural se calibra;
  - los dedos a la derecha bajan la pluma;
  - la posición recorre toda la zona;
  - con dos manos manda la más grande y conserva su identidad;
  - un fotograma perdido no suelta la pinza.
- **Menús:** la pinza que ya venía cerrada no cuenta, 0,5 s no basta, 0,8 s sí, y no se encadenan acciones.
- **Colisiones:** el derribo y el daño se cuentan una sola vez.
- **Inicio de nivel:** con la mano quieta en cualquier sitio, la grúa se acerca despacio (`SOFT_SPEED`) y no derriba ni daña nada por sí sola.
- **Cámara simulada:** con la cámara sin imagen aparece el aviso, y con 0, 1 y 2 manos no hay excepciones.

## Elección y cambio de mano

El juego distingue la mano izquierda de la derecha por la posición del meñique respecto al índice (`palm_side`). Una vez elegida una, solo acepta esa misma mano, cerca de la última posición y de tamaño parecido (`same_hand`): no salta a la otra ni a una detección falsa en la cara. Si se pierde y vuelve antes de 6 s (`POSE_MEMORY`), conserva su zona y su postura natural. Para cambiar de mano, adelanta la otra hacia la cámara durante 0,5 s (`HandSwap`), o retira la primera y enseña la otra; en los dos casos se vuelve a calibrar.
