# El camarero equilibrista

Vista lateral de un restaurante. **Tu mano es una bandeja**: la mano abierta, con la palma mirando a la cámara, mueve la bandeja con su posición y la inclina con su giro, como un volante. Hay que recoger la comanda de la barra, llevarla hasta la mesa sin que se caiga nada y dejarla con cuidado. Lo que cae al suelo o recibe un golpe fuerte se rompe en pedazos.

La bandeja es un cuerpo **dinámico** de Pymunk que sigue a la mano con restricciones de fuerza limitada. Los platos, vasos, copas, botellas y pisos de tarta son cuerpos dinámicos con su forma, su masa y su rozamiento. Por eso inclinar o acelerar de más tira la pila, y llevarla con calma funciona.

## Cómo ejecutarlo

Desde la carpeta `practica3_SIPC/`:

```bash
.venv/bin/python 5_camarero/camarero.py            # con la webcam, a pantalla completa
.venv/bin/python 5_camarero/camarero.py --ventana  # en una ventana
.venv/bin/python 5_camarero/camarero.py --camera 1 # otra webcam
.venv/bin/python 5_camarero/camarero.py --mouse    # sin cámara, con el ratón
```

Necesita `hand_landmarker.task` junto al programa. Si falta, se descarga la primera vez.

## Controles

| Acción | Con la mano | Con `--mouse` | Teclado |
|---|---|---|---|
| Mover la bandeja | Mover la palma abierta delante de la cámara | Mover el ratón | |
| Inclinar la bandeja | Girar la palma como un volante, respecto a la postura natural del principio | Rueda del ratón | Q / E |
| Empezar, siguiente nivel, reintentar | Pinza (pulgar + índice) mantenida 0,8 s; la barra del panel se llena | Clic izquierdo mantenido 0,8 s | Espacio o Intro |
| Reiniciar el nivel | | | R |
| Pantalla completa o ventana | | | F11 |
| Salir | | | Esc |

- **Calibración.** Al aparecer la mano, el juego mide durante 0,5 s su inclinación natural («CALIBRANDO»). Esa postura cuenta como bandeja recta: la mano en reposo nunca está vertical. Mientras calibra, la bandeja no se mueve; después se desliza despacio hasta la mano para no tirar nada. Si la misma mano vuelve antes de 6 s, no se calibra otra vez.
- **Una sola mano.** Si se ven dos manos, manda la más grande (la más cercana a la cámara). Después se sigue a esa misma mano, salvo que la otra se adelante 0,5 s.
- **Si se pierde la mano**, la bandeja se queda quieta donde estaba. Un corte breve (0,35 s) no suelta la pinza.
- La miniatura de la webcam, abajo a la derecha, dibuja en dorado el esqueleto de la mano que manda y en gris las demás. El nivel de burbuja del marcador muestra la inclinación de la bandeja.

## Cómo se juega

1. **Recoger.** La comanda aparece sobre la barra, cuando la bandeja no está encima. La bandeja atraviesa los muebles: métela por debajo de los objetos y súbela despacio, y los recoge. Si subes deprisa, el golpe los rompe.
2. **Llevar.** Esquiva los obstáculos sin acelerar ni inclinar de más.
3. **Servir.** Baja la bandeja despacio a través del mantel: los objetos se quedan sobre la mesa. También se pueden deslizar inclinando un poco la bandeja. Un objeto quieto sobre el mantel durante 0,5 s, dentro de la zona dorada, cuenta como **servido**. Si queda tumbado, cuenta como **volcado**. Si se queda quieto en otro sitio (en una mesa ocupada, por ejemplo), está **perdido**.

| Nivel | Comanda (mínimo para pasar) | Obstáculos |
|---|---|---|
| 1. Desayuno tranquilo | plato, taza encima, vaso (2 de 3) | una mesa reservada en medio y una lámpara que se balancea despacio |
| 2. Hora punta | dos platos apilados con un vaso encima, copa, botella (3 de 5) | mesa reservada con jarrón; dos lámparas que se balancean (péndulos); ventilador de pared con rachas que empujan hacia la izquierda (hay que inclinar la bandeja contra el viento) |
| 3. Cena de gala | tarta de tres pisos, dos copas, botella (4 de 6) | puerta batiente de la cocina que se abre y se cierra sola (luz roja, naranja «¡SE ABRE!» y verde) y barre lo que encuentra al cerrarse; gato que se pone debajo de la bandeja y, si te entretienes, salta (se agacha con «!» antes) |

**Puntuación.** Cada objeto servido vale puntos según lo difícil que es: plato 60, taza y vaso 80, copa 120, botella y cada piso de tarta 150. Cada objeto roto resta 40. Si se pasa el nivel, la propina suma 3 puntos por segundo sobrante, más 100 si no se ha roto nada. Al final se muestra la cuenta con el total, los servidos, los rotos, las propinas, el tiempo y los intentos.

## La física

### Cuerpos
- **Bandeja** (`Tray`): un `Poly` dinámico de 240 × 10 px y 3 kg. La sigue un cuerpo **cinemático de control**, al que se le da velocidad (no posición) para que llegue a la pose de la mano en cada fotograma.
- **Objetos** (`Dish`, tipos en `DISH_KINDS`): uno o varios `Poly` y `Circle` por objeto. Pymunk calcula la masa, el momento y el centro de masas a partir de las formas. Cada uno se comporta distinto:
  - plato: plano, rozamiento 0,42 → **resbala**, y sobre otro plato aún más (los rozamientos se multiplican);
  - copa: base ligera y cáliz arriba → centro de masas alto, **vuelca** y es la más frágil;
  - botella: alta y estrecha → vuelca al acelerar;
  - pisos de tarta: pesados, sin rebote y muy «pegajosos» (rozamiento 0,85), pero se desmoronan con un golpe;
  - fragilidad propia: el cambio de velocidad que lo rompe, de 360 (copa) a 520 px/s (plato).
- **Fragmentos** (`Fragment`): triángulos dinámicos con colores del material: vidrio azul claro, vidrio verde, cerámica blanca con el filo azul y migas de tarta. Se desvanecen a los 7 s.
- **Lámparas** (`Lamp`): péndulos colgados del techo. Un pequeño empuje en el sentido del movimiento repone la energía perdida.
- **Puerta batiente** (`SwingDoor`): una hoja dinámica sin gravedad.
- **Gato** (`Cat`): cuerpo dinámico de momento infinito (no gira) con una máquina de estados: espera, se pone debajo de la bandeja, se agacha y salta.
- **Muebles**: barra, mesa, mesas ocupadas, suelo, techo y paredes son formas estáticas.

### Restricciones
| Restricción | Dónde | Por qué |
|---|---|---|
| `PivotJoint` control ↔ bandeja | `Tray` | lleva la bandeja a la posición de la mano. `max_force` = 9·10⁴ y `max_bias` = 1400 px/s: con más fuerza, cualquier temblor lanzaría los objetos; con menos, la bandeja no respondería con carga |
| `GearJoint` control ↔ bandeja | `Tray` | iguala el ángulo de la bandeja al de la mano, con par limitado |
| `PinJoint` techo ↔ lámpara | `Lamp` | el cable de la lámpara |
| `PivotJoint` bisagra ↔ puerta | `SwingDoor` | la bisagra |
| `DampedRotarySpring` | `SwingDoor` | abre y cierra la puerta cambiando su ángulo de reposo. Se abre rápido y se cierra despacio (muelle más blando) |
| `RotaryLimitJoint` | `SwingDoor` | limita el giro de la puerta |

Antes del motor, la pose de la mano pasa por dos suavizados:
- un filtro **One Euro**, que quita el temblor sin retrasar los movimientos rápidos;
- un **muelle con amortiguamiento crítico** (`TRAY_RESPONSE`, segundo orden). La velocidad de la bandeja es así continua: el temblor de MediaPipe, que da los resultados a saltos (~30 por segundo), no llega a la bandeja como aceleraciones que tirarían la comanda. Un gesto brusco de verdad sí llega.

### Colisiones
- **Filtros (`ShapeFilter`).** La bandeja **atraviesa la barra y la mesa de servicio**: así recoge la comanda desde abajo y la deja al bajar. En cambio, choca con las paredes, las mesas ocupadas, las lámparas, la puerta y el gato. Los fragmentos solo chocan con el suelo y los muebles. Los sensores solo detectan objetos.
- **`post_solve` (objeto contra cualquier cosa, comodín `on_collision(DISH, None)`): rotura.** En cada primer contacto (un impacto, no un apoyo) se calcula `impulso / masa`, que es el cambio de velocidad del objeto. Si pasa su umbral, se rompe; contra el suelo, el umbral es la mitad. El callback solo anota el objeto. **Después del `step`** se quita su cuerpo y se crean los fragmentos con su velocidad. Un objeto que acaba en el suelo sin golpe fuerte (rodando, por ejemplo) también se rompe a los 0,3 s.
- **`begin` / `separate` con el sensor de la mesa: servicio.** Llevan la cuenta de las formas de cada objeto que hay dentro de la zona. Cada fotograma se comprueba además, con `each_arbiter`, que el objeto esté apoyado en el mantel (o en otro objeto servido), que no toque la bandeja y que lleve 0,5 s quieto. Entonces se convierte en una **copia estática** de su forma: sostiene lo que tenga encima y la bandeja ya no lo mueve.
- **`begin` / `separate` con la corriente de aire: viento.** Saben qué objetos están en la zona del ventilador. A esos se les aplica en cada subpaso una fuerza proporcional a su silueta, más fuerte en las rachas. Una copa alta lo nota mucho más que un plato.
- Lámparas, puerta y gato chocan con la bandeja y con los objetos, y los golpes pasan por el mismo `post_solve`.
- La simulación avanza con **subpasos de 1/240 s** como máximo, y el `dt` real se limita a 1/15 s.

## Relación con la rúbrica

| Criterio | Cómo se cumple |
|---|---|
| **Posición y orientación (7 p)** | La posición de la palma mueve la bandeja y su inclinación la gira (`TrayHand` → `Game._move_tray` → `Tray.follow`). La bandeja es un cuerpo **dinámico** arrastrado por `PivotJoint` + `GearJoint` de fuerza limitada, no un sprite: tiene masa, choca, y su movimiento es el que mueve la comanda por rozamiento. |
| **Colisiones (+2 p)** | `post_solve` con impulso para romper los objetos; `begin`/`separate` de dos sensores (servicio y viento); `each_arbiter` para saber en qué se apoya cada objeto; filtros para que la bandeja atraviese los muebles; cambios en el espacio siempre después del `step`. |
| **Complejidad (hasta +2 p)** | Seis tipos de objeto con física propia, roturas con fragmentos, apilamiento, servicio con comprobación de reposo, tres niveles con péndulos, viento con rachas, una puerta con muelle y un gato con IA. Además, calibración, memoria de la mano, filtrado de segundo orden, menús con pinza, puntuación con propinas y pantalla final. |
| **Originalidad** | Equilibrio de una pila de objetos sobre una bandeja controlada por la mano, en vez de lanzar o empujar. |

## Estructura del código (para repartir la explicación del vídeo)

`camarero.py` está dividido en bloques numerados con comentarios:

| Bloque | Contenido | Quién lo explica (3 personas) | (2 personas) |
|---|---|---|---|
| 1. Configuración | constantes, tipos de colisión y filtros, `DishKind` y `DISH_KINDS`, `LEVELS` | Persona A | Persona A |
| 2. Seguimiento de la mano | `palm_sample`, `OneEuroFilter`, `TrayHand` (elección de mano, calibración, inclinación, pinza), `MouseHand`, `HandThread`, `PinchButton` | Persona A | Persona A |
| 3. Cuerpos | `Tray` (PivotJoint + GearJoint), `Dish`, `Fragment`, `Lamp`, `SwingDoor`, `Cat` | Persona B | Persona A |
| 4. El restaurante | `Restaurant`: construcción del nivel, callbacks de colisión, rotura después del `step`, servicio y copias estáticas, viento, subpasos | Persona B | Persona B |
| 5. El juego | `Game`: muelle crítico de la bandeja, estados (menú, juego, resultado, final), niveles y puntuación | Persona C | Persona B |
| 6. Dibujo | `Renderer`: sala, objetos, marcador, panel, miniatura de la webcam y tarjetas | Persona C | Persona B |
| 7. Bucle principal | `run_game`, `main`, argumentos y pantalla completa | Persona C | Persona B |

## Guion para la demostración

1. **Arranque (20 s).** Abrir el juego, enseñar la miniatura de la webcam y el mensaje «CALIBRANDO». Mover la mano: la bandeja sigue posición e inclinación, y la burbuja del nivel lo refleja. Taparse la mano: «NO SE VE LA MANO» y la bandeja se queda quieta.
2. **Menú.** Pinza mantenida: se llena la barra y empieza el nivel 1.
3. **Nivel 1.** Meter la bandeja bajo la comanda y subirla despacio. Llevarla a la mesa y bajarla a través del mantel: aparecen «+60 plato servido», etc. Pantalla de resultado con la propina.
4. **Nivel 2.** Pasar entre las lámparas. Cuando sopla la racha («RACHA DE AIRE»), inclinar la bandeja contra el viento para que la copa no se caiga. Hacer a propósito un movimiento brusco para que se vea una rotura y los fragmentos.
5. **Nivel 3.** Esperar a que la luz se ponga verde y la puerta se abra. Cruzar sin entretenerse sobre el gato. Enseñar también lo que pasa si te quedas encima: se agacha con «!» y salta.
6. **Final.** La cuenta con la puntuación total y el rango.
7. **Código.** Seguir los bloques de la tabla anterior. Lo más importante para la nota: `Tray` (bloque 3), `Game._move_tray` (bloque 5), `Restaurant._impact`, `_shatter`, `_freeze` y `_check_dishes` (bloque 4).

## Parámetros para ajustar con la cámara real

Están todos al principio del fichero:
- `HAND_BOX`: cuánto hay que mover la mano para recorrer la sala; la zona de la mano es pequeña y se coloca donde el jugador la pone (recuadro verde de la miniatura), sin salirse de lo que la cámara ve bien (`HAND_VIEW`).
- `TILT_GAIN`, `TILT_DEADZONE`, `TILT_LIMIT`: la sensibilidad de la inclinación.
- `TRAY_RESPONSE`, `POS_MIN_CUTOFF`, `POS_BETA`: suavidad frente a retraso de la bandeja.
- `TRAY_MAX_FORCE`, `TRAY_MAX_BIAS`: la fuerza de la bandeja.
- `DRAFT_GAIN`, `CAT_PATIENCE`, `CAT_JUMP_SPEED` y el `cycle`/`open` de la puerta en `LEVELS`: la dificultad.
- La fragilidad de cada objeto en `DISH_KINDS`.

## Elección y cambio de mano

El juego distingue la mano izquierda de la derecha por la posición del meñique respecto al índice (`palm_side`). Una vez elegida una, solo acepta esa misma mano, cerca de la última posición y de tamaño parecido (`same_hand`): no salta a la otra ni a una detección falsa en la cara. Si se pierde y vuelve antes de 6 s (`POSE_MEMORY`), conserva su zona y su postura natural. Para cambiar de mano, adelanta la otra hacia la cámara durante 0,5 s (`HandSwap`), o retira la primera y enseña la otra; en los dos casos se vuelve a calibrar. La bandeja no salta a la mano nueva: se desliza hasta ella a velocidad constante (`GLIDE_SPEED`), igual que tras un corte de detección.
