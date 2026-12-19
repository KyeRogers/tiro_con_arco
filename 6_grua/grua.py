"""
GRÚA DE DEMOLICIÓN - Práctica 3 de SIPC
Interacción con un motor de física 2D (Pymunk) a través del reconocimiento de
gestos de la mano (MediaPipe).

Vista lateral de una obra. Una mano controla la PLUMA de una grúa telescópica:
  * la POSICIÓN de la palma mueve la cabeza del mástil (la base de la pluma);
  * la INCLINACIÓN de la palma sube o baja la pluma (como si la mano fuera ella);
  * mantener la PINZA (pulgar + índice) recoge la cadena con el cabrestante.
Del extremo de la pluma cuelga una cadena de eslabones con una bola de
demolición. Hay que balancearla para derribar edificios de madera, ladrillo y
hormigón sin dañar los edificios protegidos (hospital, guardería, vecino).

Física (Pymunk):
  * Pluma: cuerpo DINÁMICO que sigue a un cuerpo cinemático de control con un
    PivotJoint (posición) y un GearJoint (ángulo) de fuerza limitada.
  * Cadena: eslabones dinámicos unidos con SlideJoint (tiran pero no empujan,
    como una cadena; su longitud cambia con el cabrestante) y un SlideJoint de
    seguridad de la punta a la bola que impide que se estire.
  * Edificios: bloques Poly dinámicos con masa y rozamiento según el material.
  * Colisiones (space.on_collision):
      - bola / bloque y bloque / bloque (post_solve): un impulso mayor que el
        umbral del material rompe el bloque en trozos, creados tras el step;
      - bloque / suelo (begin): el bloque cuenta como derribado;
      - bola / protegido y escombro / protegido (begin): daño colateral.

Controles: ESC salir · F11 pantalla completa · R reintentar nivel ·
Intro o espacio = pinza del menú · D depuración.
Sin cámara: python grua.py --mouse (ratón = posición, rueda = ángulo,
clic izquierdo mantenido = pinza).
"""

import argparse
import math
import random
import threading
import time
from pathlib import Path
from urllib.request import urlretrieve

import cv2
import pygame
import pymunk
from pymunk.vec2d import Vec2d


# ---------------------------------------------------------------------------
# 1. CONFIGURACIÓN
# ---------------------------------------------------------------------------
WIDTH, HEIGHT = 1280, 720
FPS = 60
GROUND_Y = 660                      # altura del suelo de la obra (px)
GRAVITY = 900                       # px/s²
PHYSICS_STEP = 1 / 240              # subpaso máximo de la simulación (s)
MAX_FRAME_DT = 1 / 15               # dt real máximo por fotograma (s)

MODEL_PATH = Path(__file__).with_name("hand_landmarker.task")
MODEL_URL = ("https://storage.googleapis.com/mediapipe-models/hand_landmarker/"
             "hand_landmarker/float16/1/hand_landmarker.task")

# --- Seguimiento de la mano ---
MAX_SAMPLE_AGE = 0.4        # s: un resultado más viejo que esto = sin mano
LOSS_GRACE = 0.35           # s: una pérdida más corta conserva la mano y su pinza
HAND_MEMORY = 1.5           # s: la mano que vuelve antes de esto es la misma
HAND_JUMP, HAND_JUMP_SPEED, HAND_JUMP_MAX = 0.20, 2.5, 0.60   # alto de imagen: salto creíble entre resultados
POSE_MEMORY = 6.0               # s: si la mano vuelve antes, conserva su zona y su postura natural
HAND_SCALE_RATIO = 1.7          # cambio de tamaño creíble de la misma mano
SWAP_RATIO, SWAP_TIME = 1.25, 0.5   # cambiar de mano: la otra se ve un 25 % más grande durante 0,5 s
MIN_CONFIDENCE = 0.5            # confianza mínima de MediaPipe (las manos falsas las descarta same_hand)
CALIBRATION_TIME = 0.6      # s midiendo la inclinación natural de una mano nueva
PINCH_CLOSE = 0.30          # pinza cerrada por debajo de esto (distancia / palma)
PINCH_OPEN = 0.55           # ...y abierta por encima (histéresis)
RELEASE_DELTA = 0.18        # soltar = abrir esto por encima del punto más cerrado
RELEASE_FLOOR = 0.40        # ...pero nunca por debajo de esto
HAND_BOX = (0.34, 0.24)     # ancho y alto de la zona de la mano (fracción de la imagen)
HAND_VIEW = (0.10, 0.90, 0.22, 0.86)   # u_min, u_max, v_min, v_max: donde la cámara ve entera la mano
# Filtro One Euro: corte mínimo (Hz) y cuánto sube con la velocidad
POS_MIN_CUTOFF, POS_BETA = 1.2, 0.02        # posición, en px de pantalla
ANGLE_MIN_CUTOFF, ANGLE_BETA = 0.8, 0.4     # ángulo de la pluma, en rad
ATTACH_DISTANCE = 60        # px: al empezar un nivel, la grúa se engancha a la mano así de cerca
SOFT_SPEED, SOFT_TURN = 220, 0.6   # px/s y rad/s: acercamiento suave al empezar o volver la mano
SHOWN_SMOOTHING = 0.05      # s: la pose se desliza en cada fotograma hacia la mano
# Inclinación: zona muerta y grados de mano que llevan la pluma al tope. La
# muñeca se inclina menos hacia un lado que hacia el otro: por eso hay dos.
ROLL_DEADZONE = math.radians(4)
ROLL_RANGE_DOWN = math.radians(14)   # dedos hacia la derecha: la pluma baja
ROLL_RANGE_UP = math.radians(18)     # dedos hacia la izquierda: la pluma sube

# --- Gestos del menú ---
MENU_HOLD = 0.8             # s de pinza mantenida para empezar, seguir o reintentar

# --- Grúa ---
CRANE_ZONE = (140, 640, 290, 440)   # x_min, x_max, y_min, y_max de la base de la pluma
CRANE_START = Vec2d(320, 370)       # pose sin mano: la bola cuelga a la vista, a media altura
BOOM_LENGTH = 310
TIP_TOP = 60                        # px: la punta de la pluma nunca sube de aquí
CEILING_Y = 12                      # px: techo invisible que mantiene la bola en pantalla
BOOM_BACK = 70                      # tramo de la pluma detrás del pivote (contrapeso)
BOOM_MASS = 6.0
BOOM_REST = -0.4                    # rad: ángulo con la mano en su postura natural
BOOM_UP, BOOM_DOWN = -0.8, 0.2      # rad: límites (negativo = hacia arriba)
BOOM_PIVOT_FORCE = 3.0e5            # fuerza máxima del PivotJoint de la pluma
BOOM_PIVOT_BIAS = 1500              # px/s: corrección máxima de posición
BOOM_GEAR_TORQUE = 2.0e8            # par máximo del GearJoint
BOOM_GEAR_BIAS = 5.0                # rad/s: corrección máxima de ángulo
MAX_BASE_SPEED = 1000               # px/s: velocidad máxima del cuerpo de control
MAX_BOOM_SPEED = 3.0                # rad/s: giro máximo del cuerpo de control
CHAIN_LINKS = 6                     # eslabones dinámicos
LINK_MASS = 0.6
LINK_RADIUS = 4
CHAIN_MAX = 230                     # px: longitud normal de la cadena
CHAIN_MIN = 80                      # px: recogida del todo
WINCH_SPEED = 220                   # px/s que recoge o suelta el cabrestante
BALL_MASS = 10.0
BALL_RADIUS = 24
LINK_DAMPING = 0.6                  # fracción de velocidad que conserva un eslabón en 1 s
BALL_DAMPING = 0.9                  # ...y la bola (aire)
MAX_CHAIN_SPEED = 1600              # px/s: tope de seguridad de bola y eslabones
SPACE_ITERATIONS = 30

# --- Edificios y rotura ---
MIN_FRAGMENT = 14           # px: lado mínimo de un trozo (no se rompe más)
DEBRIS_FACTOR = 1.6         # entre bloques hace falta más impulso que con la bola
BREAK_COOLDOWN = 0.25       # s: un trozo recién creado no se rompe
FRAGMENT_KICK = 70          # px/s: velocidad con que se separan los trozos
MAX_FRAGMENTS = 160         # trozos simultáneos; los más viejos se deshacen en polvo
TILT_KNOCKED = math.radians(35)     # un bloque de la planta baja tan inclinado cae
PROTECTED_COOLDOWN = 1.0    # s entre dos daños de la bola al mismo edificio
DEBRIS_COOLDOWN = 0.6       # s entre dos daños por escombros al mismo edificio
DEBRIS_HIT_SPEED = 80       # px/s: un escombro más lento no daña al tocar

# --- Puntuación ---
POINTS_PER_BLOCK = 100
POINTS_PER_SECOND = 10
DAMAGE_PENALTY = 200
LEVEL_SETTLE = 3.0          # s que sigue el nivel tras cumplir el objetivo

# --- Colisiones ---
COLL_BALL, COLL_BLOCK, COLL_GROUND, COLL_PROTECTED = 1, 2, 3, 4
CAT_CHAIN = 0b10000
NO_COLLISION = pymunk.ShapeFilter(categories=CAT_CHAIN, mask=0)

# --- Landmarks de MediaPipe ---
WRIST, THUMB_TIP, INDEX_TIP = 0, 4, 8
HAND_CHAINS = ((0, 1, 2, 3, 4), (0, 5, 6, 7, 8), (5, 9, 10, 11, 12),
               (9, 13, 14, 15, 16), (13, 17, 18, 19, 20), (17, 0))

# --- Colores ---
WHITE = (245, 245, 245)
CREAM = (250, 244, 225)
DARK = (28, 30, 36)
GOLD = (255, 200, 50)
RED = (225, 55, 50)
GREEN = (80, 200, 100)
CRANE_YELLOW = (250, 190, 30)
CRANE_DARK = (70, 55, 15)
STEEL = (95, 98, 105)


def clamp(value, low, high):
    """Limita value al intervalo [low, high]."""
    return max(low, min(high, value))


def wrap_half_turn(angle):
    """Lleva un ángulo a [-pi/2, pi/2): la palma vista de frente se confunde
    con la palma girada media vuelta."""
    return (angle + math.pi / 2) % math.pi - math.pi / 2


class Material:
    """Propiedades físicas y de dibujo de un material de construcción."""

    def __init__(self, name, density, friction, threshold, color, dark):
        """Guarda el nombre, la densidad (masa / px²), el rozamiento, el
        impulso que rompe un bloque y los colores de relleno y borde."""
        self.name = name
        self.density = density
        self.friction = friction
        self.threshold = threshold
        self.color = color
        self.dark = dark


WOOD = Material("madera", 0.0009, 0.8, 500, (205, 150, 85), (120, 80, 40))
BRICK = Material("ladrillo", 0.0018, 0.9, 1300, (180, 70, 50), (100, 35, 25))
CONCRETE = Material("hormigón", 0.0035, 1.0, 3600, (135, 138, 145), (60, 62, 70))


# ---------------------------------------------------------------------------
# 2. SEGUIMIENTO DE LA MANO (MediaPipe)
# ---------------------------------------------------------------------------
def palm_sample(hand, world, aspect):
    """Centro de la palma, tamaño aparente, inclinación y pinza normalizada.

    hand son los landmarks de la imagen y world los mismos puntos en 3D
    (metros, centrados en la mano), que se usan para que el tamaño y la
    pinza no cambien al girar la mano. La imagen se trata en espejo."""
    palm = [pygame.Vector2((1 - hand[i].x) * aspect, hand[i].y)
            for i in (0, 5, 9, 13, 17)]
    wrist, index, middle, _, little = palm
    # El centro de la palma se mueve menos que los dedos al hacer la pinza
    center = wrist.lerp(middle, 0.52)

    def dist3(first, second):
        """Distancia 3D entre dos landmarks del mundo."""
        point_a, point_b = world[first], world[second]
        return math.dist((point_a.x, point_a.y, point_a.z), (point_b.x, point_b.y, point_b.z))

    # Tamaño aparente robusto al giro: al girar la mano los segmentos de la
    # palma se ven acortados; el menos acortado da la escala (imagen / 3D),
    # que solo cambia al acercar o alejar la mano.
    segments = ((wrist, index, 0, 5), (wrist, middle, 0, 9),
                (wrist, little, 0, 17), (index, little, 5, 17))
    palm_3d = sum(dist3(first, second) for _, _, first, second in segments) / len(segments)
    image_per_meter = max(start.distance_to(end) / max(dist3(first, second), 1e-6)
                          for start, end, first, second in segments)
    scale = image_per_meter * palm_3d
    if scale < 0.008:
        return None
    axis = middle - wrist
    roll = math.atan2(-axis.x, -axis.y) if axis.length() > 0.018 else None
    if roll is not None:
        roll = wrap_half_turn(roll)
    thumb, fingertip = hand[THUMB_TIP], hand[INDEX_TIP]
    gap = math.hypot((thumb.x - fingertip.x) * aspect, thumb.y - fingertip.y)
    # Pinza: en 3D no le afecta el giro, pero con la palma de canto MediaPipe
    # estima mal la profundidad de los dedos y sale de más; en la imagen una
    # distancia nunca sale de más. Se toma la menor de las dos.
    gap_3d = dist3(THUMB_TIP, INDEX_TIP) / max(palm_3d, 1e-6)
    return center, scale, roll, min(gap / scale, gap_3d), palm_side(hand, aspect)


def palm_side(hand, aspect):
    """Distingue una mano de la otra: 1 o -1 según a qué lado del índice queda
    el meñique, o 0 si la palma está de canto y no se puede saber. Cambia
    también al enseñar el dorso, pero el juego se usa con la palma de frente."""
    wrist, index, little = hand[0], hand[5], hand[17]
    ax, ay = (index.x - wrist.x) * aspect, index.y - wrist.y
    bx, by = (little.x - wrist.x) * aspect, little.y - wrist.y
    turn = (ax * by - ay * bx) / max(math.hypot(ax, ay) * math.hypot(bx, by), 1e-9)
    return 0 if abs(turn) < 0.2 else (1 if turn > 0 else -1)


def other_side(first, second):
    """True si son, con seguridad, manos distintas (una izquierda y otra derecha)."""
    return first * second < 0


def same_hand(samples, last_center, last_scale, last_side, elapsed):
    """Muestra que puede ser la mano que se seguía, o None.

    samples = [(índice, muestra)]. Solo vale una mano cerca de la última
    posición (algo más lejos cuanto más tiempo lleva sin verse) y de tamaño
    parecido, y nunca la otra mano del jugador. Si la mano se pierde un momento, por ejemplo al pasar por
    delante de la cara, no se salta a la otra ni a una detección falsa."""
    reach = min(HAND_JUMP_MAX, HAND_JUMP + HAND_JUMP_SPEED * elapsed)
    near = [item for item in samples
            if item[1][0].distance_to(last_center) <= reach
            and not other_side(item[1][4], last_side)
            and 1 / HAND_SCALE_RATIO <= item[1][1] / last_scale <= HAND_SCALE_RATIO]
    return min(near, key=lambda item: item[1][0].distance_to(last_center)) if near else None


class HandBox:
    """Zona de la imagen que recorre la mano para abarcar todo el juego.

    Es pequeña (HAND_BOX, fracción del ancho y del alto) y se coloca donde el
    jugador pone la mano, de forma que el elemento no salte; nunca sale de lo
    que la cámara ve bien (HAND_VIEW). Si la mano la rebasa, la arrastra: al
    volver, el elemento responde enseguida, sin tramo muerto."""

    def __init__(self):
        """Sin colocar: hace falta la primera mano."""
        self.placed = False
        self.left = self.top = 0.0

    def _move(self, left, top):
        """Coloca la esquina sin salirse de la zona que se ve bien."""
        u_min, u_max, v_min, v_max = HAND_VIEW
        self.left = min(max(left, u_min), u_max - HAND_BOX[0])
        self.top = min(max(top, v_min), v_max - HAND_BOX[1])

    def place(self, u, v, part_x, part_y):
        """Coloca la zona para que la mano, en (u, v) de la imagen,
        corresponda a la fracción (part_x, part_y) del recorrido."""
        self._move(u - part_x * HAND_BOX[0], v - part_y * HAND_BOX[1])
        self.placed = True

    def read(self, u, v):
        """Fracción (0 a 1) del recorrido en x e y para la mano en (u, v)."""
        width, height = HAND_BOX
        self._move(min(max(self.left, u - width), u), min(max(self.top, v - height), v))
        return (min(max((u - self.left) / width, 0.0), 1.0),
                min(max((v - self.top) / height, 0.0), 1.0))


class HandSwap:
    """Cambio de mano: si la otra mano se adelanta hacia la cámara (se ve
    claramente más grande) durante SWAP_TIME, pasa a ser la que controla. Solo
    vale si una es la izquierda y la otra la derecha: ni una cara ni la misma
    mano detectada dos veces provocan el cambio."""

    def __init__(self):
        """Empieza sin ninguna candidata."""
        self.since = None

    def update(self, samples, current, now):
        """Devuelve la muestra de la mano nueva al completar el gesto, o None.
        samples = [(índice, muestra)]; current es la muestra que controla."""
        others = [item for item in samples if other_side(item[1][4], current[1][4])]
        biggest = max(others, key=lambda item: item[1][1], default=None)
        if biggest is None or biggest[1][1] < SWAP_RATIO * current[1][1]:
            self.since = None
            return None
        if self.since is None:
            self.since = now
        if now - self.since < SWAP_TIME:
            return None
        self.since = None
        return biggest


class OneEuroFilter:
    """Filtro One Euro (Casiez et al., 2012): un paso bajo cuyo corte sube
    con la velocidad. Con la mano casi quieta suaviza mucho (quita el
    temblor de MediaPipe); al moverla rápido apenas añade retraso."""

    def __init__(self, min_cutoff, beta, derivative_cutoff=1.0):
        """Configura el corte mínimo (Hz), la pendiente con la velocidad y el
        corte del filtro de la derivada."""
        self.min_cutoff = min_cutoff
        self.beta = beta
        self.derivative_cutoff = derivative_cutoff
        self.value = None
        self.speed = 0.0
        self.time = None

    @staticmethod
    def _alpha(cutoff, dt):
        """Factor de suavizado de un paso bajo de frecuencia cutoff en dt."""
        tau = 1 / (2 * math.pi * cutoff)
        return 1 / (1 + tau / dt)

    def reset(self):
        """Olvida el valor anterior (la próxima medida pasa tal cual)."""
        self.value = None

    def __call__(self, value, now):
        """Filtra value (número o Vec2d) medido en el instante now."""
        if self.value is None or self.time is None or now <= self.time:
            self.value, self.speed, self.time = value, 0.0, now
            return value
        dt = now - self.time
        self.time = now
        change = value - self.value
        raw_speed = (change.length if isinstance(change, Vec2d) else abs(change)) / dt
        self.speed += self._alpha(self.derivative_cutoff, dt) * (raw_speed - self.speed)
        cutoff = self.min_cutoff + self.beta * self.speed
        self.value = self.value + change * self._alpha(cutoff, dt)
        return self.value


def track_hands(mp_module, frame, landmarker, previous_timestamp):
    """Detecta las manos en un fotograma BGR de la cámara. Devuelve la lista
    de (landmarks, landmarks 3D), el aspecto, la marca de tiempo y la imagen."""
    height, width = frame.shape[:2]
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    image = mp_module.Image(image_format=mp_module.ImageFormat.SRGB, data=rgb)
    timestamp = max(previous_timestamp + 1, time.monotonic_ns() // 1_000_000)
    result = landmarker.detect_for_video(image, timestamp)
    hands = list(zip(result.hand_landmarks, result.hand_world_landmarks))
    return hands, width / height, timestamp, rgb


class HandThread:
    """Cámara y MediaPipe en hilos aparte, para que el juego se dibuje a su
    ritmo sin esperar a la detección (~50 ms por imagen).

    Un hilo solo lee la cámara y guarda el último fotograma; otro pasa a
    MediaPipe siempre el más reciente. Si se leyera y detectara en el mismo
    hilo, la cola de la cámara (V4L2) acumularía fotogramas mientras se
    detecta y cada lectura devolvería uno viejo: la grúa iría con retraso."""

    def __init__(self, camera, landmarker, mp_module):
        """Arranca los dos hilos con la cámara y el detector ya abiertos."""
        self.camera = camera
        self.landmarker = landmarker
        self.mp_module = mp_module
        self.lock = threading.Lock()
        self.frame = None            # último fotograma leído (o None si falla)
        self.frame_id = 0
        self.latest = ([], 4 / 3, None)  # manos, aspecto, imagen RGB
        self.sample_id = 0                # cambia con cada resultado nuevo
        self.sample_time = time.monotonic()
        self.running = True
        self.threads = [threading.Thread(target=self._read, daemon=True),
                        threading.Thread(target=self._detect, daemon=True)]
        for thread in self.threads:
            thread.start()

    def _read(self):
        """Hilo de la cámara: guarda siempre el último fotograma."""
        while self.running:
            ok, frame = self.camera.read()
            with self.lock:
                self.frame = frame if ok else None
                self.frame_id += 1
            if not ok:
                time.sleep(0.05)  # sin imagen: no saturar la CPU reintentando

    def _detect(self):
        """Hilo de MediaPipe: detecta en el fotograma más reciente."""
        timestamp = -1
        done_id = 0
        while self.running:
            with self.lock:
                frame, frame_id = self.frame, self.frame_id
            if frame_id == done_id:
                time.sleep(0.003)  # aún no hay fotograma nuevo
                continue
            done_id = frame_id
            if frame is None:
                hands, aspect, rgb = [], 4 / 3, None
            else:
                try:
                    hands, aspect, timestamp, rgb = track_hands(
                        self.mp_module, frame, self.landmarker, timestamp)
                except Exception as error:   # un fallo de MediaPipe no mata el hilo
                    print(f"Error del seguimiento de manos: {error!r}")
                    hands, aspect, rgb = [], 4 / 3, None
                    time.sleep(0.1)
            with self.lock:
                self.latest = (hands, aspect, rgb)
                self.sample_id += 1
                self.sample_time = time.monotonic()

    def snapshot(self):
        """Último resultado: (manos, aspecto, imagen, id, retrasado). Si es
        más antiguo que MAX_SAMPLE_AGE, se devuelve sin manos."""
        with self.lock:
            hands, aspect, rgb = self.latest
            sample_id, age = self.sample_id, time.monotonic() - self.sample_time
        stale = age > MAX_SAMPLE_AGE
        return ([] if stale else hands), aspect, rgb, sample_id, stale

    def stop(self):
        """Para los hilos. Devuelve False si alguno sigue vivo (una lectura de
        cámara colgada): entonces no se debe liberar la cámara."""
        self.running = False
        for thread in self.threads:
            thread.join(timeout=3.0)
        return not any(thread.is_alive() for thread in self.threads)


class HandControl:
    """Pose de la grúa pedida por UNA mano: posición de la base de la pluma,
    ángulo de la pluma y pinza.

    Con varias manos manda la más grande (la más cercana a la cámara) y la
    identidad se mantiene por cercanía durante HAND_MEMORY segundos, para no
    saltar de una mano a otra. La inclinación cuenta desde la postura natural
    de la mano al aparecer, medida durante CALIBRATION_TIME. Si la mano se
    pierde, la pose pedida se queda donde estaba."""

    def __init__(self):
        """Empieza sin mano, con la grúa en su pose inicial."""
        self.detected = False
        self.target = Vec2d(*CRANE_START)
        self.angle = BOOM_REST
        self.pinch = False
        self.pinch_min = 1.0
        self.pinch_value = 1.0
        self.hand_center = None      # última posición de la mano (en la imagen)
        self.hand_scale = 1.0        # tamaño aparente de su palma
        self.hand_side = 0           # izquierda o derecha (palm_side)
        self.soft = True             # la grúa va despacio hasta alcanzar a la mano
        self.fresh_target = False    # target ya sale de la mano, no de recenter
        self.swap = HandSwap()
        self.box = HandBox()
        self.swapped = False         # este resultado estrena mano
        self.hand_index = None       # índice de la mano elegida en la lista (vista previa)
        self.last_seen = -1e9
        self.roll_neutral = None
        self.calibration_start = 0.0
        self.calibration_rolls = []
        self.position_filter = OneEuroFilter(POS_MIN_CUTOFF, POS_BETA)
        self.angle_filter = OneEuroFilter(ANGLE_MIN_CUTOFF, ANGLE_BETA)

    @property
    def calibrating(self):
        """True mientras se mide la inclinación natural de una mano nueva."""
        return self.detected and self.roll_neutral is None

    def recenter(self, position):
        """Nivel nuevo: donde esté la mano pasa a ser position."""
        self.target = Vec2d(*position)
        self.box.placed = False
        self.position_filter.reset()
        self.soft = True
        self.fresh_target = False

    def _choose(self, samples, now):
        """Elige la mano que controla: la recordada más cercana o, si no hay
        memoria, la más grande. samples = [(índice, muestra)]."""
        if not samples:
            return None
        if self.hand_center is not None and now - self.last_seen < HAND_MEMORY:
            found = same_hand(samples, self.hand_center, self.hand_scale, self.hand_side,
                              now - self.last_seen)
            swap = self.swap.update(samples, found, now) if found else None
            self.swapped = swap is not None
            if found is None:
                self.swap.since = None   # sin la mano que controla no hay cambio que contar
            return swap or found
        return max(samples, key=lambda item: item[1][1])

    def update(self, hands, aspect, now):
        """Procesa un resultado nuevo de MediaPipe (o la falta de resultado)."""
        samples = [(i, palm_sample(lm, world, aspect)) for i, (lm, world) in enumerate(hands)]
        chosen = self._choose([(i, sample) for i, sample in samples if sample is not None], now)
        if chosen is None:
            self.hand_index = None
            if now - self.last_seen > LOSS_GRACE:
                # Pérdida larga: no hay mano. La pinza se abre, pero la pose
                # pedida se conserva (la grúa se queda donde estaba).
                self.detected = False
                self.pinch = False
            return
        self.hand_index, (center, self.hand_scale, roll, gap, side) = chosen
        other = other_side(side, self.hand_side)
        self.hand_side = side or (0 if other else self.hand_side)
        away = now - self.last_seen
        if self.swapped or away > HAND_MEMORY:
            self.soft = True
        if not self.swapped and not other and HAND_MEMORY < away < POSE_MEMORY and self.roll_neutral is not None:
            # La misma mano tras perderse (al moverla rápido sale borrosa):
            # sigue donde esté, con la misma zona y sin volver a calibrar
            self.position_filter.reset()
            self.angle_filter.reset()
        elif self.swapped or away > HAND_MEMORY:
            self.swapped = False
            # Mano nueva: nueva postura natural y filtros desde cero
            self.roll_neutral = None
            self.box.placed = False
            self.calibration_rolls = []
            self.calibration_start = now
            self.position_filter.reset()
            self.angle_filter.reset()
            self.pinch = False
        self.last_seen = now
        self.hand_center = center
        self.detected = True
        if roll is not None:
            self._update_angle(roll, now)
        if self.roll_neutral is not None:   # calibrada: la mano ya está en su sitio
            self._update_position(center, aspect, now)
        self._update_pinch(gap)

    def _update_position(self, center, aspect, now):
        """La zona de la mano se lleva a la zona de la base de la pluma."""
        x_min, x_max, y_min, y_max = CRANE_ZONE
        u, v = center.x / aspect, center.y
        if not self.box.placed:
            self.box.place(u, v, (self.target.x - x_min) / (x_max - x_min),
                           (self.target.y - y_min) / (y_max - y_min))
        norm_x, norm_y = self.box.read(u, v)
        raw = Vec2d(x_min + norm_x * (x_max - x_min), y_min + norm_y * (y_max - y_min))
        self.target = self.position_filter(raw, now)
        self.fresh_target = True

    def _update_angle(self, roll, now):
        """Inclinación relativa a la postura natural -> ángulo de la pluma."""
        if self.roll_neutral is None:
            self.calibration_rolls.append(roll)
            if now - self.calibration_start >= CALIBRATION_TIME:
                ordered = sorted(self.calibration_rolls)
                self.roll_neutral = ordered[len(ordered) // 2]   # mediana
            return
        self.angle = self.angle_filter(roll_to_boom(roll - self.roll_neutral), now)

    def _update_pinch(self, gap):
        """Pinza con histéresis. Se suelta al abrir RELEASE_DELTA respecto a
        lo más cerrada que ha estado (cada postura da un valor distinto) o al
        pasar de PINCH_OPEN."""
        self.pinch_value = gap
        if self.pinch:
            self.pinch_min = min(self.pinch_min, gap)
            self.pinch = gap < min(PINCH_OPEN, max(RELEASE_FLOOR, self.pinch_min + RELEASE_DELTA))
        elif gap < PINCH_CLOSE:
            self.pinch = True
            self.pinch_min = gap


def roll_to_boom(relative_roll):
    """Ángulo de la pluma para una inclinación de la mano relativa a su
    postura natural. Dedos hacia la derecha (rollo negativo) bajan la pluma
    y hacia la izquierda la suben, con zona muerta y topes."""
    relative = wrap_half_turn(relative_roll)
    relative = math.copysign(max(0.0, abs(relative) - ROLL_DEADZONE), relative)
    if relative >= 0:
        fraction = min(1.0, relative / ROLL_RANGE_UP)
        return BOOM_REST + fraction * (BOOM_UP - BOOM_REST)
    fraction = min(1.0, -relative / ROLL_RANGE_DOWN)
    return BOOM_REST + fraction * (BOOM_DOWN - BOOM_REST)


class CameraSource:
    """Webcam + MediaPipe. Actualiza un HandControl con cada resultado nuevo."""

    def __init__(self, camera_index):
        """Abre la cámara y el detector. Si la cámara no abre, el juego sigue
        y muestra el aviso en pantalla."""
        import mediapipe as mp_module    # import lento: solo con cámara
        ensure_model()
        self.error = ""
        self.camera = cv2.VideoCapture(camera_index)
        if not self.camera.isOpened():
            self.error = f"No se puede abrir la cámara {camera_index} (prueba --camera N o --mouse)"
        else:
            self.camera.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
            self.camera.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
        options = mp_module.tasks.vision.HandLandmarkerOptions(
            base_options=mp_module.tasks.BaseOptions(model_asset_path=str(MODEL_PATH)),
            running_mode=mp_module.tasks.vision.RunningMode.VIDEO,
            num_hands=2,
            min_hand_detection_confidence=MIN_CONFIDENCE,
            min_hand_presence_confidence=MIN_CONFIDENCE,
        )
        try:
            self.landmarker = mp_module.tasks.vision.HandLandmarker.create_from_options(options)
        except Exception:
            self.camera.release()    # no dejar la cámara abierta si falla MediaPipe
            raise
        self.thread = HandThread(self.camera, self.landmarker, mp_module)
        self.last_sample = -1
        self.hands, self.rgb, self.stale = [], None, False

    def update(self, control, now):
        """Lee el último resultado y, si es nuevo o se ha quedado viejo,
        actualiza el control."""
        hands, aspect, rgb, sample_id, stale = self.thread.snapshot()
        self.hands, self.rgb, self.stale = hands, rgb, stale
        if sample_id != self.last_sample or stale:
            self.last_sample = sample_id
            control.update(hands, aspect, now)

    def status(self):
        """Problema de la cámara para el HUD, o cadena vacía."""
        if self.error:
            return self.error
        if self.rgb is None:
            return "Cámara sin imagen"
        if self.stale:
            return "Seguimiento retrasado"
        return ""

    def close(self):
        """Para los hilos y libera la cámara y MediaPipe."""
        stopped = self.thread.stop()
        if stopped:
            self.landmarker.close()
            self.camera.release()


class MouseSource:
    """Modo de prueba sin cámara: ratón = posición, rueda = ángulo de la
    pluma, clic izquierdo mantenido = pinza."""

    def __init__(self):
        """Sin estado más allá de la imagen vacía de la vista previa."""
        self.hands, self.rgb, self.error = [], None, ""

    def handle_event(self, event, control=None):
        """La rueda sube o baja la pluma."""
        if event.type == pygame.MOUSEWHEEL and control is not None:
            control.angle = clamp(control.angle - event.y * 0.06, BOOM_UP, BOOM_DOWN)

    def update(self, control, now):
        """La base de la pluma sigue al ratón dentro de su zona."""
        x_min, x_max, y_min, y_max = CRANE_ZONE
        mouse_x, mouse_y = pygame.mouse.get_pos()
        control.detected = True
        control.roll_neutral = 0.0
        control.last_seen = now
        control.target = Vec2d(clamp(mouse_x, x_min, x_max), clamp(mouse_y, y_min, y_max))
        control.fresh_target = True
        control.pinch = bool(pygame.mouse.get_pressed()[0])

    def status(self):
        """El modo ratón no tiene problemas de cámara."""
        return ""

    def close(self):
        """Nada que liberar."""


def ensure_model():
    """Descarga el modelo de MediaPipe si no está junto al programa."""
    if MODEL_PATH.exists():
        return
    print("Descargando el modelo hand_landmarker.task...")
    partial = MODEL_PATH.with_suffix(".download")
    try:
        urlretrieve(MODEL_URL, partial)
        partial.replace(MODEL_PATH)
    except OSError as error:
        partial.unlink(missing_ok=True)
        raise SystemExit(f"No se pudo descargar el modelo: {error}\n"
                         f"Descarga {MODEL_URL} y guárdalo como {MODEL_PATH}") from error


# ---------------------------------------------------------------------------
# 3. OBJETOS DEL MUNDO FÍSICO (Pymunk)
# ---------------------------------------------------------------------------
def highest_angle(base_y):
    """Ángulo más alto de la pluma con la base a la altura base_y para que
    la punta no suba de TIP_TOP (siempre a la vista). Con la zona y los
    límites actuales ya se cumple; esto lo garantiza si se cambian."""
    return -math.asin(clamp((base_y - TIP_TOP) / BOOM_LENGTH, -1.0, 1.0))


def damped_velocity(retained_per_second, max_speed):
    """Función de velocidad de Pymunk con rozamiento propio: el cuerpo
    conserva esa fracción de su velocidad cada segundo (independiente del
    subpaso) y nunca pasa de max_speed. El tope evita el efecto látigo de
    una cadena sacudida con violencia."""
    def velocity_func(body, gravity, damping, dt):
        """Integra la velocidad con gravedad, amortiguación extra y tope."""
        pymunk.Body.update_velocity(body, gravity, damping * retained_per_second ** dt, dt)
        if body.velocity.length > max_speed:
            body.velocity = body.velocity.scale_to_length(max_speed)
    return velocity_func


class Crane:
    """Pluma de la grúa con la cadena y la bola de demolición.

    La pluma es un cuerpo DINÁMICO arrastrado por un cuerpo cinemático de
    control (al que se le da velocidad, no posición) mediante un PivotJoint
    en su base y un GearJoint para el ángulo, ambos con fuerza limitada: la
    pluma tiene masa y nota el tirón de la bola. En coordenadas locales la
    pluma apunta hacia +x y su base (el pivote) está en el origen."""

    def __init__(self, space, base, angle):
        """Crea la pluma en base con el ángulo dado y la cadena colgando."""
        self.space = space
        self.control = pymunk.Body(body_type=pymunk.Body.KINEMATIC)
        self.control.position = base
        self.control.angle = angle
        self.boom = pymunk.Body(BOOM_MASS, pymunk.moment_for_segment(
            BOOM_MASS, (-BOOM_BACK, 0), (BOOM_LENGTH, 0), 8))
        self.boom.position = base
        self.boom.angle = angle
        boom_shape = pymunk.Segment(self.boom, (-BOOM_BACK, 0), (BOOM_LENGTH, 0), 8)
        boom_shape.filter = NO_COLLISION        # la pluma no choca con nada
        self.pivot = pymunk.PivotJoint(self.control, self.boom, (0, 0), (0, 0))
        self.pivot.max_force = BOOM_PIVOT_FORCE
        self.pivot.max_bias = BOOM_PIVOT_BIAS
        self.gear = pymunk.GearJoint(self.control, self.boom, 0.0, 1.0)
        self.gear.max_force = BOOM_GEAR_TORQUE
        self.gear.max_bias = BOOM_GEAR_BIAS
        space.add(self.control, self.boom, boom_shape, self.pivot, self.gear)

        # Cadena: eslabones (cuerpos dinámicos pequeños) colgando del extremo
        self.chain_length = CHAIN_MAX
        segment = CHAIN_MAX / (CHAIN_LINKS + 1)
        tip = self.tip
        self.links = []
        for index in range(CHAIN_LINKS):
            link = pymunk.Body(LINK_MASS, pymunk.moment_for_circle(LINK_MASS, 0, LINK_RADIUS))
            link.position = tip + (0, segment * (index + 1))
            link.velocity_func = damped_velocity(LINK_DAMPING, MAX_CHAIN_SPEED)
            shape = pymunk.Circle(link, LINK_RADIUS)
            shape.filter = NO_COLLISION         # la cadena no choca: no se engancha
            space.add(link, shape)
            self.links.append(link)
        self.ball = pymunk.Body(BALL_MASS, pymunk.moment_for_circle(BALL_MASS, 0, BALL_RADIUS))
        self.ball.position = tip + (0, CHAIN_MAX + BALL_RADIUS)
        self.ball.velocity_func = damped_velocity(BALL_DAMPING, MAX_CHAIN_SPEED)
        self.ball_shape = pymunk.Circle(self.ball, BALL_RADIUS)
        self.ball_shape.collision_type = COLL_BALL
        self.ball_shape.friction = 0.6
        self.ball_shape.elasticity = 0.1
        space.add(self.ball, self.ball_shape)

        # Uniones: un SlideJoint entre nodos consecutivos (la bola se
        # engancha por su parte de arriba). Como una cadena de verdad, tira
        # pero no empuja: si la bola se apoya en el suelo, la cadena se
        # afloja en vez de luchar contra la pluma. Otro SlideJoint de
        # seguridad entre la punta y la bola impide que el conjunto se estire
        # aunque el solver no converja del todo.
        nodes = [(self.boom, (BOOM_LENGTH, 0))] + [(link, (0, 0)) for link in self.links] \
            + [(self.ball, (0, -BALL_RADIUS))]
        self.joints = []
        for (body_a, anchor_a), (body_b, anchor_b) in zip(nodes[:-1], nodes[1:]):
            joint = pymunk.SlideJoint(body_a, body_b, anchor_a, anchor_b, 0, segment)
            self.joints.append(joint)
        self.safety = pymunk.SlideJoint(self.boom, self.ball, (BOOM_LENGTH, 0),
                                        (0, -BALL_RADIUS), 0, CHAIN_MAX)
        space.add(*self.joints, self.safety)

    @property
    def tip(self):
        """Extremo de la pluma, de donde cuelga la cadena."""
        return self.boom.local_to_world((BOOM_LENGTH, 0))

    def follow(self, target, angle, dt):
        """El cuerpo de control recibe la velocidad para llegar a la pose
        pedida en dt, con un tope (una mano no va más rápido y así la cadena
        no da latigazos); la pluma lo sigue a través de las restricciones."""
        velocity = (Vec2d(*target) - self.control.position) / dt
        if velocity.length > MAX_BASE_SPEED:
            velocity = velocity.scale_to_length(MAX_BASE_SPEED)
        self.control.velocity = velocity
        self.control.angular_velocity = clamp((angle - self.control.angle) / dt,
                                              -MAX_BOOM_SPEED, MAX_BOOM_SPEED)

    def hold(self):
        """Sin mano: el control se para y la pluma se queda donde está."""
        self.control.velocity = (0, 0)
        self.control.angular_velocity = 0

    def winch(self, pulling, dt):
        """Cabrestante: con la pinza recoge cadena; sin ella la suelta hasta
        la longitud normal. Cambia la longitud máxima de cada SlideJoint."""
        change = -WINCH_SPEED * dt if pulling else WINCH_SPEED * dt
        self.chain_length = clamp(self.chain_length + change, CHAIN_MIN, CHAIN_MAX)
        segment = self.chain_length / (CHAIN_LINKS + 1)
        for joint in self.joints:
            joint.max = segment
        self.safety.max = self.chain_length

    def chain_points(self):
        """Puntos de la cadena, de la punta de la pluma al gancho de la bola."""
        return ([self.tip] + [link.position for link in self.links]
                + [self.ball.local_to_world((0, -BALL_RADIUS))])

    def apply_wind(self, wind):
        """El viento empuja la bola y los eslabones (aceleración en px/s²)."""
        for body in self.links + [self.ball]:
            body.apply_force_at_local_point((wind * body.mass, 0))


class Block:
    """Bloque de un edificio: un Poly dinámico con la masa y el rozamiento
    de su material. Los bloques objetivo cuentan para el porcentaje del
    nivel; los trozos de una rotura no."""

    def __init__(self, space, center, size, material, angle=0.0, target=True,
                 ground_row=False, born=0.0):
        """Crea el cuerpo y su forma en center con tamaño size (ancho, alto)."""
        self.size = Vec2d(*size)
        self.material = material
        mass = material.density * size[0] * size[1]
        self.body = pymunk.Body(mass, pymunk.moment_for_box(mass, size))
        self.body.position = center
        self.body.angle = angle
        # El radio de 0,5 px redondea las esquinas (contactos más estables);
        # la caja se encoge lo mismo para que el bloque mida exactamente size.
        self.shape = pymunk.Poly.create_box(self.body, (size[0] - 1, size[1] - 1), radius=0.5)
        self.shape.friction = material.friction
        self.shape.elasticity = 0.05
        self.shape.collision_type = COLL_BLOCK
        space.add(self.body, self.shape)
        self.origin = Vec2d(*center)
        self.target = target
        self.ground_row = ground_row      # toca el suelo desde el principio
        self.knocked = False
        self.alive = True
        self.born = born
        self.windows = target and material is not WOOD and size[0] >= 36 and size[1] >= 30

    def can_break(self):
        """Si al partirlo los trozos aún tendrían el tamaño mínimo."""
        return self.size.x / 2 >= MIN_FRAGMENT or self.size.y / 2 >= MIN_FRAGMENT


class ProtectedBuilding:
    """Edificio que no hay que dañar (cuerpo estático con un tipo de
    colisión propio): cuerpo, tejado y cartel."""

    def __init__(self, space, left, width, height, label, color):
        """Crea las formas del edificio en el cuerpo estático del espacio."""
        self.rect = pygame.Rect(left, GROUND_Y - height, width, height)
        self.label = label
        self.color = color
        roof_top = GROUND_Y - height - 34
        self.roof = [(left - 8, GROUND_Y - height), (left + width / 2, roof_top),
                     (left + width + 8, GROUND_Y - height)]
        body_poly = [(left, GROUND_Y), (left, GROUND_Y - height),
                     (left + width, GROUND_Y - height), (left + width, GROUND_Y)]
        self.shapes = [pymunk.Poly(space.static_body, body_poly),
                       pymunk.Poly(space.static_body, self.roof)]
        for shape in self.shapes:
            shape.collision_type = COLL_PROTECTED
            shape.friction = 0.8
        space.add(*self.shapes)
        self.damage = 0
        self.flash = 0.0
        self.last_ball_hit = -1e9
        self.last_debris_hit = -1e9


# --- Niveles ---
def tower(left, columns, rows, materials, block_size):
    """Torre de columns x rows bloques apilados desde el suelo. materials es
    un material o una lista con el de cada piso, de abajo arriba."""
    width, height = block_size
    specs = []
    for row in range(rows):
        material = materials[row] if isinstance(materials, list) else materials
        for column in range(columns):
            center = (left + width * (column + 0.5), GROUND_Y - height * (row + 0.5))
            specs.append((center, block_size, material, row == 0))
    return specs


LEVELS = [
    {
        "name": "Torre de madera",
        "hint": "Balancea la bola moviendo la mano y suéltala contra la torre",
        "blocks": tower(790, 2, 6, WOOD, (46, 40)) + tower(960, 1, 3, WOOD, (46, 40)),
        "protected": [],
        "goal": 0.7, "time": 90, "par": 40, "wind": (0, 0),
    },
    {
        "name": "El hospital en medio",
        "hint": "Recoge cadena con la pinza para pasar la bola por encima del hospital",
        "blocks": tower(700, 2, 5, BRICK, (46, 40)) + tower(970, 2, 6, BRICK, (46, 40)),
        "protected": [(822, 110, 110, "HOSPITAL", (235, 235, 240))],
        "goal": 0.7, "time": 100, "par": 60, "wind": (0, 0),
    },
    {
        "name": "Hormigón con viento",
        "hint": "El hormigón solo se rompe con golpes fuertes. Cuidado con el vecino",
        "blocks": tower(760, 3, 5, CONCRETE, (52, 44)),
        "protected": [(1010, 110, 95, "VECINO", (240, 215, 170))],
        "goal": 0.6, "time": 80, "par": 50, "wind": (90, 60),
    },
    {
        "name": "Rascacielos y guardería",
        "hint": "Pasa por encima de la guardería; el viento cambia de sentido",
        "blocks": tower(870, 3, 7, [CONCRETE, CONCRETE, BRICK, BRICK, BRICK, WOOD, WOOD], (48, 40)),
        "protected": [(715, 95, 85, "GUARDERÍA", (250, 225, 120))],
        "goal": 0.75, "time": 90, "par": 60, "wind": (0, 150),
    },
]


# ---------------------------------------------------------------------------
# 4. JUEGO: niveles, colisiones, rotura, puntuación y menús
# ---------------------------------------------------------------------------
class PinchHold:
    """Gesto del menú: pinza mantenida MENU_HOLD segundos. Hay que verla
    abierta antes de que cuente (no vale la pinza que ya venía cerrada) y
    vuelve a exigirlo tras cada uso. Una pérdida breve de la mano no la
    corta, porque HandControl conserva la pinza durante LOSS_GRACE."""

    def __init__(self):
        """Empieza desarmado: hay que abrir la mano primero."""
        self.armed = False
        self.time = 0.0

    def reset(self):
        """Exige abrir la pinza otra vez antes de contar."""
        self.armed = False
        self.time = 0.0

    @property
    def progress(self):
        """Fracción completada del gesto (0..1) para la barra."""
        return min(1.0, self.time / MENU_HOLD)

    def update(self, control, dt):
        """Devuelve True una sola vez al completar el gesto."""
        if not control.detected:
            self.time = 0.0
            return False
        if not control.pinch:
            self.armed = True
            self.time = 0.0
            return False
        if not self.armed:
            return False
        self.time += dt
        if self.time >= MENU_HOLD:
            self.reset()
            return True
        return False


class Game:
    """Estado del juego: espacio de Pymunk del nivel, grúa, edificios,
    colisiones, puntuación y pantallas (título, juego, resultado, final)."""

    def __init__(self):
        """Empieza en la pantalla de título con el primer nivel de fondo."""
        self.state = "title"
        self.level_index = 0
        self.results = []          # (estrellas, puntos) de cada nivel superado
        self.total_score = 0
        self.menu = PinchHold()
        self.winch_armed = False
        self.shown_target = Vec2d(*CRANE_START)
        self.shown_angle = BOOM_REST
        self.particles = []
        self.popups = []
        self.shake = 0.0
        self.load_level(0)

    # ---------------- Carga del nivel ----------------
    def load_level(self, index):
        """Construye el espacio del nivel index desde cero."""
        self.level_index = index
        self.level = LEVELS[index]
        self.space = pymunk.Space()
        self.space.gravity = (0, GRAVITY)
        self.space.iterations = SPACE_ITERATIONS
        ground = pymunk.Segment(self.space.static_body, (-400, GROUND_Y + 10),
                                (WIDTH + 400, GROUND_Y + 10), 10)
        ground.friction = 1.0
        ground.collision_type = COLL_GROUND
        # Techo invisible justo en el borde superior: la bola (y algún trozo
        # lanzado muy alto) rebota en él y nunca sale de la pantalla.
        ceiling = pymunk.Segment(self.space.static_body, (-400, CEILING_Y - 10),
                                 (WIDTH + 400, CEILING_Y - 10), 10)
        ceiling.friction = 0.3
        self.space.add(ground, ceiling)
        # La grúa empieza siempre en su pose inicial, lejos de los edificios
        # (la bola nunca aparece dentro de un bloque); luego va hacia la mano.
        self.shown_target = Vec2d(*CRANE_START)
        self.shown_angle = BOOM_REST
        self.crane = Crane(self.space, self.shown_target, self.shown_angle)
        self.blocks = []
        self.block_of = {}
        self.fragments = []
        self.sim_time = 0.0
        for center, size, material, ground_row in self.level["blocks"]:
            self._add_block(Block(self.space, center, size, material,
                                  ground_row=ground_row, born=-1.0))
        self.protected = [ProtectedBuilding(self.space, *spec) for spec in self.level["protected"]]
        self.targets = sum(1 for block in self.blocks if block.target)
        self.knocked = 0
        self.damage = 0
        self.elapsed = 0.0
        self.goal_time = None
        self.wind = 0.0
        self.pending_breaks = {}
        self.to_remove = []
        self.damaged_pairs = set()
        self.level_score = 0
        self.level_stars = 0
        self.success = False
        self.winch_armed = False
        self.needs_recenter = True
        self.attached = False        # la grúa espera a que la mano llegue a ella
        self._register_collisions()

    def _add_block(self, block):
        """Añade un bloque a las listas del juego."""
        self.blocks.append(block)
        self.block_of[block.shape] = block
        if not block.target:
            self.fragments.append(block)

    # ---------------- Colisiones ----------------
    def _register_collisions(self):
        """Registra los manejadores de colisión entre tipos propios."""
        space = self.space
        space.on_collision(COLL_BALL, COLL_BLOCK, post_solve=self._ball_hits_block)
        space.on_collision(COLL_BLOCK, COLL_BLOCK, post_solve=self._block_hits_block)
        space.on_collision(COLL_BLOCK, COLL_GROUND, begin=self._block_lands,
                           post_solve=self._block_hits_ground)
        space.on_collision(COLL_BALL, COLL_PROTECTED, begin=self._ball_hits_protected)
        space.on_collision(COLL_BLOCK, COLL_PROTECTED, begin=self._debris_hits_protected)

    @property
    def scoring(self):
        """Solo cuentan derribos y daños mientras se juega un nivel."""
        return self.state == "playing"

    def _queue_break(self, block, impulse, point, factor=1.0):
        """Apunta la rotura de un bloque si el impulso supera su umbral. Los
        cambios en el espacio se hacen después del step, nunca aquí."""
        if block is None or not block.alive or block in self.pending_breaks:
            return
        if self.sim_time - block.born < BREAK_COOLDOWN or not block.can_break():
            return
        if impulse >= block.material.threshold * factor:
            self.pending_breaks[block] = point

    def _ball_hits_block(self, arbiter, space, data):
        """post_solve bola / bloque: rotura por impulso y polvo del golpe."""
        block = self.block_of.get(arbiter.shapes[1])
        impulse = arbiter.total_impulse.length
        points = arbiter.contact_point_set.points
        point = points[0].point_b if points else self.crane.ball.position
        if arbiter.is_first_contact and impulse > 300:
            self._dust(point, block.material.color if block else STEEL, int(min(25, impulse / 120)))
            self.shake = max(self.shake, min(0.35, impulse / 12000))
        self._queue_break(block, impulse, point)

    def _block_hits_block(self, arbiter, space, data):
        """post_solve bloque / bloque: los escombros pesados también rompen."""
        impulse = arbiter.total_impulse.length
        points = arbiter.contact_point_set.points
        if not points:
            return
        for shape in arbiter.shapes:
            self._queue_break(self.block_of.get(shape), impulse, points[0].point_a, DEBRIS_FACTOR)

    def _block_hits_ground(self, arbiter, space, data):
        """post_solve bloque / suelo: una caída fuerte rompe el bloque."""
        points = arbiter.contact_point_set.points
        if points:
            self._queue_break(self.block_of.get(arbiter.shapes[0]),
                              arbiter.total_impulse.length, points[0].point_a, DEBRIS_FACTOR)

    def _block_lands(self, arbiter, space, data):
        """begin bloque / suelo: un bloque objetivo que no empezó en el suelo
        y lo toca cuenta como derribado (solo una vez)."""
        block = self.block_of.get(arbiter.shapes[0])
        if block is not None and block.target and not block.ground_row:
            self._knock(block)

    def _ball_hits_protected(self, arbiter, space, data):
        """begin bola / protegido: daño colateral, como mucho uno por segundo."""
        building = self._building_of(arbiter.shapes[1])
        if building is None or self.sim_time - building.last_ball_hit < PROTECTED_COOLDOWN:
            return
        building.last_ball_hit = self.sim_time
        self._damage(building, self.crane.ball.position)

    def _debris_hits_protected(self, arbiter, space, data):
        """begin escombro / protegido: cada bloque daña cada edificio una sola
        vez, solo si llega con velocidad (no si roza al asentarse) y, como un
        derrumbe trae muchos trozos a la vez, como mucho un daño cada
        DEBRIS_COOLDOWN segundos."""
        block = self.block_of.get(arbiter.shapes[0])
        building = self._building_of(arbiter.shapes[1])
        if block is None or building is None or (block, building) in self.damaged_pairs:
            return
        if block.body.velocity.length < DEBRIS_HIT_SPEED:
            return
        self.damaged_pairs.add((block, building))
        if self.sim_time - building.last_debris_hit < DEBRIS_COOLDOWN:
            return
        building.last_debris_hit = self.sim_time
        self._damage(building, block.body.position)

    def _building_of(self, shape):
        """Edificio protegido al que pertenece una forma."""
        return next((building for building in self.protected if shape in building.shapes), None)

    def _damage(self, building, position):
        """Resta puntos por dañar un edificio protegido."""
        building.flash = 0.5
        building.damage += 1
        if self.scoring:
            self.damage += 1
            self._popup(f"-{DAMAGE_PENALTY} ¡{building.label.capitalize()}!", position, RED)
        self._dust(position, (230, 90, 80), 10)

    def _knock(self, block):
        """Marca un bloque objetivo como derribado."""
        if block.knocked or not block.target:
            return
        block.knocked = True
        if self.scoring:
            self.knocked += 1
            self._popup(f"+{POINTS_PER_BLOCK}", block.body.position, GOLD)

    # ---------------- Rotura ----------------
    def _break_block(self, block, point):
        """Sustituye un bloque por 2 o 4 trozos que lo cubren exactamente,
        con la velocidad que tenía en cada punto y un pequeño empujón hacia
        fuera del impacto. Un bloque objetivo roto cuenta como derribado."""
        columns = 2 if block.size.x / 2 >= MIN_FRAGMENT else 1
        rows = 2 if block.size.y / 2 >= MIN_FRAGMENT else 1
        piece = Vec2d(block.size.x / columns, block.size.y / rows)
        body = block.body
        self._remove_block(block)
        if block.target:
            self._knock(block)
        for column in range(columns):
            for row in range(rows):
                local = Vec2d(-block.size.x / 2 + piece.x * (column + 0.5),
                              -block.size.y / 2 + piece.y * (row + 0.5))
                center = body.local_to_world(local)
                away = center - point
                kick = away.normalized() * FRAGMENT_KICK if away.length > 1e-3 else Vec2d(0, 0)
                fragment = Block(self.space, center, (piece.x - 1, piece.y - 1), block.material,
                                 angle=body.angle, target=False, born=self.sim_time)
                fragment.body.velocity = body.velocity_at_world_point(center) + kick
                fragment.body.angular_velocity = body.angular_velocity
                self._add_block(fragment)
        self._dust(body.position, block.material.color, 18)
        self._dust(body.position, (200, 190, 170), 12)
        self.shake = max(self.shake, 0.2)
        while len(self.fragments) > MAX_FRAGMENTS:
            oldest = self.fragments[0]
            self._dust(oldest.body.position, (200, 190, 170), 4)
            self._remove_block(oldest)

    def _remove_block(self, block):
        """Quita un bloque del espacio y de las listas."""
        if not block.alive:
            return
        block.alive = False
        self.space.remove(block.body, block.shape)
        self.blocks.remove(block)
        del self.block_of[block.shape]
        if block in self.fragments:
            self.fragments.remove(block)

    def _apply_space_changes(self):
        """Roturas y bloques fuera de la zona: se aplican tras cada step."""
        for block, point in list(self.pending_breaks.items()):
            if block.alive:
                self._break_block(block, point)
        self.pending_breaks.clear()
        for block in self.blocks[:]:
            position = block.body.position
            if position.x < -60 or position.x > WIDTH + 60 or position.y > HEIGHT + 60:
                self._knock(block)
                self._remove_block(block)

    # ---------------- Efectos ----------------
    def _dust(self, position, color, count):
        """Partículas de polvo y esquirlas en position."""
        for _ in range(count):
            angle = random.uniform(0, 2 * math.pi)
            velocity = Vec2d(math.cos(angle), math.sin(angle) - 0.6) * random.uniform(40, 260)
            self.particles.append([Vec2d(*position), velocity, 1.0, color, random.uniform(2, 6)])

    def _popup(self, text, position, color):
        """Texto flotante (puntos, avisos)."""
        self.popups.append([text, Vec2d(*position) + (0, -30), 1.6, color])

    def _update_effects(self, dt):
        """Mueve y apaga las partículas y los textos flotantes."""
        for particle in self.particles:
            particle[1] += (self.wind * 0.5 * dt, 300 * dt)
            particle[0] += particle[1] * dt
            particle[2] -= dt * 1.2
        self.particles = [particle for particle in self.particles if particle[2] > 0][-400:]
        for popup in self.popups:
            popup[1] += (0, -35 * dt)
            popup[2] -= dt
        self.popups = [popup for popup in self.popups if popup[2] > 0]
        for building in self.protected:
            building.flash = max(0.0, building.flash - dt)
        self.shake = max(0.0, self.shake - dt)

    # ---------------- Lógica por fotograma ----------------
    @property
    def progress(self):
        """Fracción de bloques objetivo derribados."""
        return self.knocked / self.targets if self.targets else 1.0

    @property
    def time_left(self):
        """Segundos que quedan del nivel."""
        return max(0.0, self.level["time"] - self.elapsed)

    def update(self, control, dt, menu_key=False):
        """Avanza un fotograma: control de la grúa, física, reglas y menús.
        menu_key = se ha pulsado Intro o espacio (alternativa a la pinza)."""
        self._update_menu(control, dt, menu_key)
        self._drive_crane(control, dt)
        base_wind, gust = self.level["wind"]
        self.wind = base_wind + gust * math.sin(self.sim_time * 0.45) if self.state != "title" else 0.0

        steps = max(1, math.ceil(dt / PHYSICS_STEP - 1e-9))
        for _ in range(steps):
            self.crane.apply_wind(self.wind)
            self.space.step(dt / steps)
            self.sim_time += dt / steps
            self._apply_space_changes()

        for block in self.blocks:
            # La planta baja no puede «caer al suelo»: cuenta si vuelca o se desplaza
            if block.target and block.ground_row and not block.knocked:
                moved = (block.body.position - block.origin).length > block.size.x
                if moved or abs(block.body.angle) > TILT_KNOCKED:
                    self._knock(block)
        if self.state == "playing":
            self._update_level(dt)
        self._update_effects(dt)

    def _drive_crane(self, control, dt):
        """La pose pedida por la mano se desliza en cada fotograma (los
        resultados de MediaPipe llegan a saltos) y se pasa a la grúa."""
        if self.needs_recenter:
            control.recenter(CRANE_START)
            self.needs_recenter = False
        elif not self.attached and control.detected and control.fresh_target:
            # Si la zona de la mano no cabe donde haría falta, la grúa no sale
            # hacia ella: la bola golpearía los edificios sin que nadie juegue
            away = Vec2d(*control.target) - CRANE_START
            self.attached = away.length < ATTACH_DISTANCE
        if control.detected and self.attached:
            follow = 1 - math.exp(-dt / SHOWN_SMOOTHING)
            change = Vec2d(*control.target) - self.shown_target
            angle = clamp(control.angle, max(BOOM_UP, highest_angle(self.shown_target.y)), BOOM_DOWN)
            turn = angle - self.shown_angle
            if control.soft and (change.length > 12 or abs(turn) > 0.05):
                # Al empezar un nivel o volver la mano, la grúa se acerca
                # despacio: un latigazo de la bola derribaría por sí solo
                if change.length > SOFT_SPEED * dt:
                    change = change.scale_to_length(SOFT_SPEED * dt)
                self.shown_target += change
                self.shown_angle += clamp(turn, -SOFT_TURN * dt, SOFT_TURN * dt)
            else:
                control.soft = False
                self.shown_target += change * follow
                self.shown_angle += turn * follow
            self.crane.follow(self.shown_target, self.shown_angle, dt)
        else:
            self.crane.hold()
        # Cabrestante: solo con una pinza nueva (no la que venía del menú)
        if control.detected and not control.pinch:
            self.winch_armed = True
        pulling = self.winch_armed and control.detected and control.pinch and self.state == "playing"
        self.crane.winch(pulling, dt)

    def _update_level(self, dt):
        """Tiempo, objetivo y fin del nivel."""
        self.elapsed += dt
        if self.goal_time is None and self.progress >= self.level["goal"]:
            self.goal_time = self.elapsed
            self._popup("¡Objetivo cumplido!", (WIDTH / 2, 200), GOLD)
        settled = self.goal_time is not None and self.elapsed - self.goal_time >= LEVEL_SETTLE
        everything = self.knocked >= self.targets
        if settled or everything or self.time_left <= 0:
            self._finish_level()

    def _finish_level(self):
        """Calcula puntos y estrellas y pasa a la pantalla de resultado."""
        self.success = self.progress >= self.level["goal"]
        score = self.knocked * POINTS_PER_BLOCK - self.damage * DAMAGE_PENALTY
        if self.success:
            score += int(self.time_left * POINTS_PER_SECOND)
            finish = self.goal_time if self.goal_time is not None else self.elapsed
            self.level_stars = 1 + (self.damage == 0) + (finish <= self.level["par"])
        else:
            self.level_stars = 0
        self.level_score = max(0, score)
        self.state = "result"
        self.menu.reset()

    def _update_menu(self, control, dt, menu_key):
        """Pinza mantenida (o Intro) en las pantallas de título, resultado y
        final: empezar, siguiente nivel o reintentar."""
        if self.state == "playing":
            return
        if not (self.menu.update(control, dt) or menu_key):
            return
        if self.state == "title":
            self.results = []
            self.total_score = 0
            self._start(0)
        elif self.state == "result":
            if not self.success:
                self._start(self.level_index)
            else:
                self.results.append((self.level_stars, self.level_score))
                self.total_score += self.level_score
                if self.level_index + 1 < len(LEVELS):
                    self._start(self.level_index + 1)
                else:
                    self.state = "final"
                    self.menu.reset()
        elif self.state == "final":
            self.state = "title"
            self.menu.reset()
            self.load_level(0)

    def _start(self, index):
        """Empieza (o reintenta) el nivel index."""
        self.load_level(index)
        self.state = "playing"
        self.menu.reset()

    def retry(self):
        """Reinicia el nivel actual (tecla R)."""
        if self.state in ("playing", "result"):
            self._start(self.level_index)


# ---------------------------------------------------------------------------
# 5. DIBUJO (pygame)
# ---------------------------------------------------------------------------
class Renderer:
    """Dibuja la obra, la grúa, los edificios, el HUD y las pantallas."""

    def __init__(self, screen):
        """Prepara fuentes y el fondo fijo."""
        self.screen = screen
        fonts = "liberationsans,dejavusans,arial"
        self.font = pygame.font.SysFont(fonts, 22, bold=True)
        self.small = pygame.font.SysFont(fonts, 17)
        self.sign_font = pygame.font.SysFont(fonts, 15, bold=True)
        self.big = pygame.font.SysFont(fonts, 56, bold=True)
        self.title_font = pygame.font.SysFont(fonts, 42, bold=True)
        self.medium = pygame.font.SysFont(fonts, 30, bold=True)
        self.background = self._background()
        self.debug = False

    def _background(self):
        """Cielo, sol, nubes, ciudad lejana y suelo de la obra."""
        surface = pygame.Surface((WIDTH, HEIGHT))
        top, bottom = (95, 160, 225), (205, 228, 245)
        for row in range(HEIGHT):
            mix = row / HEIGHT
            color = [int(top[i] * (1 - mix) + bottom[i] * mix) for i in range(3)]
            pygame.draw.line(surface, color, (0, row), (WIDTH, row))
        pygame.draw.circle(surface, (255, 240, 180), (980, 110), 46)
        pygame.draw.circle(surface, (255, 250, 220), (980, 110), 36)
        rng = random.Random(7)
        for cloud_x, cloud_y in ((380, 215), (640, 115), (840, 175), (1150, 230)):
            for _ in range(6):
                pygame.draw.ellipse(surface, (245, 248, 252),
                                    (cloud_x + rng.randint(-50, 50), cloud_y + rng.randint(-12, 12),
                                     rng.randint(60, 110), rng.randint(26, 40)))
        # Ciudad lejana: siluetas pálidas para que no compitan con los bloques
        skyline_x = 0
        while skyline_x < WIDTH:
            width = rng.randint(40, 90)
            height = rng.randint(60, 200)
            pygame.draw.rect(surface, (176, 194, 214), (skyline_x, GROUND_Y - height, width, height))
            for window_y in range(GROUND_Y - height + 10, GROUND_Y - 10, 18):
                for window_x in range(skyline_x + 8, skyline_x + width - 10, 14):
                    if rng.random() < 0.6:
                        pygame.draw.rect(surface, (196, 211, 228), (window_x, window_y, 6, 8))
            skyline_x += width + rng.randint(4, 20)
        # Suelo de tierra con una franja de obra
        pygame.draw.rect(surface, (140, 105, 70), (0, GROUND_Y, WIDTH, HEIGHT - GROUND_Y))
        pygame.draw.rect(surface, (110, 82, 55), (0, GROUND_Y, WIDTH, 6))
        for stripe_x in range(0, WIDTH, 40):
            stripe = [(stripe_x, HEIGHT - 14), (stripe_x + 20, HEIGHT - 14),
                      (stripe_x + 34, HEIGHT), (stripe_x + 14, HEIGHT)]
            pygame.draw.polygon(surface, (240, 190, 40), stripe)
        for _ in range(60):
            pygame.draw.circle(surface, (120, 90, 60),
                               (rng.randint(0, WIDTH), rng.randint(GROUND_Y + 10, HEIGHT - 20)), 2)
        return surface

    def draw(self, game, control, source):
        """Dibuja un fotograma completo."""
        screen = self.screen
        offset = Vec2d(0, 0)
        if game.shake > 0:
            offset = Vec2d(random.uniform(-1, 1), random.uniform(-1, 1)) * 14 * game.shake
        screen.blit(self.background, offset)
        for building in game.protected:
            self._draw_protected(building, offset)
        self._draw_vehicle(game.crane, offset)
        for block in game.blocks:
            self._draw_block(block, offset)
        self._draw_crane(game.crane, offset)
        for position, _, life, color, size in game.particles:
            pygame.draw.circle(screen, color, position + offset, max(1, int(size * life)))
        for text, position, life, color in game.popups:
            self._outlined(text, self.font, color, position, alpha=int(255 * min(1, life)))
        if self.debug:
            self._draw_debug(game, control)
        self._draw_hud(game, control, source)
        self._draw_camera(game, source, control)
        if game.state == "title":
            self._draw_title(game)
        elif game.state == "result":
            self._draw_result(game)
        elif game.state == "final":
            self._draw_final(game)

    # --- Mundo ---
    def _draw_vehicle(self, crane, offset):
        """Grúa telescópica: orugas en el suelo y mástil hasta la base de la pluma."""
        screen = self.screen
        base = crane.boom.position + offset
        ground = GROUND_Y + offset.y
        center_x = base.x
        # Orugas y cabina
        pygame.draw.rect(screen, (50, 50, 55), (center_x - 70, ground - 26, 140, 26), border_radius=12)
        for wheel_x in range(-55, 60, 22):
            pygame.draw.circle(screen, (110, 110, 115), (int(center_x + wheel_x), int(ground - 13)), 8)
        pygame.draw.rect(screen, CRANE_DARK, (center_x - 62, ground - 70, 124, 46), border_radius=6)
        pygame.draw.rect(screen, CRANE_YELLOW, (center_x - 59, ground - 67, 118, 40), border_radius=5)
        pygame.draw.rect(screen, (150, 210, 240), (center_x + 18, ground - 62, 32, 22), border_radius=3)
        # Mástil telescópico (celosía) de la cabina a la base de la pluma
        top = base.y
        pygame.draw.rect(screen, CRANE_DARK, (center_x - 15, top, 30, ground - 66 - top))
        pygame.draw.rect(screen, CRANE_YELLOW, (center_x - 12, top, 24, ground - 66 - top))
        step = 22
        rung = top
        while rung + step < ground - 66:
            pygame.draw.line(screen, CRANE_DARK, (center_x - 12, rung), (center_x + 12, rung + step), 2)
            pygame.draw.line(screen, CRANE_DARK, (center_x + 12, rung + step),
                             (center_x - 12, rung + step), 1)
            rung += step

    def _draw_crane(self, crane, offset):
        """Pluma de celosía, contrapeso, cadena y bola."""
        screen = self.screen
        boom = crane.boom

        def world(local):
            """Punto local de la pluma en pantalla."""
            return boom.local_to_world(local) + offset

        # Celosía: cordón superior e inferior con diagonales
        upper = [world((x, -9 + 5 * x / BOOM_LENGTH)) for x in (-BOOM_BACK, BOOM_LENGTH)]
        lower = [world((x, 9 - 5 * x / BOOM_LENGTH)) for x in (-BOOM_BACK, BOOM_LENGTH)]
        outline = [upper[0], upper[1], lower[1], lower[0]]
        pygame.draw.polygon(screen, CRANE_DARK, outline)
        inner = [world((-BOOM_BACK + 3, -6)), world((BOOM_LENGTH - 3, -2)),
                 world((BOOM_LENGTH - 3, 2)), world((-BOOM_BACK + 3, 6))]
        pygame.draw.polygon(screen, CRANE_YELLOW, inner)
        for x in range(-BOOM_BACK + 10, BOOM_LENGTH - 10, 24):
            pygame.draw.line(screen, CRANE_DARK, world((x, -6)), world((x + 12, 6)), 2)
            pygame.draw.line(screen, CRANE_DARK, world((x + 12, 6)), world((x + 24, -6)), 2)
        # Contrapeso y pivote
        weight = [world(p) for p in ((-BOOM_BACK - 6, -16), (-BOOM_BACK + 30, -16),
                                     (-BOOM_BACK + 30, 16), (-BOOM_BACK - 6, 16))]
        pygame.draw.polygon(screen, (70, 72, 80), weight)
        pygame.draw.polygon(screen, DARK, weight, 2)
        pygame.draw.circle(screen, DARK, world((0, 0)), 9)
        pygame.draw.circle(screen, (200, 200, 205), world((0, 0)), 4)
        tip = world((BOOM_LENGTH, 0))
        pygame.draw.circle(screen, DARK, tip, 8)
        pygame.draw.circle(screen, (180, 180, 185), tip, 4)
        # Cadena: eslabones alternos entre los nodos
        points = [point + offset for point in crane.chain_points()]
        for start, end in zip(points[:-1], points[1:]):
            pygame.draw.line(screen, (55, 55, 60), start, end, 5)
            pygame.draw.line(screen, (165, 165, 172), start, end, 2)
            middle = (start + end) / 2
            pygame.draw.circle(screen, (60, 60, 66), middle, 4, 2)
        for point in points[1:-1]:
            pygame.draw.circle(screen, (60, 60, 66), point, 5)
            pygame.draw.circle(screen, (175, 175, 180), point, 3)
        # Bola con gancho y brillo
        ball = crane.ball.position + offset
        hook = points[-1]
        pygame.draw.circle(screen, (60, 60, 66), hook, 6, 3)
        pygame.draw.circle(screen, (20, 20, 24), ball, BALL_RADIUS + 2)
        pygame.draw.circle(screen, (58, 58, 64), ball, BALL_RADIUS)
        mark = ball + Vec2d(BALL_RADIUS * 0.55, 0).rotated(crane.ball.angle)
        pygame.draw.circle(screen, (40, 40, 45), mark, 4)
        pygame.draw.circle(screen, (125, 125, 135), ball + (-8, -9), 7)

    def _draw_block(self, block, offset):
        """Bloque con el color de su material, ventanas y vetas."""
        body = block.body
        points = [body.local_to_world(vertex) + offset for vertex in block.shape.get_vertices()]
        material = block.material
        pygame.draw.polygon(self.screen, material.color, points)
        pygame.draw.polygon(self.screen, material.dark, points, 2)
        half = block.size / 2

        def world(local_x, local_y):
            """Punto local del bloque en pantalla."""
            return body.local_to_world((local_x, local_y)) + offset

        if block.windows:
            window = [world(-half.x * 0.5, -half.y * 0.45), world(half.x * 0.5, -half.y * 0.45),
                      world(half.x * 0.5, half.y * 0.45), world(-half.x * 0.5, half.y * 0.45)]
            pygame.draw.polygon(self.screen, (170, 215, 240), window)
            pygame.draw.polygon(self.screen, (235, 235, 235), window, 2)
            pygame.draw.line(self.screen, (235, 235, 235), world(0, -half.y * 0.45),
                             world(0, half.y * 0.45), 2)
        elif material is WOOD and block.size.x > 20:
            for fraction in (-0.3, 0.25):
                pygame.draw.line(self.screen, material.dark, world(-half.x * 0.8, half.y * fraction),
                                 world(half.x * 0.8, half.y * fraction), 1)
        elif material is BRICK and block.size.y > 16:
            pygame.draw.line(self.screen, material.dark, world(-half.x, 0), world(half.x, 0), 1)

    def _draw_protected(self, building, offset):
        """Edificio protegido con tejado, ventanas, cartel y grietas."""
        screen = self.screen
        rect = building.rect.move(offset.x, offset.y)
        pygame.draw.rect(screen, building.color, rect)
        pygame.draw.rect(screen, DARK, rect, 2)
        roof = [Vec2d(*point) + offset for point in building.roof]
        pygame.draw.polygon(screen, (170, 60, 50), roof)
        pygame.draw.polygon(screen, DARK, roof, 2)
        for row in range(rect.top + 34, rect.bottom - 30, 32):
            for column in range(rect.left + 12, rect.right - 22, 30):
                pygame.draw.rect(screen, (150, 200, 230), (column, row, 18, 18))
                pygame.draw.rect(screen, DARK, (column, row, 18, 18), 1)
        door = pygame.Rect(0, 0, 22, 32)
        door.midbottom = rect.midbottom
        pygame.draw.rect(screen, (110, 70, 40), door)
        # Cartel
        text = self.sign_font.render(building.label, True, WHITE)
        plate = text.get_rect(center=(rect.centerx, rect.top + 14)).inflate(12, 6)
        plate_color = (200, 40, 40) if building.label == "HOSPITAL" else (40, 110, 190)
        pygame.draw.rect(screen, plate_color, plate, border_radius=4)
        pygame.draw.rect(screen, WHITE, plate, 1, border_radius=4)
        screen.blit(text, text.get_rect(center=plate.center))
        if building.label == "HOSPITAL":
            cross = Vec2d(rect.centerx, roof[1].y + 22)
            pygame.draw.rect(screen, WHITE, (cross.x - 9, cross.y - 9, 18, 18))
            pygame.draw.rect(screen, (210, 30, 30), (cross.x - 7, cross.y - 2, 14, 4))
            pygame.draw.rect(screen, (210, 30, 30), (cross.x - 2, cross.y - 7, 4, 14))
        # Grietas, más cuanto más daño
        rng = random.Random(building.label)
        for _ in range(min(building.damage, 6)):
            start = Vec2d(rng.uniform(rect.left + 5, rect.right - 5),
                          rng.uniform(rect.top + 25, rect.bottom - 10))
            points = [start]
            for _ in range(3):
                points.append(points[-1] + (rng.uniform(-14, 14), rng.uniform(6, 14)))
            pygame.draw.lines(screen, DARK, False, points, 2)
        if building.flash > 0:
            overlay = pygame.Surface(rect.size, pygame.SRCALPHA)
            overlay.fill((255, 40, 40, int(220 * building.flash)))
            screen.blit(overlay, rect)

    def _draw_debug(self, game, control):
        """Cuerpo de control, objetivo de la mano y uniones."""
        crane = game.crane
        pygame.draw.circle(self.screen, RED, crane.control.position, 8, 2)
        pygame.draw.circle(self.screen, GREEN, control.target, 5, 2)
        end = crane.control.position + Vec2d(60, 0).rotated(crane.control.angle)
        pygame.draw.line(self.screen, RED, crane.control.position, end, 2)
        x_min, x_max, y_min, y_max = CRANE_ZONE
        pygame.draw.rect(self.screen, GREEN, (x_min, y_min, x_max - x_min, y_max - y_min), 1)
        info = (f"pluma {math.degrees(crane.boom.angle):.0f}º  cadena {crane.chain_length:.0f}  "
                f"bola {crane.ball.velocity.length:.0f} px/s  cuerpos {len(game.space.bodies)}  "
                f"pinza {getattr(control, 'pinch_value', 0):.2f}")
        self._outlined(info, self.small, WHITE, (WIDTH / 2, 150))

    # --- Interfaz ---
    def _outlined(self, text, font, color, center, alpha=255):
        """Texto centrado con contorno oscuro, legible sobre cualquier fondo."""
        surface = font.render(text, True, color)
        shadow = font.render(text, True, DARK)
        if alpha < 255:
            surface.set_alpha(alpha)
            shadow.set_alpha(alpha)
        rect = surface.get_rect(center=(int(center[0]), int(center[1])))
        for dx, dy in ((-2, 0), (2, 0), (0, -2), (0, 2)):
            self.screen.blit(shadow, rect.move(dx, dy))
        self.screen.blit(surface, rect)

    def _panel(self, rect, alpha=190):
        """Rectángulo oscuro semitransparente para el HUD."""
        panel = pygame.Surface(rect.size, pygame.SRCALPHA)
        pygame.draw.rect(panel, (20, 24, 32, alpha), panel.get_rect(), border_radius=10)
        self.screen.blit(panel, rect)

    def _status_message(self, game, control, source):
        """Mensaje de estado de la cámara y la mano, o la pista del nivel."""
        problem = source.status()
        if problem:
            return f"Problema de cámara: {problem}", (255, 150, 140)
        if not control.detected:
            return "Sin mano: enseña la palma a la cámara", (255, 150, 140)
        if control.calibrating:
            return "Calibrando: deja la mano en su postura natural un momento", GOLD
        if game.state == "playing":
            if not game.attached:
                return "Lleva la mano hacia la grúa para cogerla", GOLD
            if control.pinch and game.winch_armed:
                return "Recogiendo cadena...", GOLD
            return game.level["hint"], WHITE
        return "", WHITE

    def _draw_hud(self, game, control, source):
        """Consola en la franja del suelo (debajo de todo lo físico, así que
        nunca tapa la grúa, la bola ni los edificios): nivel, tiempo y daños a
        la izquierda; estado y progreso en el centro; viento y cadena a la
        derecha."""
        screen = self.screen
        level = game.level
        if game.state == "final":
            return
        band = pygame.Rect(0, GROUND_Y + 4, WIDTH, HEIGHT - GROUND_Y - 4)
        self._panel(band.inflate(-8, -4), 215)
        line_1, line_2 = band.top + 4, band.top + 28
        message, color = self._status_message(game, control, source)
        if message:
            text = self.small.render(message, True, color)
            screen.blit(text, text.get_rect(midtop=(700, line_1 + 2)))
        if game.state == "title":
            return
        # Izquierda: nivel, tiempo, daños y total
        title = f"Nivel {game.level_index + 1}: {level['name']}"
        screen.blit(self.font.render(title, True, GOLD), (16, line_1))
        stats = f"Tiempo {game.time_left:3.0f} s    Daños {game.damage}    Total {game.total_score}"
        screen.blit(self.small.render(stats, True, WHITE), (16, line_2 + 2))
        # Centro: barra de derribo con la marca de la meta
        bar = pygame.Rect(470, line_2 + 4, 220, 14)
        pygame.draw.rect(screen, (60, 64, 75), bar, border_radius=5)
        fill = bar.copy()
        fill.width = int(bar.width * game.progress)
        pygame.draw.rect(screen, GREEN if game.progress >= level["goal"] else GOLD, fill, border_radius=5)
        goal_x = bar.x + bar.width * level["goal"]
        pygame.draw.line(screen, WHITE, (goal_x, bar.y - 3), (goal_x, bar.bottom + 3), 3)
        progress = (f"{game.progress * 100:.0f} % (meta {level['goal'] * 100:.0f} %)   "
                    f"{game.knocked}/{game.targets} bloques")
        screen.blit(self.small.render(progress, True, WHITE), (bar.right + 10, line_2 + 2))
        # Derecha: viento y cadena
        if level["wind"] != (0, 0):
            screen.blit(self.small.render("Viento", True, WHITE), (1110, line_1 + 2))
            length = clamp(game.wind * 0.4, -45, 45)
            center = Vec2d(1215, line_1 + 12)
            pygame.draw.line(screen, (120, 200, 255), center - (length / 2, 0), center + (length / 2, 0), 5)
            if abs(length) > 4:
                direction = 1 if length > 0 else -1
                head = center + (length / 2, 0)
                arrow = [head + (10 * direction, 0), head + (0, -7), head + (0, 7)]
                pygame.draw.polygon(screen, (120, 200, 255), arrow)
        fraction = (game.crane.chain_length - CHAIN_MIN) / (CHAIN_MAX - CHAIN_MIN)
        screen.blit(self.small.render("Cadena", True, WHITE), (1110, line_2 + 2))
        chain_bar = pygame.Rect(1180, line_2 + 5, 84, 13)
        pygame.draw.rect(screen, (60, 64, 75), chain_bar, border_radius=4)
        pygame.draw.rect(screen, (170, 175, 185),
                         (chain_bar.x, chain_bar.y, int(chain_bar.width * fraction), chain_bar.height),
                         border_radius=4)

    def _draw_camera(self, game, source, control):
        """Miniatura de la webcam con el esqueleto de la mano, arriba a la
        derecha. Si la bola o la cadena pasan por detrás, se vuelve casi
        transparente para no taparlas."""
        if isinstance(source, MouseSource):
            return
        width, height = 200, 150
        frame = pygame.Rect(WIDTH - width - 16, 8, width + 8, height + 8)
        surface = pygame.Surface(frame.size)
        surface.fill(DARK)
        left, top = 4, 4
        rgb = source.rgb
        if rgb is None:
            text = self.small.render("Sin imagen", True, CREAM)
            surface.blit(text, text.get_rect(center=(left + width / 2, top + height / 2)))
        else:
            camera_height, camera_width = rgb.shape[:2]
            scale = min(width / camera_width, height / camera_height)
            image_width = max(1, round(camera_width * scale))
            image_height = max(1, round(camera_height * scale))
            image_x = left + (width - image_width) // 2
            image_y = top + (height - image_height) // 2
            thumbnail = cv2.flip(cv2.resize(rgb, (image_width, image_height),
                                            interpolation=cv2.INTER_AREA), 1)
            surface.blit(pygame.image.frombuffer(thumbnail.tobytes(), (image_width, image_height), "RGB"),
                         (image_x, image_y))
            if control.box.placed and control.detected:
                zone = pygame.Rect(image_x + round(control.box.left * image_width),
                                   image_y + round(control.box.top * image_height),
                                   round(HAND_BOX[0] * image_width), round(HAND_BOX[1] * image_height))
                pygame.draw.rect(surface, (120, 220, 120), zone, 1)
            for index, (hand, _) in enumerate(source.hands):
                color = GOLD if index == control.hand_index else (170, 170, 170)
                points = [(image_x + round(clamp(1 - point.x, 0, 1) * (image_width - 1)),
                           image_y + round(clamp(point.y, 0, 1) * (image_height - 1))) for point in hand]
                for chain in HAND_CHAINS:
                    pygame.draw.lines(surface, color, False, [points[i] for i in chain], 2)
                for number, point in enumerate(points):
                    pinch_tip = number in (THUMB_TIP, INDEX_TIP)
                    pygame.draw.circle(surface, RED if pinch_tip and control.pinch else color, point,
                                       4 if pinch_tip else 2)
        ball = game.crane.ball.position
        ball_rect = pygame.Rect(ball.x - BALL_RADIUS, ball.y - BALL_RADIUS, 2 * BALL_RADIUS, 2 * BALL_RADIUS)
        behind = frame.colliderect(ball_rect) or any(
            frame.collidepoint(point) for point in game.crane.chain_points())
        surface.set_alpha(60 if behind else 255)
        self.screen.blit(surface, frame)

    def _crane_behind(self, game, rect):
        """Si la pluma, la cadena o la bola quedan detrás de rect."""
        crane = game.crane
        ball = crane.ball.position
        ball_rect = pygame.Rect(ball.x - BALL_RADIUS, ball.y - BALL_RADIUS, 2 * BALL_RADIUS, 2 * BALL_RADIUS)
        boom = [crane.boom.local_to_world((x, 0)) for x in range(-BOOM_BACK, BOOM_LENGTH + 1, 20)]
        return rect.colliderect(ball_rect) or any(rect.collidepoint(point)
                                                  for point in boom + crane.chain_points())

    def _menu_panel(self, game, rect, alpha):
        """Panel de menú; casi transparente si la grúa pasa por detrás."""
        self._panel(rect, 110 if self._crane_behind(game, rect) else alpha)

    def _hold_bar(self, game, center_y, label, center_x=WIDTH / 2):
        """Instrucción y barra de progreso de la pinza mantenida."""
        self._outlined(label, self.font, WHITE, (center_x, center_y))
        bar = pygame.Rect(0, 0, 320, 16)
        bar.center = (center_x, center_y + 32)
        pygame.draw.rect(self.screen, (60, 64, 75), bar, border_radius=6)
        fill = bar.copy()
        fill.width = int(bar.width * game.menu.progress)
        pygame.draw.rect(self.screen, GOLD, fill, border_radius=6)
        pygame.draw.rect(self.screen, WHITE, bar, 2, border_radius=6)

    def _draw_title(self, game):
        """Pantalla de título con las instrucciones (la grúa ya responde)."""
        # A la derecha, bajo la miniatura: la grúa en su pose inicial queda a la vista
        panel = pygame.Rect(650, 176, 620, 318)
        center_x = panel.centerx
        self._menu_panel(game, panel, 205)
        self._outlined("GRÚA DE DEMOLICIÓN", self.title_font, CRANE_YELLOW, (center_x, panel.top + 40))
        lines = [
            "Mueve la mano: la grúa se desplaza y la bola se balancea.",
            "Inclina la mano: la pluma sube (dedos a la izquierda) o baja (a la derecha).",
            "Mantén la pinza durante el juego para recoger cadena y levantar la bola.",
            "Derriba el porcentaje de bloques marcado sin tocar los edificios protegidos.",
        ]
        for number, line in enumerate(lines):
            text = self.small.render(line, True, WHITE)
            self.screen.blit(text, text.get_rect(center=(center_x, panel.top + 98 + number * 30)))
        self._hold_bar(game, panel.bottom - 70, "Mantén la PINZA (o pulsa Intro) para empezar", center_x)

    def _draw_result(self, game):
        """Resultado del nivel: estrellas, puntos y siguiente paso."""
        panel = pygame.Rect(0, 0, 620, 300)
        panel.center = (WIDTH / 2, 320)
        self._menu_panel(game, panel, 215)
        if game.success:
            self._outlined("¡Nivel superado!", self.big, GOLD, (WIDTH / 2, panel.top + 48))
            self._draw_stars(game.level_stars, (WIDTH / 2, panel.top + 112))
        else:
            self._outlined("Se acabó el tiempo", self.big, (255, 150, 140), (WIDTH / 2, panel.top + 48))
        detail = (f"Derribados {game.knocked}/{game.targets} ({game.progress * 100:.0f} %)   "
                  f"Daños {game.damage}   Puntos {game.level_score}")
        text = self.small.render(detail, True, WHITE)
        self.screen.blit(text, text.get_rect(center=(WIDTH / 2, panel.top + 160)))
        if game.success:
            last = game.level_index + 1 >= len(LEVELS)
            label = ("Mantén la PINZA para ver el resultado final" if last
                     else "Mantén la PINZA para el siguiente nivel")
        else:
            label = "Mantén la PINZA para reintentar"
        self._hold_bar(game, panel.bottom - 70, label)

    def _draw_stars(self, count, center):
        """Tres estrellas, llenas las conseguidas."""
        for number in range(3):
            star_center = Vec2d(center[0] + (number - 1) * 64, center[1])
            points = [star_center + Vec2d(0, -(24 if corner % 2 == 0 else 10)).rotated(corner * math.pi / 5)
                      for corner in range(10)]
            pygame.draw.polygon(self.screen, GOLD if number < count else (80, 84, 95), points)
            pygame.draw.polygon(self.screen, WHITE, points, 2)

    def _draw_final(self, game):
        """Pantalla final con los puntos y estrellas de cada nivel."""
        panel = pygame.Rect(0, 0, 640, 420)
        panel.center = (WIDTH / 2, 340)
        self._menu_panel(game, panel, 220)
        self._outlined("¡Obra terminada!", self.big, GOLD, (WIDTH / 2, panel.top + 48))
        for number, (stars, score) in enumerate(game.results):
            row_y = panel.top + 110 + number * 44
            text = self.font.render(f"{number + 1}. {LEVELS[number]['name']}", True, WHITE)
            self.screen.blit(text, (panel.left + 40, row_y - 12))
            self.screen.blit(self.font.render(f"{score}", True, CREAM), (panel.right - 120, row_y - 12))
            for star in range(3):
                color = GOLD if star < stars else (80, 84, 95)
                pygame.draw.circle(self.screen, color, (panel.right - 200 + star * 24, row_y), 9)
        total = sum(stars for stars, _ in game.results)
        self._outlined(f"Total: {game.total_score} puntos   {total}/{3 * len(LEVELS)} estrellas",
                       self.medium, CREAM, (WIDTH / 2, panel.bottom - 110))
        self._hold_bar(game, panel.bottom - 60, "Mantén la PINZA para volver al título")


# ---------------------------------------------------------------------------
# 6. BUCLE PRINCIPAL
# ---------------------------------------------------------------------------
def parse_args(argv=None):
    """Opciones de la línea de órdenes."""
    parser = argparse.ArgumentParser(description="Grúa de demolición controlada con la mano")
    parser.add_argument("--mouse", action="store_true", help="probar sin cámara, con el ratón")
    parser.add_argument("--camera", type=int, default=0, help="índice de la webcam")
    parser.add_argument("--ventana", action="store_true", help="arrancar en ventana")
    return parser.parse_args(argv)


def main(argv=None):
    """Abre la ventana y la fuente de control y ejecuta el juego."""
    args = parse_args(argv)
    pygame.init()
    # Pantalla completa escalada (SCALED mantiene la resolución lógica);
    # F11 alterna con ventana y --ventana arranca en ventana
    flags = pygame.SCALED | (0 if args.ventana else pygame.FULLSCREEN)
    screen = pygame.display.set_mode((WIDTH, HEIGHT), flags)
    pygame.display.set_caption("Grúa de demolición - SIPC P3")
    source = None
    try:
        source = MouseSource() if args.mouse else CameraSource(args.camera)
        run(screen, source)
    finally:
        # Liberar siempre la cámara y MediaPipe, aunque haya una excepción
        if source is not None:
            source.close()
        pygame.quit()


def run(screen, source, max_frames=None):
    """Bucle del juego: eventos, control, física y dibujo. max_frames
    permite cortarlo en las pruebas."""
    clock = pygame.time.Clock()
    game = Game()
    control = HandControl()
    renderer = Renderer(screen)
    dt = 1 / FPS
    frames = 0
    running = True
    while running and (max_frames is None or frames < max_frames):
        menu_key = False
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                running = False
            elif event.type == pygame.KEYDOWN:
                if event.key == pygame.K_ESCAPE:
                    running = False
                elif event.key == pygame.K_F11:
                    pygame.display.toggle_fullscreen()
                elif event.key == pygame.K_d:
                    renderer.debug = not renderer.debug
                elif event.key == pygame.K_r:
                    game.retry()
                elif event.key in (pygame.K_RETURN, pygame.K_SPACE, pygame.K_KP_ENTER):
                    menu_key = True
            if isinstance(source, MouseSource):
                source.handle_event(event, control)
        source.update(control, time.monotonic())
        game.update(control, dt, menu_key)
        renderer.draw(game, control, source)
        pygame.display.flip()
        # Tiempo REAL del fotograma, limitado para no dar saltos enormes
        dt = min(clock.tick(FPS) / 1000, MAX_FRAME_DT) or 1 / FPS
        frames += 1
    return game


if __name__ == "__main__":
    main()
