"""
LA MARIONETA - Teatro de marionetas controlado con una mano
Práctica 3 SIPC: Interacción con un motor de física 2D (Pymunk) a través del
reconocimiento de gestos (MediaPipe).

La mano del jugador es la CRUCETA de madera de una marioneta. La posición de
la palma mueve la cruceta y su inclinación la gira. De la cruceta cuelgan
con hilos (SlideJoint) los diez cuerpos de un muñeco articulado (PivotJoint
y RotaryLimitJoint). Al inclinar la cruceta sube un brazo y una pierna y baja
el otro lado; al subir la mano el muñeco salta y al bajarla se agacha. Con
la PINZA (pulgar + índice) el muñeco chuta, da un manotazo o coge la llave,
según el reto.

Retos: 1) meter un balón en la portería de una patada, 2) tocar una campana
con fuerza, 3) llevar una llave al cofre con la pinza, 4) mantenerse de pie
sobre una plataforma móvil.

Uso:  python marioneta.py [--mouse] [--camera N] [--ventana]
Teclas: ESC salir · R repetir reto · Enter seguir · D depuración · F11 pantalla completa
Ratón (--mouse): posición = cruceta, rueda = inclinar, clic izquierdo = pinza
"""

import argparse
import math
import random
import threading
import time
from pathlib import Path
from urllib.request import urlretrieve

import pygame
import pymunk
from pymunk.vec2d import Vec2d

# ---------------------------------------------------------------------------
# 0. CONFIGURACIÓN
# ---------------------------------------------------------------------------
MODEL_PATH = Path(__file__).with_name("hand_landmarker.task")
MODEL_URL = ("https://storage.googleapis.com/mediapipe-models/hand_landmarker/"
             "hand_landmarker/float16/1/hand_landmarker.task")

WIDTH, HEIGHT = 1100, 650
FPS = 60
PHYSICS_STEP = 1 / 240          # s: subpaso máximo de la física
MAX_FRAME_DT = 1 / 15           # s: el dt real nunca pasa de esto
GRAVITY = 900                   # px/s² (y hacia abajo, como la pantalla)

# Escenario
VALANCE_H = 64                  # px: bambalina de arriba (marcador)
CURTAIN_W = 56                  # px: telones laterales
STAGE_LEFT, STAGE_RIGHT = 62, 1038
FLOOR_Y = 560                   # tablas del escenario
PREVIEW_RECT = pygame.Rect(926, 26, 160, 120)   # miniatura de la webcam

# Mano -> cruceta
HAND_BOX = (0.36, 0.30)               # ancho y alto de la zona de la mano (fracción de la imagen)
HAND_VIEW = (0.10, 0.90, 0.22, 0.86)   # u_min, u_max, v_min, v_max: donde la cámara ve entera la mano
CROSS_X_RANGE = (140, 880)            # px: recorrido horizontal de la cruceta
CROSS_Y_RANGE = (150, 350)            # px: de arriba (salto) a abajo (agachado)
TILT_DEADZONE = math.radians(4)       # inclinaciones de la mano menores no cuentan
TILT_GAIN = 1.4                       # inclinación de la cruceta / inclinación de la mano
MAX_TILT = math.radians(42)           # tope de inclinación de la cruceta
MOUSE_TILT_STEP = math.radians(5)     # rueda del ratón: grados por paso
POS_MIN_CUTOFF, POS_BETA = 1.2, 0.015   # One Euro de la posición (px de pantalla)
TILT_MIN_CUTOFF, TILT_BETA = 1.0, 0.3   # One Euro de la inclinación (rad)
SMOOTH_TIME = 0.05                    # s: la cruceta se desliza hacia el objetivo en cada fotograma
CALIBRATION_SAMPLES = 12              # muestras para fijar la postura natural de la mano

# Seguimiento de la mano (lecciones de los juegos 1 y 2)
MAX_SAMPLE_AGE = 0.4            # s: resultados más viejos = sin mano
LOSS_GRACE = 0.35               # s: un corte más breve conserva la mano y la pinza
HAND_MEMORY = 1.5               # s: una mano que reaparece antes es la misma (por cercanía)
HAND_JUMP, HAND_JUMP_SPEED, HAND_JUMP_MAX = 0.20, 2.5, 0.60   # alto de imagen: salto creíble entre resultados
POSE_MEMORY = 6.0               # s: si la mano vuelve antes, conserva su zona y su postura natural
HAND_SCALE_RATIO = 1.7          # cambio de tamaño creíble de la misma mano
SWAP_RATIO, SWAP_TIME = 1.25, 0.5   # cambiar de mano: la otra se ve un 25 % más grande durante 0,5 s
MIN_CONFIDENCE = 0.5            # confianza mínima de MediaPipe (las manos falsas las descarta same_hand)
PINCH_CLOSE = 0.30              # pinza cerrada (distancia pulgar-índice / palma)
PINCH_OPEN = 0.48               # pinza abierta seguro
RELEASE_DELTA = 0.18            # soltar = abrir esto por encima de lo más cerrado
RELEASE_FLOOR = 0.40            # ...pero nunca por debajo de esto
RELEASE_SAMPLES = 2             # resultados seguidos abiertos para soltar
PINCH_HOLD = 0.8                # s de pinza mantenida para navegar por los menús
PINCH_REARM = 0.25              # s con la pinza abierta para que vuelva a contar

# Cruceta: cuerpo dinámico arrastrado por un cuerpo cinemático de control
CROSS_HALF = 100                # px: media longitud de la barra
CROSS_MASS = 1.0
CROSS_MAX_FORCE = 90000         # N: fuerza máxima del PivotJoint de control
CROSS_MAX_SPEED = (1400, 1100)   # px/s: velocidad máxima de la cruceta (x, y)
CROSS_MAX_ACCEL = (5000, 5000)  # px/s²: aceleración máxima (x, y)
CROSS_MAX_BIAS = 1500           # px/s: velocidad máxima de corrección del PivotJoint
CROSS_MAX_TORQUE = 3e6          # fuerza máxima del GearJoint de control
CROSS_MAX_SPIN = 9              # rad/s: velocidad máxima de giro de la cruceta
HAND_ANCHOR = 100               # px desde el centro: hilos de las manos
KNEE_ANCHOR = 72                # px desde el centro: hilos de las rodillas
BACK_ANCHOR = -30               # px: hilo de la espalda (a la parte baja del torso)
HEAD_STRING = 95                # px: largo del hilo de la cabeza
STRING_SLACK = 1.0              # largo de los hilos / distancia en la pose de reposo

# Muñeco (de perfil, mirando a la derecha)
HEAD_R = 17
TORSO_W, TORSO_H = 26, 62
UPPER_ARM, FOREARM = 36, 34
THIGH, SHIN = 44, 42
FOOT = 16
LIMB_R = 5
PUPPET_MASS = {"head": 0.8, "torso": 2.5, "upper_arm": 0.35, "forearm": 0.3,
               "thigh": 0.6, "shin": 0.5}
PUPPET_DAMPING = 0.3            # fracción de velocidad que queda tras 1 s (aire)
CORE_FOLLOW = 14.0              # 1/s: el tronco y la cabeza igualan la velocidad horizontal
                                # de la cruceta (el titiritero evita que se columpie)
LIMB_FOLLOW = 8.0               # 1/s: lo mismo para brazos y piernas, más flojo
JOINT_DAMPING = 2500            # amortiguación de las articulaciones (DampedRotarySpring)
PUPPET_FRICTION = 0.6
# Límites anatómicos: ángulo del hijo menos ángulo del padre (rad). Ángulo
# positivo = la extremidad gira hacia atrás (el muñeco mira a la derecha).
NECK_LIMITS = (-0.5, 0.5)
SHOULDER_LIMITS = (-2.9, 0.9)
ELBOW_LIMITS = (-2.4, 0.0)
HIP_LIMITS = (-1.9, 0.45)
KNEE_LIMITS = (0.0, 2.3)

# Acciones de la pinza: patada, manotazo y agarre
STRIKE_TIME = {"kick": 0.10, "punch": 0.16}   # s que dura el empuje
STRIKE_SPEED = {"kick": (950, -420), "punch": (1150, -300)}   # px/s del pie o la mano
ATTACH_DISTANCE = 70            # px: la cruceta se engancha a la mano cuando está así de cerca
KICK_WINDOW = 0.25              # s tras el empuje en que el pie aún golpea el balón
STRIKE_COOLDOWN = 0.35          # s entre dos golpes
GRAB_RADIUS = 45                # px: distancia máxima mano-objeto para cogerlo

# Retos
BALL_R = 17
BALL_MASS = 0.3
BALL_ROLL_DAMPING = 0.6         # fracción de velocidad del balón rodando que queda tras 1 s
KICK_EFFECT_IMPULSE = 60        # impulso a partir del cual se dibuja la patada
BELL_IMPULSE = 80               # impulso mínimo de un golpe que hace sonar la campana
BELL_COOLDOWN = 0.35            # s entre dos campanadas
BELL_RINGS = 3
STAND_TORSO_HEIGHT = 72         # px mínimos del centro del torso sobre la plataforma
STAND_TIME = 6.0                # s de pie sobre la plataforma
RESPAWN_TIME = 2.0              # s quieto fuera de juego antes de reaparecer
LEVEL_POINTS = 1000
LEVEL_MIN_POINTS = 100
RETRY_PENALTY = 100             # puntos por cada reaparición del objeto

# Tipos de colisión
CT_PUPPET = 1
CT_HAND = 2
CT_FOOT = 3
CT_BALL = 4
CT_GOAL = 5
CT_BELL = 6
CT_KEY = 7
CT_CHEST = 8
CT_PLATFORM = 9
CT_FLOOR = 10
PUPPET_GROUP = 1                # las piezas del muñeco no chocan entre sí
CAT_PUPPET = 0b01
CAT_WORLD = 0b10
PUPPET_FILTER = pymunk.ShapeFilter(group=PUPPET_GROUP, categories=CAT_PUPPET)
NO_COLLISION = pymunk.ShapeFilter(categories=0, mask=0)

# Colores
CREAM = (250, 240, 215)
GOLD = (240, 190, 70)
DARK = (28, 18, 24)
RED = (230, 70, 60)
ALERT = (255, 125, 110)         # rojo claro para avisos sobre fondo oscuro
GREEN = (120, 220, 120)
CURTAIN = (150, 22, 40)
CURTAIN_DARK = (95, 10, 25)
CURTAIN_LIGHT = (190, 45, 60)
WOOD = (160, 104, 56)
WOOD_DARK = (110, 68, 34)
STRING = (235, 235, 225)
SKIN = (245, 205, 165)
SHIRT = (70, 140, 225)
PANTS = (235, 175, 50)
SHOES = (35, 30, 40)


def clamp(value, low, high):
    """Limita value al intervalo [low, high]."""
    return max(low, min(high, value))


def wrap_half_turn(angle):
    """Lleva un ángulo de inclinación de la palma a (-pi/2, pi/2]."""
    return (angle + math.pi / 2) % math.pi - math.pi / 2


# ---------------------------------------------------------------------------
# 1. SEGUIMIENTO DE LA MANO (MediaPipe en hilos, filtros y gestos)
# ---------------------------------------------------------------------------
def palm_sample(hand, world, aspect):
    """Devuelve (centro, escala, inclinación, pinza) de una mano, o None.

    hand son los landmarks de la imagen y world los mismos puntos en 3D
    (metros, centrados en la mano). El centro va en coordenadas de la imagen
    en espejo (x de 0 a aspect, y de 0 a 1). La escala de la palma usa el
    segmento menos acortado, así no cambia al girar la mano, y la pinza es la
    menor de la medida 2D y la 3D."""
    palm = [pygame.Vector2((1 - hand[i].x) * aspect, hand[i].y) for i in (0, 5, 9, 13, 17)]
    wrist, index, middle, _, little = palm
    center = wrist.lerp(middle, 0.52)

    def dist3(i, j):
        """Distancia 3D en metros entre dos landmarks."""
        first, second = world[i], world[j]
        return math.dist((first.x, first.y, first.z), (second.x, second.y, second.z))

    segments = ((wrist, index, 0, 5), (wrist, middle, 0, 9),
                (wrist, little, 0, 17), (index, little, 5, 17))
    palm_3d = sum(dist3(i, j) for _, _, i, j in segments) / len(segments)
    image_per_meter = max(a.distance_to(b) / max(dist3(i, j), 1e-6) for a, b, i, j in segments)
    scale = image_per_meter * palm_3d
    if scale < 0.008:
        return None
    axis = middle - wrist
    roll = math.atan2(-axis.x, -axis.y) if axis.length() > 0.018 else None
    if roll is not None:
        roll = wrap_half_turn(roll)
    thumb, fingertip = hand[4], hand[8]
    gap = math.hypot((thumb.x - fingertip.x) * aspect, thumb.y - fingertip.y)
    gap_3d = dist3(4, 8) / max(palm_3d, 1e-6)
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
    """Filtro One Euro (Casiez et al., 2012): paso bajo cuyo corte sube con
    la velocidad. Con la mano quieta quita el temblor; al moverla rápido
    apenas añade retraso."""

    def __init__(self, min_cutoff, beta, derivative_cutoff=1.0):
        """Guarda los parámetros del filtro y lo deja vacío."""
        self.min_cutoff = min_cutoff
        self.beta = beta
        self.derivative_cutoff = derivative_cutoff
        self.value = None
        self.speed = 0.0
        self.time = None

    @staticmethod
    def _alpha(cutoff, dt):
        """Factor de suavizado de un paso bajo de frecuencia cutoff."""
        tau = 1 / (2 * math.pi * cutoff)
        return 1 / (1 + tau / dt)

    def reset(self):
        """Olvida el valor anterior (la siguiente medida se toma tal cual)."""
        self.value = None

    def __call__(self, value, now):
        """Filtra value (número o pygame.Vector2) medido en el instante now."""
        if self.value is None or self.time is None or now <= self.time:
            self.value, self.speed, self.time = value, 0.0, now
            return value
        dt = now - self.time
        self.time = now
        change = value - self.value
        raw_speed = (change.length() if hasattr(change, "length") else abs(change)) / dt
        self.speed += self._alpha(self.derivative_cutoff, dt) * (raw_speed - self.speed)
        cutoff = self.min_cutoff + self.beta * self.speed
        self.value = self.value + change * self._alpha(cutoff, dt)
        return self.value


def track_hands(frame, landmarker, previous_timestamp):
    """Detecta las manos en un fotograma BGR. Devuelve (manos, aspecto,
    timestamp, imagen RGB); cada mano es (landmarks, world_landmarks)."""
    import cv2
    import mediapipe as mp
    height, width = frame.shape[:2]
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
    timestamp = max(previous_timestamp + 1, time.monotonic_ns() // 1_000_000)
    result = landmarker.detect_for_video(image, timestamp)
    hands = list(zip(result.hand_landmarks, result.hand_world_landmarks))
    return hands, width / height, timestamp, rgb


class HandThread:
    """Cámara y MediaPipe en dos hilos: uno solo lee la cámara y guarda el
    último fotograma, y otro pasa siempre el más reciente a MediaPipe. Así la
    cola de la cámara no acumula fotogramas viejos y el juego no va por
    detrás de la mano."""

    def __init__(self, camera, landmarker):
        """Arranca los dos hilos sobre la cámara y el detector ya abiertos."""
        self.camera = camera
        self.landmarker = landmarker
        self.lock = threading.Lock()
        self.frame = None
        self.frame_id = 0
        self.frame_ok = True
        self.latest = ([], 4 / 3, None)    # manos, aspecto, imagen RGB
        self.sample_id = 0                  # cambia con cada resultado nuevo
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
                self.frame_ok = ok
                self.frame_id += 1
            if not ok:
                time.sleep(0.05)   # sin imagen: no saturar la CPU reintentando

    def _detect(self):
        """Hilo de MediaPipe: detecta en el fotograma más reciente."""
        timestamp = -1
        done_id = 0
        while self.running:
            with self.lock:
                frame, frame_id = self.frame, self.frame_id
            if frame_id == done_id:
                time.sleep(0.003)   # aún no hay fotograma nuevo
                continue
            done_id = frame_id
            if frame is None:
                hands, aspect, rgb = [], 4 / 3, None
            else:
                try:
                    hands, aspect, timestamp, rgb = track_hands(frame, self.landmarker, timestamp)
                except Exception as error:   # un fallo de MediaPipe no mata el hilo
                    print(f"Error de seguimiento: {error!r}")
                    hands, aspect, rgb = [], 4 / 3, None
                    time.sleep(0.1)
            with self.lock:
                self.latest = (hands, aspect, rgb)
                self.sample_id += 1
                self.sample_time = time.monotonic()

    def snapshot(self):
        """Último resultado: (manos, aspecto, rgb, id, viejo, cámara_ok).
        Si es más antiguo que MAX_SAMPLE_AGE, se devuelve sin manos."""
        with self.lock:
            hands, aspect, rgb = self.latest
            sample_id, age, frame_ok = self.sample_id, time.monotonic() - self.sample_time, self.frame_ok
        stale = age > MAX_SAMPLE_AGE
        if stale:
            hands = []
        return hands, aspect, rgb, sample_id, stale, frame_ok

    def stop(self):
        """Para los hilos. Devuelve False si alguno sigue vivo (entonces no
        se debe liberar la cámara mientras un hilo la usa)."""
        self.running = False
        for thread in self.threads:
            thread.join(timeout=3.0)
        return not any(thread.is_alive() for thread in self.threads)


class NoCameraTracker:
    """Sustituto de HandThread cuando la cámara no se puede abrir: nunca hay
    manos y el juego muestra el aviso."""

    def snapshot(self):
        """Resultado vacío con la cámara marcada como no disponible."""
        return [], 4 / 3, None, 0, True, False

    def stop(self):
        """No hay hilos que parar."""
        return True


class Controls:
    """Estado de la mano que usa el juego en cada fotograma."""

    def __init__(self):
        """Mano sin detectar, cruceta en reposo en el centro del escenario."""
        self.detected = False
        self.pos = pygame.Vector2(sum(CROSS_X_RANGE) / 2, Puppet.CROSS_REST_Y)
        self.tilt = 0.0           # rad: inclinación pedida para la cruceta
        self.pinch = False
        self.calibrating = False
        self.status = "no_hand"   # mouse, no_camera, no_frame, no_hand, calibrating, ok
        self.rgb = None
        self.hands = []
        self.hand_index = None    # mano elegida dentro de hands (miniatura)
        self.box = None           # zona de la mano (miniatura)
        self.recenter = None      # posición de la cruceta que debe corresponder a la mano ahora


class HandController:
    """Convierte los resultados de MediaPipe en Controls.

    Usa una sola mano: la más grande (la más cercana a la cámara) y, una vez
    elegida, la más cercana a su última posición durante HAND_MEMORY
    segundos, para no saltar a la otra. La posición de la palma da la
    posición de la cruceta; su inclinación, relativa a la postura natural al
    aparecer, da el ángulo. La pinza tiene histéresis y suelta relativa."""

    def __init__(self):
        """Deja el controlador sin mano y con los filtros vacíos."""
        self.controls = Controls()
        self.pos_filter = OneEuroFilter(POS_MIN_CUTOFF, POS_BETA)
        self.tilt_filter = OneEuroFilter(TILT_MIN_CUTOFF, TILT_BETA)
        self.target = pygame.Vector2(self.controls.pos)
        self.target_tilt = 0.0
        self.last_sample_id = -1
        self.last_center = None
        self.last_scale = 1.0
        self.last_side = 0        # izquierda o derecha (palm_side)
        self.swap = HandSwap()
        self.box = self.controls.box = HandBox()
        self.swapped = False      # este resultado estrena mano
        self.last_seen = -1e9
        self.roll_neutral = None
        self.calibration = []
        self.pinch_closed = False
        self.pinch_min = 1.0
        self.open_samples = 0
        self.must_open = False    # la mano se perdió en pinza: hay que abrirla antes de otra

    def hand_to_stage(self, center, aspect):
        """Pasa el centro de la palma (imagen en espejo) a la posición de la
        cruceta en el escenario, a través de la zona de la mano."""
        x_min, x_max = CROSS_X_RANGE
        y_min, y_max = CROSS_Y_RANGE
        u, v = center.x / aspect, center.y
        if not self.box.placed:
            self.box.place(u, v, (self.target.x - x_min) / (x_max - x_min),
                           (self.target.y - y_min) / (y_max - y_min))
        part_x, part_y = self.box.read(u, v)
        return pygame.Vector2(x_min + part_x * (x_max - x_min), y_min + part_y * (y_max - y_min))

    def _choose(self, samples, now):
        """Índice de la mano que controla la cruceta, o None."""
        valid = [i for i, sample in enumerate(samples) if sample is not None]
        if not valid:
            return None
        if self.last_center is not None and now - self.last_seen < HAND_MEMORY:
            found = same_hand([(i, samples[i]) for i in valid], self.last_center,
                              self.last_scale, self.last_side, now - self.last_seen)
            swap = self.swap.update([(i, samples[i]) for i in valid], found, now) if found else None
            self.swapped = swap is not None
            if found is None:
                self.swap.since = None   # sin la mano que controla no hay cambio que contar
            return (swap or found)[0] if found else None
        return max(valid, key=lambda i: samples[i][1])

    def _new_hand(self):
        """Mano nueva: hay que volver a medir su postura natural."""
        self.roll_neutral = None
        self.calibration = []
        self.box.placed = False
        self.pos_filter.reset()
        self.tilt_filter.reset()
        self.pinch_closed = False
        self.open_samples = 0

    def _update_pinch(self, gap):
        """Pinza con histéresis: se cierra por debajo de PINCH_CLOSE y se
        suelta al abrir RELEASE_DELTA por encima de lo más cerrado que estuvo
        (mínimo RELEASE_FLOOR) durante RELEASE_SAMPLES resultados seguidos."""
        if self.must_open:
            self.must_open = gap < RELEASE_FLOOR
            return
        if not self.pinch_closed:
            if gap <= PINCH_CLOSE:
                self.pinch_closed = True
                self.pinch_min = gap
                self.open_samples = 0
            return
        self.pinch_min = min(self.pinch_min, gap)
        release_at = min(PINCH_OPEN, max(RELEASE_FLOOR, self.pinch_min + RELEASE_DELTA))
        self.open_samples = self.open_samples + 1 if gap >= release_at else 0
        if self.open_samples >= RELEASE_SAMPLES:
            self.pinch_closed = False

    def _update_tilt(self, roll, now):
        """Inclinación de la cruceta a partir de la de la palma, contada desde
        la postura natural (media de las primeras CALIBRATION_SAMPLES)."""
        if roll is None:
            return
        if self.roll_neutral is None:
            self.calibration.append(roll)
            if len(self.calibration) < CALIBRATION_SAMPLES:
                return
            self.roll_neutral = sorted(self.calibration)[len(self.calibration) // 2]
        relative = wrap_half_turn(roll - self.roll_neutral)
        relative = math.copysign(max(0.0, abs(relative) - TILT_DEADZONE), relative)
        # Girar la mano en el sentido de las agujas del reloj (vista en
        # espejo) da roll negativo; en pantalla (y hacia abajo) ese giro es
        # un ángulo positivo de Pymunk.
        tilt = clamp(-relative * TILT_GAIN, -MAX_TILT, MAX_TILT)
        self.target_tilt = self.tilt_filter(tilt, now)

    def _process(self, hands, aspect, now):
        """Procesa un resultado nuevo de MediaPipe."""
        controls = self.controls
        samples = [palm_sample(landmarks, world, aspect) for landmarks, world in hands]
        chosen = self._choose(samples, now)
        controls.hand_index = chosen
        if chosen is None:
            return
        center, scale, roll, gap, side = samples[chosen]
        other = other_side(side, self.last_side)
        away = now - self.last_seen
        if not self.swapped and not other and HAND_MEMORY < away < POSE_MEMORY and self.roll_neutral is not None:
            # La misma mano tras perderse (al moverla rápido sale borrosa):
            # conserva su zona y su postura natural
            self.pos_filter.reset()
            self.tilt_filter.reset()
        elif self.swapped or away > HAND_MEMORY:
            self._new_hand()
            self.swapped = False
        self.last_center, self.last_scale, self.last_seen = center, scale, now
        self.last_side = side or (0 if other else self.last_side)
        self._update_tilt(roll, now)
        if self.roll_neutral is not None:   # calibrada: la mano ya está en su sitio
            self.target = pygame.Vector2(self.pos_filter(self.hand_to_stage(center, aspect), now))
        self._update_pinch(gap)
        controls.detected = True

    def update(self, snapshot, now, dt):
        """Actualiza Controls con el último resultado y desliza la cruceta
        hacia el objetivo (los resultados llegan a saltos; el juego va a 60 FPS)."""
        hands, aspect, rgb, sample_id, stale, frame_ok = snapshot
        controls = self.controls
        controls.rgb, controls.hands = rgb, hands
        if controls.recenter is not None:
            # Reto nuevo: donde esté la mano pasa a ser la posición del muñeco
            self.target = pygame.Vector2(controls.recenter)
            controls.pos = pygame.Vector2(controls.recenter)
            controls.recenter = None
            self.box.placed = False
            self.pos_filter.reset()
        if sample_id != self.last_sample_id:
            self.last_sample_id = sample_id
            self._process(hands, aspect, now)
        if stale:
            controls.hand_index = None
        if now - self.last_seen > LOSS_GRACE:
            # Mano perdida: la cruceta se queda donde estaba y la pinza se abre
            controls.detected = False
            self.must_open = self.must_open or self.pinch_closed
            self.pinch_closed = False
        controls.pinch = self.pinch_closed and controls.detected
        controls.calibrating = controls.detected and self.roll_neutral is None
        if not frame_ok:
            controls.status = "no_camera" if sample_id == 0 else "no_frame"
        elif not controls.detected:
            controls.status = "no_hand"
        else:
            controls.status = "calibrating" if controls.calibrating else "ok"
        follow = 1 - math.exp(-dt / SMOOTH_TIME)
        controls.pos += (self.target - controls.pos) * follow
        controls.tilt += (self.target_tilt - controls.tilt) * follow
        return controls


class MouseController:
    """Modo de prueba sin cámara: el ratón es la mano. Posición = cruceta,
    rueda = inclinación, clic izquierdo mantenido = pinza."""

    def __init__(self):
        """Crea los controles, siempre con mano detectada."""
        self.controls = Controls()
        self.controls.detected = True
        self.controls.status = "mouse"

    def handle_event(self, event):
        """Procesa la rueda del ratón."""
        if event.type == pygame.MOUSEWHEEL:
            self.controls.tilt = clamp(self.controls.tilt - event.y * MOUSE_TILT_STEP,
                                       -MAX_TILT, MAX_TILT)

    def update(self):
        """Lee el ratón y devuelve los controles."""
        self.controls.recenter = None   # el ratón manda en posición absoluta
        x, y = pygame.mouse.get_pos()
        self.controls.pos = pygame.Vector2(clamp(x, *CROSS_X_RANGE), clamp(y, *CROSS_Y_RANGE))
        self.controls.pinch = pygame.mouse.get_pressed()[0]
        return self.controls


class PinchHold:
    """Gesto de navegación: pinza mantenida PINCH_HOLD segundos. Solo cuenta
    una pinza hecha después de tenerla abierta PINCH_REARM segundos, así una
    pinza que venía del juego no salta sola, y un fotograma suelto abierto no
    reinicia la cuenta (la barra baja poco a poco)."""

    def __init__(self):
        """Empieza sin armar: hay que abrir la mano primero."""
        self.reset()

    def reset(self):
        """Vuelve a exigir abrir la mano antes de contar."""
        self.progress = 0.0
        self.armed = False
        self.open_time = 0.0

    def update(self, pinch, dt):
        """Devuelve True una sola vez al completar el gesto."""
        if not pinch:
            self.open_time += dt
            self.progress = max(0.0, self.progress - 2 * dt / PINCH_HOLD)
            if self.open_time >= PINCH_REARM:
                self.armed = True
            return False
        self.open_time = 0.0
        if not self.armed:
            return False
        self.progress += dt / PINCH_HOLD
        if self.progress >= 1.0:
            self.reset()
            return True
        return False


# ---------------------------------------------------------------------------
# 2. FÍSICA: ESCENARIO, CRUCETA Y MUÑECO
# ---------------------------------------------------------------------------
def damped_velocity(body, gravity, damping, dt):
    """Integración de la velocidad con la amortiguación propia del muñeco
    (resistencia del aire), sin frenar al resto del mundo."""
    pymunk.Body.update_velocity(body, gravity, PUPPET_DAMPING ** dt, dt)


def add_static_segment(space, a, b, radius=4, collision_type=CT_FLOOR, friction=1.0):
    """Añade un segmento estático (suelo, pared, estante) y lo devuelve."""
    shape = pymunk.Segment(space.static_body, a, b, radius)
    shape.friction = friction
    shape.elasticity = 0.3
    shape.collision_type = collision_type
    shape.filter = pymunk.ShapeFilter(categories=CAT_WORLD)
    space.add(shape)
    return shape


def build_stage(space):
    """Suelo de tablas con rozamiento y las dos paredes del escenario."""
    add_static_segment(space, (STAGE_LEFT - 40, FLOOR_Y + 6), (STAGE_RIGHT + 40, FLOOR_Y + 6), 6)
    add_static_segment(space, (STAGE_LEFT, FLOOR_Y + 40), (STAGE_LEFT, -600), 6)
    add_static_segment(space, (STAGE_RIGHT, FLOOR_Y + 40), (STAGE_RIGHT, -600), 6)


class Crossbar:
    """Cruceta de madera: cuerpo DINÁMICO que sigue a la mano.

    La mano mueve un cuerpo cinemático de control (se le da velocidad, no
    posición) y la cruceta lo sigue con un PivotJoint (posición) y un
    GearJoint (ángulo), los dos con fuerza limitada: tiene inercia y nota el
    peso del muñeco que cuelga de ella. No choca con nada."""

    def __init__(self, space, position):
        """Crea la cruceta horizontal en position y sus dos restricciones."""
        self.control = pymunk.Body(body_type=pymunk.Body.KINEMATIC)
        self.control.position = position
        self.body = pymunk.Body(CROSS_MASS, pymunk.moment_for_box(CROSS_MASS, (2 * CROSS_HALF, 10)))
        self.body.position = position
        shape = pymunk.Poly.create_box(self.body, (2 * CROSS_HALF, 10))
        shape.filter = NO_COLLISION   # la cruceta no choca con nada
        self.pivot = pymunk.PivotJoint(self.control, self.body, (0, 0), (0, 0))
        self.pivot.max_force = CROSS_MAX_FORCE
        self.pivot.max_bias = CROSS_MAX_BIAS
        self.gear = pymunk.GearJoint(self.control, self.body, 0.0, 1.0)
        self.gear.max_force = CROSS_MAX_TORQUE
        self.gear.max_bias = CROSS_MAX_SPIN
        space.add(self.control, self.body, shape, self.pivot, self.gear)

    def follow(self, position, angle, dt):
        """Mueve el cuerpo de control hacia la pose de la mano en este
        fotograma, con velocidad y aceleración limitadas en cada eje
        (CROSS_MAX_SPEED, CROSS_MAX_ACCEL). El PivotJoint también iguala
        velocidades: sin límite, un tirón de la mano lanzaría el muñeco por
        los aires como un péndulo. Frena a tiempo para no pasarse."""
        velocity = list(self.control.velocity)
        for axis in (0, 1):
            distance = position[axis] - self.control.position[axis]
            accel = CROSS_MAX_ACCEL[axis]
            speed = min(CROSS_MAX_SPEED[axis], math.sqrt(2 * accel * abs(distance)), abs(distance) / dt)
            wanted = math.copysign(speed, distance)
            velocity[axis] += clamp(wanted - velocity[axis], -accel * dt, accel * dt)
        self.control.velocity = velocity
        self.control.angular_velocity = clamp((angle - self.control.angle) / dt,
                                              -CROSS_MAX_SPIN, CROSS_MAX_SPIN)

    def point(self, offset):
        """Punto de la barra a offset px del centro (positivo = delante)."""
        return self.body.local_to_world((offset, 0))


class Puppet:
    """Muñeco articulado de diez cuerpos colgado de la cruceta con hilos.

    Cabeza, torso, brazos, antebrazos, muslos y piernas (con el pie) unidos
    con PivotJoint, RotaryLimitJoint (límites anatómicos) y DampedRotarySpring
    sin rigidez (solo amortiguación, para que no tiemble). Los hilos son
    SlideJoint de longitud mínima 0: tiran pero no empujan, como un hilo."""

    # Altura de la cruceta con el muñeco de pie y los hilos justo tensos
    HEAD_TOP_Y = FLOOR_Y - 5 - SHIN - THIGH + 4 - TORSO_H - 2 * HEAD_R - 1
    CROSS_REST_Y = HEAD_TOP_Y - HEAD_STRING

    def __init__(self, space, x):
        """Crea el muñeco de pie en x, la cruceta encima y los hilos."""
        self.space = space
        self.parts = {}
        self.limbs = {}   # nombre -> (cuerpo, largo)
        hip_y = FLOOR_Y - 5 - SHIN - THIGH
        torso_top = hip_y + 4 - TORSO_H
        shoulder = (x, torso_top + 6)
        hip = (x, hip_y)

        self.torso = self._body("torso", (x, torso_top + TORSO_H / 2),
                                pymunk.moment_for_box(PUPPET_MASS["torso"], (TORSO_W, TORSO_H)))
        torso_shape = pymunk.Poly.create_box(self.torso, (TORSO_W, TORSO_H), 3)
        self._shape(torso_shape, CT_PUPPET)
        self.head = self._body("head", (x, torso_top - HEAD_R - 1),
                               pymunk.moment_for_circle(PUPPET_MASS["head"], 0, HEAD_R))
        self._shape(pymunk.Circle(self.head, HEAD_R), CT_PUPPET)
        self._joint(self.torso, self.head, (x, torso_top), NECK_LIMITS)

        for side in ("front", "back"):
            upper = self._limb(f"{side}_upper_arm", shoulder, UPPER_ARM, "upper_arm", CT_PUPPET)
            fore = self._limb(f"{side}_forearm", (x, shoulder[1] + UPPER_ARM), FOREARM,
                              "forearm", CT_HAND)
            self._joint(self.torso, upper, shoulder, SHOULDER_LIMITS)
            self._joint(upper, fore, (x, shoulder[1] + UPPER_ARM), ELBOW_LIMITS)
            thigh = self._limb(f"{side}_thigh", hip, THIGH, "thigh", CT_PUPPET)
            shin = self._limb(f"{side}_shin", (x, hip_y + THIGH), SHIN, "shin", CT_FOOT)
            foot = pymunk.Segment(shin, (0, SHIN / 2), (FOOT, SHIN / 2), LIMB_R)
            self._shape(foot, CT_FOOT)
            self._joint(self.torso, thigh, hip, HIP_LIMITS)
            self._joint(thigh, shin, (x, hip_y + THIGH), KNEE_LIMITS)

        self.cross = Crossbar(space, (x, self.CROSS_REST_Y))
        for name, body in self.parts.items():
            core = name in ("torso", "head")
            body.velocity_func = self._follow_velocity(CORE_FOLLOW if core else LIMB_FOLLOW)
        self.strings = []
        self._string(0, self.head, (0, -HEAD_R))
        self._string(BACK_ANCHOR, self.torso, (-TORSO_W / 2 + 3, TORSO_H / 2 - 8))
        self._string(HAND_ANCHOR, self.limbs["front_forearm"][0], (0, FOREARM / 2))
        self._string(-HAND_ANCHOR, self.limbs["back_forearm"][0], (0, FOREARM / 2))
        self._string(KNEE_ANCHOR, self.limbs["front_thigh"][0], (0, THIGH / 2))
        self._string(-KNEE_ANCHOR, self.limbs["back_thigh"][0], (0, THIGH / 2))

    def _follow_velocity(self, rate):
        """Integrador de velocidad que, además del aire, acerca la velocidad
        horizontal de la pieza a la de la cruceta a ritmo rate (1/s). Sin
        esto, al mover la mano deprisa el muñeco se columpia como un péndulo
        y vuela por encima de la cruceta. Las extremidades lo llevan más
        flojo, para que puedan dar patadas."""
        def integrate(body, gravity, damping, dt):
            """Integra la gravedad, el aire y el seguimiento horizontal."""
            damped_velocity(body, gravity, damping, dt)
            cross_vx = self.cross.body.velocity.x
            keep = math.exp(-rate * dt)
            body.velocity = (cross_vx + (body.velocity.x - cross_vx) * keep, body.velocity.y)
        return integrate

    def _body(self, name, position, moment):
        """Crea un cuerpo dinámico del muñeco (cabeza o torso)."""
        body = pymunk.Body(PUPPET_MASS[name], moment)
        body.position = position
        self.space.add(body)
        self.parts[name] = body
        return body

    def _shape(self, shape, collision_type):
        """Configura una forma del muñeco (rozamiento, grupo, tipo) y la añade."""
        shape.friction = PUPPET_FRICTION
        shape.elasticity = 0.1
        shape.filter = PUPPET_FILTER
        shape.collision_type = collision_type
        self.space.add(shape)
        return shape

    def _limb(self, name, top, length, kind, collision_type):
        """Extremidad colgando desde top: cuerpo con centro en su mitad y un
        segmento de (0, -length/2) a (0, length/2)."""
        mass = PUPPET_MASS[kind]
        a, b = (0, -length / 2), (0, length / 2)
        body = pymunk.Body(mass, pymunk.moment_for_segment(mass, a, b, LIMB_R))
        body.position = (top[0], top[1] + length / 2)
        self.space.add(body)
        self._shape(pymunk.Segment(body, a, b, LIMB_R), collision_type)
        self.parts[name] = body
        self.limbs[name] = (body, length)
        return body

    def _joint(self, parent, child, pivot, limits):
        """Articulación: pivote, límite de giro y amortiguación relativa."""
        joint = pymunk.PivotJoint(parent, child, pivot)
        limit = pymunk.RotaryLimitJoint(parent, child, *limits)
        damper = pymunk.DampedRotarySpring(parent, child, 0.0, 0.0, JOINT_DAMPING)
        self.space.add(joint, limit, damper)

    def _string(self, cross_offset, body, local_anchor):
        """Hilo de la cruceta a body: SlideJoint de 0 a su largo en reposo."""
        cross_point = self.cross.point(cross_offset)
        length = (body.local_to_world(local_anchor) - cross_point).length * STRING_SLACK
        joint = pymunk.SlideJoint(self.cross.body, body, (cross_offset, 0), local_anchor, 0, length)
        self.space.add(joint)
        self.strings.append((cross_offset, body, local_anchor))

    def strike(self, kind, dt):
        """Un subpaso de golpe hacia delante: lleva el pie (kick) o la mano
        (punch) de delante hacia la velocidad de STRIKE_SPEED con un impulso;
        las articulaciones y los hilos hacen el resto."""
        body, length = self.limbs["front_shin" if kind == "kick" else "front_forearm"]
        tip = body.local_to_world((0, length / 2))
        wanted = Vec2d(*STRIKE_SPEED[kind]) + (self.cross.body.velocity.x, 0)
        change = wanted - body.velocity_at_world_point(tip)
        body.apply_impulse_at_world_point(change * body.mass * min(1.0, 18 * dt), tip)

    def string_lines(self):
        """Segmentos (cruceta, muñeco) de cada hilo, para dibujarlos."""
        return [(self.cross.point(offset), body.local_to_world(anchor))
                for offset, body, anchor in self.strings]

    def limb_ends(self, name):
        """Extremos (arriba, abajo) de una extremidad en el mundo."""
        body, length = self.limbs[name]
        return body.local_to_world((0, -length / 2)), body.local_to_world((0, length / 2))

    def hand_points(self):
        """(cuerpo del antebrazo, punto de la mano) de las dos manos."""
        return [(self.limbs[name][0], self.limb_ends(name)[1])
                for name in ("front_forearm", "back_forearm")]

    def shins(self):
        """Cuerpos de las dos piernas (llevan el pie)."""
        return [self.limbs["front_shin"][0], self.limbs["back_shin"][0]]


# ---------------------------------------------------------------------------
# 3. RETOS (cada uno añade sus cuerpos y sus manejadores de colisión)
# ---------------------------------------------------------------------------
class Level:
    """Base de los retos: título, objetivo, posición inicial del muñeco y
    estado de superado. Los manejadores de colisión solo anotan lo ocurrido;
    los cambios en el espacio se hacen después de space.step."""

    title = ""
    goal = ""
    hint = ""
    spawn_x = 300
    par_time = 20.0      # s: hasta aquí no se pierden puntos por tiempo
    grabbable = False
    action = None        # golpe que da la pinza: "kick", "punch" o None

    def __init__(self, game):
        """Guarda el juego y prepara el estado común."""
        self.game = game
        self.space = game.space
        self.done = False
        self.retries = 0
        self.objects = []   # cuerpos que se pueden coger con la pinza

    def build(self):
        """Añade al espacio los cuerpos del reto."""

    def before_step(self, dt):
        """Se llama antes de la física (cuerpos que se mueven solos)."""

    def after_step(self, dt):
        """Se llama después de la física: reglas del reto."""

    def progress_text(self):
        """Texto corto con el avance del reto para el marcador."""
        return ""


class GoalLevel(Level):
    """Reto 1: patada al balón para meterlo en la portería.

    El balón espera sobre un soporte (como en el rugby) a la altura de la
    rodilla: al levantar de golpe la pierna de delante, la pierna lo golpea
    hacia la portería. La portería tiene larguero y fondo estáticos y un
    sensor dentro: la colisión begin balón-sensor marca el gol una sola vez.
    Si el balón se queda parado fuera del soporte, vuelve a él (intento)."""

    title = "Reto 1: ¡Gol!"
    goal = "Chuta el balón del soporte y mételo en la portería"
    hint = "Pon al muñeco justo detrás del balón y haz la PINZA: chuta"
    action = "kick"
    spawn_x = 330
    par_time = 20.0
    GOAL_LEFT, GOAL_RIGHT, GOAL_TOP = 880, 1000, 430
    TEE_X, TEE_TOP = 560, FLOOR_Y - 26

    def build(self):
        """Balón, soporte, portería (larguero, red y sensor) y manejadores."""
        self.ball = pymunk.Body(BALL_MASS, pymunk.moment_for_circle(BALL_MASS, 0, BALL_R))
        self.ball.velocity_func = self._ball_velocity
        self.ball_shape = pymunk.Circle(self.ball, BALL_R)
        self.ball_shape.friction = 0.7
        self.ball_shape.elasticity = 0.65
        self.ball_shape.collision_type = CT_BALL
        self.free_filter = pymunk.ShapeFilter(mask=pymunk.ShapeFilter.ALL_MASKS() ^ CAT_PUPPET)
        self.ball_shape.filter = self.free_filter
        self.kick_time = 0.0
        self.space.add(self.ball, self.ball_shape)
        # Soporte: solo choca con el balón, no estorba a las piernas
        only_ball = pymunk.ShapeFilter(categories=CAT_WORLD,
                                       mask=pymunk.ShapeFilter.ALL_MASKS() ^ CAT_PUPPET)
        for a, b in (((self.TEE_X - 13, self.TEE_TOP - 8), (self.TEE_X, self.TEE_TOP)),
                     ((self.TEE_X, self.TEE_TOP), (self.TEE_X + 13, self.TEE_TOP - 8))):
            add_static_segment(self.space, a, b, 3).filter = only_ball
        self._place_ball()
        add_static_segment(self.space, (self.GOAL_LEFT, self.GOAL_TOP),
                           (self.GOAL_RIGHT, self.GOAL_TOP), 4)
        add_static_segment(self.space, (self.GOAL_RIGHT, self.GOAL_TOP), (self.GOAL_RIGHT, FLOOR_Y), 3)
        sensor = pymunk.Poly(self.space.static_body, [
            (self.GOAL_LEFT + 14, self.GOAL_TOP + 8), (self.GOAL_RIGHT - 6, self.GOAL_TOP + 8),
            (self.GOAL_RIGHT - 6, FLOOR_Y), (self.GOAL_LEFT + 14, FLOOR_Y)])
        sensor.sensor = True
        sensor.collision_type = CT_GOAL
        self.space.add(sensor)
        self.space.on_collision(CT_BALL, CT_GOAL, begin=self._goal)
        for kind in (CT_FOOT, CT_PUPPET):
            self.space.on_collision(CT_BALL, kind, post_solve=self._kick)
        self.still_time = 0.0
        self.best_kick = 0.0

    def before_step(self, dt):
        """El muñeco solo toca el balón durante una patada: andando pasa por
        delante, así que el gol exige hacer la pinza."""
        striking = self.game.strike_left > 0
        self.kick_time = KICK_WINDOW if striking else max(0.0, self.kick_time - dt)
        self.ball_shape.filter = pymunk.ShapeFilter() if self.kick_time > 0 else self.free_filter

    @staticmethod
    def _ball_velocity(body, gravity, damping, dt):
        """El balón pierde velocidad al rodar, como sobre una alfombra: hay
        que darle una patada de verdad para que llegue a la portería."""
        pymunk.Body.update_velocity(body, gravity, 1.0, dt)
        if body.position.y > FLOOR_Y - BALL_R - 3:
            body.velocity = body.velocity * BALL_ROLL_DAMPING ** dt
            body.angular_velocity *= BALL_ROLL_DAMPING ** dt

    def _place_ball(self):
        """Pone el balón en el soporte, parado."""
        self.ball.position = (self.TEE_X, self.TEE_TOP - BALL_R - 1)
        self.ball.velocity = (0, 0)
        self.ball.angular_velocity = 0

    def _goal(self, arbiter, space, data):
        """Colisión begin balón-sensor de la portería: ¡gol! (una vez)."""
        if not self.done:
            self.done = True
            self.game.effects.text("¡GOOOL!", self.ball.position + (-60, -60), GOLD, size=64)
            self.game.effects.confetti(self.ball.position)

    def _kick(self, arbiter, space, data):
        """post_solve balón-muñeco: un golpe fuerte es una patada (chispas)."""
        impulse = arbiter.total_impulse.length
        self.best_kick = max(self.best_kick, impulse)
        if arbiter.is_first_contact and impulse > KICK_EFFECT_IMPULSE:
            self.game.effects.burst(self.ball.position, CREAM, 10)

    def after_step(self, dt):
        """Si el balón se queda parado fuera del soporte (en el suelo o sobre
        el larguero), vuelve al soporte y cuenta un intento más."""
        position, speed = self.ball.position, self.ball.velocity.length
        on_tee = abs(position.x - self.TEE_X) < 4 and position.y < self.TEE_TOP
        resting = speed < 25 and not on_tee and not self.done
        self.still_time = self.still_time + dt if resting else 0.0
        if self.still_time > RESPAWN_TIME:
            self._place_ball()
            self.retries += 1
            self.still_time = 0.0
            self.game.effects.text("Otra vez: el balón vuelve al soporte", (self.TEE_X, 380), CREAM)


class BellLevel(Level):
    """Reto 2: tocar la campana del péndulo con fuerza BELL_RINGS veces.

    La campana cuelga de un PivotJoint. En post_solve se mira el impulso del
    golpe del muñeco (arbiter.total_impulse): solo suena por encima de
    BELL_IMPULSE, con un tiempo mínimo entre campanadas."""

    title = "Reto 2: La campana"
    goal = f"Toca la campana con fuerza {BELL_RINGS} veces"
    hint = "Pon al muñeco a la izquierda de la campana, a su altura, y haz la PINZA: manotazo"
    action = "punch"
    spawn_x = 420
    par_time = 25.0
    ANCHOR = Vec2d(660, 96)
    ROPE = 200

    def build(self):
        """Campana colgada del travesaño y manejadores de golpe."""
        mass = 1.6
        self.outline = [(-12, -22), (12, -22), (20, 4), (28, 24), (-28, 24), (-20, 4)]
        self.bell = pymunk.Body(mass, pymunk.moment_for_poly(mass, self.outline))
        self.bell.position = self.ANCHOR + (0, self.ROPE + 22)
        shape = pymunk.Poly(self.bell, self.outline)
        shape.friction = 0.4
        shape.elasticity = 0.4
        shape.collision_type = CT_BELL
        joint = pymunk.PivotJoint(self.space.static_body, self.bell, self.ANCHOR)
        damper = pymunk.DampedRotarySpring(self.space.static_body, self.bell, 0, 0, 3000)
        self.space.add(self.bell, shape, joint, damper)
        for kind in (CT_HAND, CT_FOOT, CT_PUPPET):
            self.space.on_collision(kind, CT_BELL, post_solve=self._hit)
        self.rings = 0
        self.last_ring = -10.0
        self.ring_time = -10.0
        self.best_hit = 0.0

    def _hit(self, arbiter, space, data):
        """post_solve muñeco-campana: suena si el impulso supera el umbral."""
        impulse = arbiter.total_impulse.length
        now = self.game.clock
        self.best_hit = max(self.best_hit, impulse)
        if impulse < BELL_IMPULSE or now - self.last_ring < BELL_COOLDOWN or self.done:
            return
        self.last_ring = now
        self.rings += 1
        self.ring_time = now
        self.game.effects.ring(self.bell.position)
        self.game.effects.text("¡DING!", self.bell.position + (0, -70), GOLD, size=44)
        if self.rings >= BELL_RINGS:
            self.done = True

    def progress_text(self):
        """Campanadas conseguidas."""
        return f"Campanadas: {self.rings}/{BELL_RINGS}"


class KeyLevel(Level):
    """Reto 3: coger la llave del estante con la pinza y soltarla en el cofre.

    El cofre tiene paredes estáticas y un sensor dentro: begin y separate
    llevan la cuenta de las formas de la llave que están dentro. Se supera
    cuando la llave está dentro y nadie la sujeta. Si cae al suelo fuera del
    cofre y se queda quieta, vuelve al estante (cuenta como intento)."""

    title = "Reto 3: La llave"
    goal = "Coge la llave con la pinza y suéltala dentro del cofre"
    hint = "Acerca una mano del muñeco a la llave, haz la pinza, llévala y abre los dedos"
    spawn_x = 330
    par_time = 30.0
    grabbable = True
    SHELF = (150, 250, 430)        # x inicial, x final, altura del estante
    CHEST = (800, 930, 495)        # x izquierda, x derecha, altura del borde

    def build(self):
        """Estante, llave, cofre con sensor y manejadores."""
        left, right, top = self.SHELF
        add_static_segment(self.space, (left, top), (right, top), 4)
        mass = 0.25
        self.key = pymunk.Body(mass, pymunk.moment_for_box(mass, (40, 12)))
        ring = pymunk.Circle(self.key, 8, (-13, 0))
        shaft = pymunk.Poly(self.key, [(-5, -3), (20, -3), (20, 3), (-5, 3)])
        tooth = pymunk.Poly(self.key, [(12, 3), (20, 3), (20, 9), (12, 9)])
        self.key_shapes = [ring, shaft, tooth]
        for shape in self.key_shapes:
            shape.friction = 0.8
            shape.elasticity = 0.2
            shape.collision_type = CT_KEY
        self.space.add(self.key, *self.key_shapes)
        self.objects = [self.key]
        self._place_key()
        chest_left, chest_right, chest_top = self.CHEST
        add_static_segment(self.space, (chest_left, chest_top), (chest_left, FLOOR_Y), 5)
        add_static_segment(self.space, (chest_right, chest_top), (chest_right, FLOOR_Y), 5)
        add_static_segment(self.space, (chest_left, FLOOR_Y - 4), (chest_right, FLOOR_Y - 4), 5)
        sensor = pymunk.Poly(self.space.static_body, [
            (chest_left + 6, chest_top + 15), (chest_right - 6, chest_top + 15),
            (chest_right - 6, FLOOR_Y - 8), (chest_left + 6, FLOOR_Y - 8)])
        sensor.sensor = True
        sensor.collision_type = CT_CHEST
        self.space.add(sensor)
        self.inside = set()
        self.on_floor = set()
        self.space.on_collision(CT_KEY, CT_CHEST, begin=self._enter, separate=self._leave)
        self.space.on_collision(CT_KEY, CT_FLOOR, begin=self._touch_floor, separate=self._leave_floor)
        self.still_time = 0.0

    def _place_key(self):
        """Pone la llave sobre el estante."""
        left, right, top = self.SHELF
        self.key.position = ((left + right) / 2 + 10, top - 10)
        self.key.angle = 0
        self.key.velocity = (0, 0)
        self.key.angular_velocity = 0

    @staticmethod
    def _key_shape(arbiter):
        """Forma de la llave dentro del árbitro."""
        return next(shape for shape in arbiter.shapes if shape.collision_type == CT_KEY)

    def _enter(self, arbiter, space, data):
        """begin llave-sensor del cofre: una forma más dentro."""
        self.inside.add(self._key_shape(arbiter))

    def _leave(self, arbiter, space, data):
        """separate llave-sensor del cofre: una forma menos dentro."""
        self.inside.discard(self._key_shape(arbiter))

    def _touch_floor(self, arbiter, space, data):
        """begin llave-suelo o estante."""
        self.on_floor.add(self._key_shape(arbiter))

    def _leave_floor(self, arbiter, space, data):
        """separate llave-suelo o estante."""
        self.on_floor.discard(self._key_shape(arbiter))

    def after_step(self, dt):
        """Superado con la llave en el cofre y suelta; si queda tirada en el
        suelo, vuelve al estante."""
        held = self.game.grab is not None
        if self.inside and not held and not self.done:
            self.done = True
            self.game.effects.text("¡Guardada!", self.key.position + (0, -60), GOLD, size=52)
            self.game.effects.confetti(self.key.position)
            return
        on_ground = self.key.position.y > FLOOR_Y - 30 and self.on_floor and not self.inside
        resting = self.key.velocity.length < 25 and not held
        self.still_time = self.still_time + dt if on_ground and resting else 0.0
        if self.still_time > RESPAWN_TIME and not self.done:
            self._place_key()
            self.retries += 1
            self.still_time = 0.0
            self.game.effects.text("La llave vuelve al estante", (300, 380), CREAM)


class PlatformLevel(Level):
    """Reto 4 (opcional en el enunciado): mantenerse de pie sobre una
    plataforma que se mueve.

    La plataforma es un cuerpo cinemático con velocidad (arrastra los pies
    por rozamiento). begin/separate pie-plataforma y pie-suelo cuentan qué
    pies tocan cada cosa. Cuenta el tiempo con los dos pies en la plataforma,
    ninguno en el suelo y la cabeza arriba (de pie, no tumbado)."""

    title = "Reto 4: Equilibrio"
    goal = f"Mantente de pie {STAND_TIME:.0f} s sobre la plataforma que se mueve"
    hint = "Sigue a la plataforma con la mano; si un pie toca el suelo, el tiempo baja"
    spawn_x = 300
    par_time = 30.0
    TOP = FLOOR_Y - 46
    HALF_W = 95
    CENTER_X, AMPLITUDE, PERIOD = 580, 230, 7.0

    def build(self):
        """Plataforma cinemática y manejadores de contacto de los pies."""
        self.platform = pymunk.Body(body_type=pymunk.Body.KINEMATIC)
        self.platform.position = (self.CENTER_X, self.TOP + 8)
        shape = pymunk.Poly.create_box(self.platform, (2 * self.HALF_W, 16), 2)
        shape.friction = 1.2
        shape.collision_type = CT_PLATFORM
        self.space.add(self.platform, shape)
        self.on_platform = {}
        self.on_floor = {}
        self.space.on_collision(CT_FOOT, CT_PLATFORM, begin=self._touch(self.on_platform, 1),
                                separate=self._touch(self.on_platform, -1))
        self.space.on_collision(CT_FOOT, CT_FLOOR, begin=self._touch(self.on_floor, 1),
                                separate=self._touch(self.on_floor, -1))
        self.stand = 0.0
        self.time = 0.0

    @staticmethod
    def _touch(counter, change):
        """Crea un callback que suma change a los contactos del pie implicado."""
        def callback(arbiter, space, data):
            """Cuenta un contacto que empieza o termina."""
            body = next(shape.body for shape in arbiter.shapes if shape.collision_type == CT_FOOT)
            counter[body] = max(0, counter.get(body, 0) + change)
        return callback

    def platform_x(self, t):
        """Posición de la plataforma en el instante t: dos senos, para que
        cambie de ritmo y no sea del todo previsible."""
        phase = 2 * math.pi * t / self.PERIOD
        return self.CENTER_X + self.AMPLITUDE * (0.75 * math.sin(phase) + 0.25 * math.sin(2.3 * phase))

    def before_step(self, dt):
        """Mueve la plataforma de un lado a otro (velocidad, no posición)."""
        self.time += dt
        target = self.platform_x(self.time + dt)
        self.platform.velocity = ((target - self.platform.position.x) / dt, 0)

    def standing(self):
        """True si el muñeco está de pie con los dos pies en la plataforma."""
        shins = self.game.puppet.shins()
        on_platform = all(self.on_platform.get(body, 0) > 0 for body in shins)
        on_floor = any(self.on_floor.get(body, 0) > 0 for body in shins)
        # De pie: el torso alto, con las piernas casi estiradas (no sentado)
        upright = self.game.puppet.torso.position.y < self.TOP - STAND_TORSO_HEIGHT
        return on_platform and not on_floor and upright

    def after_step(self, dt):
        """Suma tiempo de pie; con un pie en el suelo se pierde deprisa."""
        if self.done:
            return
        shins = self.game.puppet.shins()
        if self.standing():
            self.stand += dt
        elif any(self.on_floor.get(body, 0) > 0 for body in shins):
            self.stand = max(0.0, self.stand - 2 * dt)
        else:
            self.stand = max(0.0, self.stand - 0.5 * dt)
        if self.stand >= STAND_TIME:
            self.done = True
            self.game.effects.text("¡Equilibrio perfecto!", self.game.puppet.head.position + (0, -90),
                                   GOLD, size=52)
            self.game.effects.confetti(self.game.puppet.head.position)

    def progress_text(self):
        """Tiempo de pie acumulado y, sobre la plataforma, hacia dónde corregir."""
        text = f"De pie: {self.stand:.1f}/{STAND_TIME:.0f} s"
        puppet = self.game.puppet
        over = abs(puppet.torso.position.x - self.platform.position.x) < self.HALF_W
        if over and not self.done and not self.standing():
            low = puppet.torso.position.y >= self.TOP - STAND_TORSO_HEIGHT
            text += "  ¡Sube la mano!" if low else "  ¡Baja la mano!"
        return text


LEVELS = [GoalLevel, BellLevel, KeyLevel, PlatformLevel]


# ---------------------------------------------------------------------------
# 4. JUEGO: ESTADOS, AGARRE CON LA PINZA Y PUNTUACIÓN
# ---------------------------------------------------------------------------
class Effects:
    """Efectos visuales efímeros: textos, chispas, confeti y ondas de sonido."""

    def __init__(self):
        """Lista vacía de efectos."""
        self.items = []

    def text(self, message, position, color, size=36, life=1.4):
        """Texto que sube y se desvanece."""
        self.items.append({"kind": "text", "msg": message, "pos": pygame.Vector2(position),
                           "color": color, "size": size, "t": 0.0, "life": life})

    def burst(self, position, color, count=14):
        """Chispas que salen de un punto."""
        for _ in range(count):
            angle = random.uniform(0, 2 * math.pi)
            speed = random.uniform(80, 260)
            self.items.append({"kind": "spark", "pos": pygame.Vector2(position),
                               "vel": pygame.Vector2(math.cos(angle), math.sin(angle)) * speed,
                               "color": color, "t": 0.0, "life": random.uniform(0.3, 0.6)})

    def confetti(self, position):
        """Confeti de colores para un reto superado."""
        for color in (GOLD, RED, SHIRT, GREEN, CREAM):
            self.burst(position, color, 10)

    def ring(self, position):
        """Ondas del sonido de la campana."""
        self.items.append({"kind": "ring", "pos": pygame.Vector2(position), "t": 0.0, "life": 1.0})

    def update(self, dt):
        """Avanza y elimina los efectos terminados."""
        for item in self.items:
            item["t"] += dt
            if item["kind"] == "spark":
                item["vel"].y += 400 * dt
                item["pos"] += item["vel"] * dt
            elif item["kind"] == "text":
                item["pos"].y -= 30 * dt
        self.items = [item for item in self.items if item["t"] < item["life"]]


class Game:
    """Estados del juego (título, reto, reto superado, final), el espacio de
    Pymunk de cada reto, el agarre con la pinza y la puntuación."""

    def __init__(self):
        """Empieza en la pantalla de título con el escenario del reto 1."""
        self.effects = Effects()
        self.hold = PinchHold()
        self.results = []
        self.clock = 0.0
        self.state = "title"
        self.load_level(0)

    # ---------------- Niveles ----------------
    def load_level(self, index):
        """Crea un espacio nuevo con el escenario, el muñeco y el reto index."""
        self.level_index = index
        self.space = pymunk.Space()
        self.space.gravity = (0, GRAVITY)
        self.space.iterations = 25
        build_stage(self.space)
        self.level = LEVELS[index](self)
        self.puppet = Puppet(self.space, self.level.spawn_x)
        self.level.build()
        self.grab = None            # (restricción, objeto) mientras la mano sujeta algo
        self.strike_left = 0.0      # s que quedan del golpe en marcha
        self.strike_wait = 0.0      # s hasta poder dar otro golpe
        self.was_pinching = True    # una pinza que ya venía hecha no golpea
        self.pinch_ready = False    # ...ni coge objetos: hay que abrirla primero
        self.attached = False       # la cruceta espera a que la mano llegue a ella
        self.needs_recenter = True
        self.level_time = 0.0
        self.banner_time = 3.0
        self.effects.items.clear()

    def restart_level(self):
        """Repite el reto actual desde cero."""
        self.load_level(self.level_index)
        self.state = "play"
        self.hold.reset()

    def start(self):
        """Empieza una partida nueva desde el reto 1."""
        self.results = []
        self.load_level(0)
        self.state = "play"
        self.hold.reset()

    def advance(self):
        """Tras un reto superado: siguiente reto o pantalla final."""
        if self.level_index + 1 < len(LEVELS):
            self.load_level(self.level_index + 1)
            self.state = "play"
        else:
            self.state = "final"
        self.hold.reset()

    def _finish_level(self):
        """Anota tiempo, intentos y puntos del reto superado."""
        level = self.level
        extra = max(0.0, self.level_time - level.par_time)
        points = LEVEL_POINTS - 12 * extra - RETRY_PENALTY * level.retries
        points = int(max(LEVEL_MIN_POINTS, points))
        stars = 3 if points >= 850 else 2 if points >= 550 else 1
        self.results.append({"title": level.title, "time": self.level_time,
                             "retries": level.retries, "points": points, "stars": stars})
        self.state = "level_done"
        self.hold.reset()

    @property
    def total_points(self):
        """Puntos de todos los retos superados."""
        return sum(result["points"] for result in self.results)

    # ---------------- Agarre ----------------
    def _try_grab(self):
        """Con la pinza cerrada, la mano del muñeco más cercana a un objeto
        agarrable (a menos de GRAB_RADIUS) lo coge con un PivotJoint."""
        best = None
        for forearm, hand in self.puppet.hand_points():
            for body in self.level.objects:
                distance = min(shape.point_query(hand).distance for shape in body.shapes)
                if distance < GRAB_RADIUS and (best is None or distance < best[0]):
                    best = (distance, forearm, hand, body)
        if best is None:
            return
        _, forearm, hand, body = best
        joint = pymunk.PivotJoint(forearm, body, hand)
        joint.max_force = 20000
        self.space.add(joint)
        for shape in body.shapes:
            shape.filter = PUPPET_FILTER   # no se pelea con el brazo que la sujeta
        self.grab = (joint, body)
        self.effects.burst(hand, GOLD, 8)

    def _release(self):
        """Suelta el objeto sujeto."""
        joint, body = self.grab
        self.space.remove(joint)
        for shape in body.shapes:
            shape.filter = pymunk.ShapeFilter()
        self.grab = None

    def _update_grab(self, pinch):
        """Coge mientras la pinza está cerrada y suelta al abrirla."""
        if self.grab is not None and (not pinch or self.state != "play"):
            self._release()
        elif self.grab is None and pinch and self.pinch_ready and self.state == "play" \
                and self.level.grabbable:
            self._try_grab()

    def _update_strike(self, pinch, dt):
        """Cerrar la pinza da un golpe (patada o manotazo) si el reto lo usa.
        Hay que abrirla para dar otro."""
        self.strike_wait = max(0.0, self.strike_wait - dt)
        if pinch and not self.was_pinching and self.state == "play" \
                and self.level.action and self.strike_wait == 0:
            self.strike_left = STRIKE_TIME[self.level.action]
            self.strike_wait = STRIKE_COOLDOWN
        self.was_pinching = pinch
        self.pinch_ready = self.pinch_ready or not pinch

    # ---------------- Bucle ----------------
    def update(self, controls, dt):
        """Un fotograma: gestos de menú, cruceta, física y reglas del reto."""
        self.clock += dt
        if self.state in ("title", "level_done", "final"):
            if self.hold.update(controls.pinch, dt):
                self.confirm()
        if self.state == "play":
            self.level_time += dt
        self.banner_time = max(0.0, self.banner_time - dt)

        self._update_strike(controls.pinch, dt)
        if self.needs_recenter:
            controls.recenter = (self.level.spawn_x, Puppet.CROSS_REST_Y)
            self.needs_recenter = False
        elif not self.attached and controls.detected and controls.recenter is None:
            # Si la zona de la mano no cabe donde haría falta, el muñeco no
            # sale corriendo hacia ella (golpearía el balón o la campana)
            self.attached = abs(controls.pos.x - self.puppet.cross.body.position.x) < ATTACH_DISTANCE
        if self.attached:
            self.puppet.cross.follow(controls.pos, controls.tilt, dt)
        else:
            self.puppet.cross.follow((self.level.spawn_x, Puppet.CROSS_REST_Y), 0.0, dt)
        self.level.before_step(dt)
        steps = max(1, math.ceil(dt / PHYSICS_STEP - 1e-9))
        for _ in range(steps):
            if self.strike_left > 0:
                self.puppet.strike(self.level.action, dt / steps)
                self.strike_left -= dt / steps
            self.space.step(dt / steps)
        # Cambios en el espacio solo después del step
        self._update_grab(controls.pinch)
        self.level.after_step(dt)
        if self.state == "play" and self.level.done:
            self._finish_level()
        self.effects.update(dt)

    def confirm(self):
        """Acción del gesto de pinza mantenida (o Enter) según el estado."""
        if self.state == "title":
            self.start()
        elif self.state == "level_done":
            self.advance()
        elif self.state == "final":
            self.start()


# ---------------------------------------------------------------------------
# 5. DIBUJO
# ---------------------------------------------------------------------------
STATUS_TEXT = {
    "mouse": ("Modo ratón: mover = cruceta · rueda = inclinar · clic = pinza", CREAM),
    "no_camera": ("No se pudo abrir la cámara (prueba --camera N o --mouse)", ALERT),
    "no_frame": ("La cámara no da imagen", ALERT),
    "no_hand": ("Enseña una mano a la cámara, con la palma de frente", ALERT),
    "calibrating": ("Calibrando: deja la mano quieta en su postura natural", GOLD),
}


class Renderer:
    """Dibuja el teatro, el muñeco, los retos, los efectos y el marcador."""

    def __init__(self, screen):
        """Prepara las fuentes y el fondo fijo."""
        self.screen = screen
        self.debug = False
        self.fonts = {size: pygame.font.Font(None, size) for size in (20, 24, 30, 36, 44, 52, 64, 80)}
        self.background = self._make_background()
        self.front = self._make_front()

    def font(self, size):
        """Fuente del tamaño más cercano disponible."""
        return self.fonts[min(self.fonts, key=lambda key: abs(key - size))]

    def text(self, message, position, color=CREAM, size=24, center=False, shadow=True):
        """Escribe un texto (con sombra para que se lea sobre cualquier fondo)."""
        font = self.font(size)
        surface = font.render(message, True, color)
        rect = surface.get_rect(center=position) if center else surface.get_rect(topleft=position)
        if shadow:
            self.screen.blit(font.render(message, True, DARK), rect.move(2, 2))
        self.screen.blit(surface, rect)
        return rect

    # ---------------- Fondo ----------------
    def _make_background(self):
        """Pared del fondo, foco de luz y tablas del suelo."""
        surface = pygame.Surface((WIDTH, HEIGHT))
        for y in range(FLOOR_Y):
            shade = y / FLOOR_Y
            surface.fill((int(40 + 25 * shade), int(26 + 12 * shade), int(44 + 8 * shade)),
                         (0, y, WIDTH, 1))
        light = pygame.Surface((WIDTH, HEIGHT), pygame.SRCALPHA)
        pygame.draw.polygon(light, (255, 240, 200, 26), [(470, 0), (630, 0), (900, FLOOR_Y), (200, FLOOR_Y)])
        pygame.draw.ellipse(light, (255, 240, 200, 40), (180, FLOOR_Y - 20, 740, 50))
        surface.blit(light, (0, 0))
        # Tablas del suelo en perspectiva
        surface.fill(WOOD, (0, FLOOR_Y, WIDTH, HEIGHT - FLOOR_Y))
        for row, y in enumerate(range(FLOOR_Y, HEIGHT, 14)):
            pygame.draw.line(surface, WOOD_DARK, (0, y), (WIDTH, y), 2)
            offset = (row * 57) % 130
            for x in range(-offset, WIDTH, 130):
                pygame.draw.line(surface, WOOD_DARK, (x, y), (x, y + 14), 2)
        pygame.draw.rect(surface, (70, 42, 22), (0, HEIGHT - 52, WIDTH, 52))
        pygame.draw.line(surface, GOLD, (0, HEIGHT - 52), (WIDTH, HEIGHT - 52), 3)
        return surface

    def _make_front(self):
        """Telones laterales y bambalina con flecos (por delante de todo)."""
        surface = pygame.Surface((WIDTH, HEIGHT), pygame.SRCALPHA)
        for side_x in (0, WIDTH - CURTAIN_W):
            for index in range(0, CURTAIN_W, 8):
                color = CURTAIN_LIGHT if (index // 8) % 2 else CURTAIN
                surface.fill(color, (side_x + index, 0, 8, HEIGHT - 52))
            edge = side_x + CURTAIN_W if side_x == 0 else side_x
            pygame.draw.line(surface, CURTAIN_DARK, (edge, 0), (edge, HEIGHT - 52), 4)
        surface.fill(CURTAIN, (0, 0, WIDTH, VALANCE_H))
        for x in range(0, WIDTH, 44):
            pygame.draw.ellipse(surface, CURTAIN, (x, VALANCE_H - 18, 44, 34))
            pygame.draw.arc(surface, CURTAIN_DARK, (x, VALANCE_H - 18, 44, 34), math.pi, 2 * math.pi, 3)
        pygame.draw.line(surface, GOLD, (0, VALANCE_H - 4), (WIDTH, VALANCE_H - 4), 3)
        for x in range(10, WIDTH, 22):
            pygame.draw.circle(surface, GOLD, (x, VALANCE_H + 12), 3)
        return surface

    # ---------------- Escena ----------------
    def draw(self, game, controls):
        """Dibuja un fotograma completo."""
        screen = self.screen
        screen.blit(self.background, (0, 0))
        level = game.level
        if isinstance(level, GoalLevel):
            self._draw_goal(level)
        elif isinstance(level, BellLevel):
            self._draw_bell(level, game)
        elif isinstance(level, KeyLevel):
            self._draw_key_level(level, game)
        elif isinstance(level, PlatformLevel):
            self._draw_platform(level)
        self._draw_puppet(game.puppet)
        if isinstance(level, KeyLevel):
            self._draw_key(level.key)
        if isinstance(level, GoalLevel):
            self._draw_ball(level.ball)
        self._draw_strings_and_cross(game.puppet, controls)
        self._draw_effects(game.effects)
        screen.blit(self.front, (0, 0))
        self._draw_hud(game, controls)
        self._draw_preview(controls)
        if game.state == "title":
            self._draw_title(game)
        elif game.state == "level_done":
            self._draw_level_done(game)
        elif game.state == "final":
            self._draw_final(game)
        elif game.banner_time > 0:
            self._draw_banner(game)

    def _draw_limb(self, start, end, color, width=10, outline=DARK):
        """Extremidad con extremos redondeados y contorno oscuro."""
        pygame.draw.line(self.screen, outline, start, end, width + 4)
        pygame.draw.circle(self.screen, outline, start, (width + 4) // 2)
        pygame.draw.circle(self.screen, outline, end, (width + 4) // 2)
        pygame.draw.line(self.screen, color, start, end, width)
        pygame.draw.circle(self.screen, color, start, width // 2)
        pygame.draw.circle(self.screen, color, end, width // 2)

    def _draw_side(self, puppet, side, shade):
        """Brazo y pierna de un lado (shade < 1 oscurece el lado de atrás)."""
        def tone(color):
            """Color oscurecido para el lado de atrás."""
            return tuple(int(channel * shade) for channel in color)
        hip, knee = puppet.limb_ends(f"{side}_thigh")
        _, ankle = puppet.limb_ends(f"{side}_shin")
        shin = puppet.limbs[f"{side}_shin"][0]
        toe = shin.local_to_world((FOOT, SHIN / 2))
        self._draw_limb(hip, knee, tone(PANTS), 12)
        self._draw_limb(knee, ankle, tone(PANTS), 11)
        self._draw_limb(ankle, toe, tone(SHOES), 10)
        shoulder, elbow = puppet.limb_ends(f"{side}_upper_arm")
        _, hand = puppet.limb_ends(f"{side}_forearm")
        return (shoulder, elbow, hand, tone)

    def _draw_arm(self, arm):
        """Brazo: manga, antebrazo y mano."""
        shoulder, elbow, hand, tone = arm
        self._draw_limb(shoulder, elbow, tone(SHIRT), 11)
        self._draw_limb(elbow, hand, tone(SKIN), 9)
        pygame.draw.circle(self.screen, DARK, hand, 8)
        pygame.draw.circle(self.screen, tone(SKIN), hand, 6)

    def _draw_puppet(self, puppet):
        """Muñeco: lado de atrás, torso, cabeza con cara y lado de delante."""
        back_arm = self._draw_side(puppet, "back", 0.68)
        self._draw_arm(back_arm)
        torso = puppet.torso
        corners = [torso.local_to_world(point) for point in
                   ((-TORSO_W / 2, -TORSO_H / 2), (TORSO_W / 2, -TORSO_H / 2),
                    (TORSO_W / 2, TORSO_H / 2), (-TORSO_W / 2, TORSO_H / 2))]
        pygame.draw.polygon(self.screen, SHIRT, corners)
        pygame.draw.polygon(self.screen, DARK, corners, 2)
        belt = [torso.local_to_world(point) for point in
                ((-TORSO_W / 2, TORSO_H / 2 - 12), (TORSO_W / 2, TORSO_H / 2 - 12),
                 (TORSO_W / 2, TORSO_H / 2 - 6), (-TORSO_W / 2, TORSO_H / 2 - 6))]
        pygame.draw.polygon(self.screen, (90, 50, 30), belt)
        for button in (-18, -4):
            pygame.draw.circle(self.screen, CREAM, torso.local_to_world((6, button)), 2)
        front_arm = self._draw_side(puppet, "front", 1.0)
        self._draw_head(puppet.head)
        self._draw_arm(front_arm)

    def _draw_head(self, head):
        """Cabeza de perfil: pelo, ojo, nariz roja, mejilla y sonrisa."""
        center = head.position
        pygame.draw.circle(self.screen, DARK, center, HEAD_R + 2)
        pygame.draw.circle(self.screen, SKIN, center, HEAD_R)
        hair = [head.local_to_world((HEAD_R * math.cos(angle), HEAD_R * math.sin(angle)))
                for angle in [math.pi + step * 0.2 for step in range(0, 10)]]
        hair.append(head.local_to_world((-HEAD_R * 0.2, -HEAD_R * 0.45)))
        pygame.draw.polygon(self.screen, (120, 70, 40), hair)
        pygame.draw.circle(self.screen, DARK, head.local_to_world((7, -4)), 3)
        pygame.draw.circle(self.screen, RED, head.local_to_world((HEAD_R, 1)), 4)
        pygame.draw.circle(self.screen, (240, 140, 130), head.local_to_world((2, 6)), 4)
        smile = [head.local_to_world((4 + 3 * math.cos(angle), 7 + 4 * math.sin(angle)))
                 for angle in [0.2 + step * 0.35 for step in range(8)]]
        pygame.draw.lines(self.screen, DARK, False, smile, 2)

    def _draw_strings_and_cross(self, puppet, controls):
        """Hilos finos y cruceta de madera con su asa."""
        for top, bottom in puppet.string_lines():
            pygame.draw.aaline(self.screen, STRING, top, bottom)
        cross = puppet.cross.body
        bar = [cross.local_to_world(point) for point in
               ((-CROSS_HALF - 6, -6), (CROSS_HALF + 6, -6), (CROSS_HALF + 6, 6), (-CROSS_HALF - 6, 6))]
        handle = [cross.local_to_world(point) for point in ((-5, -40), (5, -40), (5, -4), (-5, -4))]
        pygame.draw.polygon(self.screen, WOOD_DARK, handle)
        pygame.draw.polygon(self.screen, WOOD, bar)
        pygame.draw.polygon(self.screen, WOOD_DARK, bar, 2)
        pygame.draw.circle(self.screen, WOOD, cross.local_to_world((0, -42)), 7)
        pygame.draw.circle(self.screen, WOOD_DARK, cross.local_to_world((0, -42)), 7, 2)
        for offset, _, _ in puppet.strings:
            pygame.draw.circle(self.screen, GOLD, cross.local_to_world((offset, 0)), 3)
        if controls.pinch:
            pygame.draw.circle(self.screen, GOLD, cross.local_to_world((0, -42)), 12, 2)
        if self.debug:
            pygame.draw.circle(self.screen, RED, puppet.cross.control.position, 6, 2)

    def _draw_ball(self, ball):
        """Balón de fútbol con manchas que giran con él."""
        center = ball.position
        pygame.draw.circle(self.screen, DARK, center, BALL_R + 2)
        pygame.draw.circle(self.screen, (245, 245, 245), center, BALL_R)
        for index in range(5):
            spot = ball.local_to_world(Vec2d(BALL_R * 0.62, 0).rotated(index * 2 * math.pi / 5))
            pygame.draw.circle(self.screen, DARK, spot, 4)
        pygame.draw.circle(self.screen, DARK, center, 5)

    def _draw_goal(self, level):
        """Portería con red."""
        left, right, top = level.GOAL_LEFT, level.GOAL_RIGHT, level.GOAL_TOP
        net = pygame.Surface((right - left, FLOOR_Y - top), pygame.SRCALPHA)
        for x in range(0, right - left, 10):
            pygame.draw.line(net, (240, 240, 240, 110), (x, 0), (x, FLOOR_Y - top))
        for y in range(0, FLOOR_Y - top, 10):
            pygame.draw.line(net, (240, 240, 240, 110), (0, y), (right - left, y))
        self.screen.blit(net, (left, top))
        pygame.draw.line(self.screen, (245, 245, 245), (left, top), (right, top), 8)
        pygame.draw.line(self.screen, (245, 245, 245), (left, top), (left, FLOOR_Y), 8)
        pygame.draw.line(self.screen, (200, 200, 200), (right, top), (right, FLOOR_Y), 5)
        # Soporte del balón
        tee_x, tee_top = level.TEE_X, level.TEE_TOP
        pygame.draw.line(self.screen, DARK, (tee_x, FLOOR_Y), (tee_x, tee_top), 6)
        pygame.draw.line(self.screen, (230, 120, 40), (tee_x, FLOOR_Y), (tee_x, tee_top), 3)
        pygame.draw.lines(self.screen, (230, 120, 40), False,
                          [(tee_x - 13, tee_top - 8), (tee_x, tee_top), (tee_x + 13, tee_top - 8)], 4)

    def _draw_bell(self, level, game):
        """Travesaño, cuerda y campana (tiembla un momento al sonar)."""
        anchor = level.ANCHOR
        pygame.draw.rect(self.screen, WOOD_DARK, (anchor.x - 70, anchor.y - 12, 140, 14))
        bell = level.bell
        pygame.draw.line(self.screen, (200, 170, 120), anchor, bell.local_to_world((0, -22)), 3)
        shake = 3 * math.sin(game.clock * 60) if game.clock - level.ring_time < 0.4 else 0
        outline = [bell.local_to_world(Vec2d(*point) + (shake, 0)) for point in level.outline]
        pygame.draw.polygon(self.screen, GOLD, outline)
        pygame.draw.polygon(self.screen, (120, 80, 20), outline, 3)
        pygame.draw.circle(self.screen, (120, 80, 20), bell.local_to_world((shake, 26)), 6)

    def _draw_key_level(self, level, game):
        """Estante con su soporte y cofre de madera con la tapa abierta."""
        left, right, top = level.SHELF
        pygame.draw.line(self.screen, WOOD_DARK, (left + 10, top + 4), (left + 10, FLOOR_Y), 6)
        pygame.draw.rect(self.screen, WOOD, (left - 4, top - 4, right - left + 8, 10))
        pygame.draw.rect(self.screen, DARK, (left - 4, top - 4, right - left + 8, 10), 2)
        chest_left, chest_right, chest_top = level.CHEST
        lid = [(chest_left - 6, chest_top), (chest_left - 30, chest_top - 46),
               (chest_right - 54, chest_top - 62), (chest_right - 24, chest_top - 14)]
        pygame.draw.polygon(self.screen, WOOD_DARK, lid)
        pygame.draw.polygon(self.screen, GOLD, lid, 3)
        pygame.draw.rect(self.screen, (40, 24, 14), (chest_left, chest_top, chest_right - chest_left,
                                                     FLOOR_Y - chest_top))
        if game.grab is not None:
            # Pista: el interior del cofre brilla mientras se lleva la llave
            glow = pygame.Surface((chest_right - chest_left, FLOOR_Y - chest_top), pygame.SRCALPHA)
            glow.fill((255, 210, 90, 50 + int(30 * math.sin(game.clock * 6))))
            self.screen.blit(glow, (chest_left, chest_top))

    def _draw_key(self, key):
        """Llave dorada y frente del cofre (la llave queda dentro)."""
        level_chest = KeyLevel.CHEST
        ring = key.local_to_world((-13, 0))
        pygame.draw.circle(self.screen, (120, 80, 20), ring, 10)
        pygame.draw.circle(self.screen, GOLD, ring, 8)
        pygame.draw.circle(self.screen, (120, 80, 20), ring, 3)
        for points in ([(-5, -3), (20, -3), (20, 3), (-5, 3)], [(12, 3), (20, 3), (20, 9), (12, 9)]):
            polygon = [key.local_to_world(point) for point in points]
            pygame.draw.polygon(self.screen, GOLD, polygon)
            pygame.draw.polygon(self.screen, (120, 80, 20), polygon, 1)
        chest_left, chest_right, chest_top = level_chest
        front = pygame.Rect(chest_left - 6, chest_top + 22, chest_right - chest_left + 12,
                            FLOOR_Y - chest_top - 22)
        pygame.draw.rect(self.screen, WOOD, front)
        for y in range(front.top + 12, front.bottom, 14):
            pygame.draw.line(self.screen, WOOD_DARK, (front.left, y), (front.right, y), 2)
        pygame.draw.rect(self.screen, GOLD, front, 3)
        pygame.draw.rect(self.screen, GOLD, (front.centerx - 8, front.top - 4, 16, 14))
        pygame.draw.rect(self.screen, (60, 60, 60), (chest_left - 6, chest_top - 2, 8, 26))
        pygame.draw.rect(self.screen, (60, 60, 60), (chest_right - 2, chest_top - 2, 8, 26))

    def _draw_platform(self, level):
        """Plataforma móvil con ruedas."""
        body = level.platform
        rect = pygame.Rect(0, 0, 2 * level.HALF_W, 16)
        rect.center = body.position
        pygame.draw.rect(self.screen, (90, 150, 190), rect, border_radius=4)
        pygame.draw.rect(self.screen, DARK, rect, 2, border_radius=4)
        for dx in (-level.HALF_W + 18, level.HALF_W - 18):
            wheel = (rect.centerx + dx, rect.bottom + 12)
            pygame.draw.line(self.screen, (60, 60, 70), (wheel[0], rect.bottom), wheel, 4)
            pygame.draw.circle(self.screen, DARK, wheel, 10)
            pygame.draw.circle(self.screen, (150, 150, 160), wheel, 4)

    def _draw_effects(self, effects):
        """Textos, chispas y ondas."""
        for item in effects.items:
            fade = 1 - item["t"] / item["life"]
            if item["kind"] == "text":
                self.text(item["msg"], item["pos"], item["color"], item["size"], center=True)
            elif item["kind"] == "spark":
                pygame.draw.circle(self.screen, item["color"], item["pos"], max(1, int(4 * fade)))
            elif item["kind"] == "ring":
                for wave in range(3):
                    radius = 30 + 140 * item["t"] + 25 * wave
                    width = max(1, int(5 * fade))
                    rect = pygame.Rect(0, 0, 2 * radius, 2 * radius)
                    rect.center = item["pos"]
                    pygame.draw.arc(self.screen, GOLD, rect, -0.9, 0.9, width)
                    pygame.draw.arc(self.screen, GOLD, rect, math.pi - 0.9, math.pi + 0.9, width)

    # ---------------- Marcador y menús ----------------
    def _draw_hud(self, game, controls):
        """Reto, objetivo, tiempo y puntos arriba; estado de la mano abajo."""
        level = game.level
        if game.state in ("play", "level_done"):
            self.text(level.title, (CURTAIN_W + 14, 8), GOLD, 36)
            self.text(level.goal, (CURTAIN_W + 14, 38), CREAM, 24)
            self.text(f"Tiempo {game.level_time:5.1f} s", (560, 10), CREAM, 30)
            self.text(f"Puntos {game.total_points}", (735, 10), GOLD, 30)
            progress = level.progress_text()
            if progress:
                self.text(progress, (560, 38), CREAM, 24)
        else:
            self.text("La marioneta", (CURTAIN_W + 14, 14), GOLD, 44)
        # Línea de estado sobre el borde del escenario
        message, color = STATUS_TEXT.get(controls.status, ("", CREAM))
        if controls.status in ("ok", "mouse") and game.state == "play":
            hint = level.hint if game.attached else "Lleva la mano hacia el muñeco para cogerlo"
            message = hint + ("" if controls.status == "ok" else "  (modo ratón)")
            color = CREAM
        if game.state == "play" and isinstance(level, KeyLevel) and game.grab is not None:
            message, color = "¡La tienes! Llévala sobre el cofre y abre los dedos", GOLD
        self.text(message, (WIDTH / 2, HEIGHT - 26), color, 26, center=True)
        if controls.pinch and controls.status != "mouse":
            self.text("PINZA", (CURTAIN_W + 10, HEIGHT - 38), GOLD, 26)

    def _draw_preview(self, controls):
        """Miniatura de la webcam con el esqueleto de la mano elegida."""
        rect = PREVIEW_RECT
        pygame.draw.rect(self.screen, DARK, rect.inflate(8, 30).move(0, -11), border_radius=6)
        self.text("WEBCAM", (rect.x + 4, rect.y - 22), CREAM, 20, shadow=False)
        if controls.status == "mouse":
            self.text("modo ratón", rect.center, CREAM, 24, center=True, shadow=False)
            return
        if controls.rgb is None:
            self.text("sin imagen", rect.center, ALERT, 24, center=True, shadow=False)
            return
        import cv2
        rgb = controls.rgb
        camera_h, camera_w = rgb.shape[:2]
        scale = min(rect.width / camera_w, rect.height / camera_h)
        image_w, image_h = max(1, round(camera_w * scale)), max(1, round(camera_h * scale))
        image_x = rect.x + (rect.width - image_w) // 2
        image_y = rect.y + (rect.height - image_h) // 2
        thumbnail = cv2.flip(cv2.resize(rgb, (image_w, image_h), interpolation=cv2.INTER_AREA), 1)
        self.screen.blit(pygame.image.frombuffer(thumbnail.tobytes(), (image_w, image_h), "RGB"),
                         (image_x, image_y))
        chains = ((0, 1, 2, 3, 4), (0, 5, 6, 7, 8), (5, 9, 10, 11, 12),
                  (9, 13, 14, 15, 16), (13, 17, 18, 19, 20), (17, 0))
        if controls.box is not None and controls.box.placed and controls.detected:
            zone = pygame.Rect(image_x + round(controls.box.left * image_w),
                               image_y + round(controls.box.top * image_h),
                               round(HAND_BOX[0] * image_w), round(HAND_BOX[1] * image_h))
            pygame.draw.rect(self.screen, GREEN, zone, 1)
        for index, (landmarks, _) in enumerate(controls.hands):
            color = GOLD if index == controls.hand_index else (150, 150, 150)
            points = [(image_x + round(clamp(1 - point.x, 0, 1) * (image_w - 1)),
                       image_y + round(clamp(point.y, 0, 1) * (image_h - 1))) for point in landmarks]
            for chain in chains:
                pygame.draw.lines(self.screen, color, False, [points[i] for i in chain], 2)
            if index == controls.hand_index and controls.pinch:
                pygame.draw.circle(self.screen, GOLD, points[8], 6, 2)

    def _draw_hold_bar(self, game, center_y, label, center_x=WIDTH / 2):
        """Barra de progreso del gesto de pinza mantenida."""
        width = 320
        left = center_x - width / 2
        self.text(label, (center_x, center_y - 22), CREAM, 26, center=True)
        pygame.draw.rect(self.screen, DARK, (left, center_y, width, 18), border_radius=9)
        pygame.draw.rect(self.screen, GOLD, (left + 3, center_y + 3, (width - 6) * game.hold.progress, 12),
                         border_radius=6)
        pygame.draw.rect(self.screen, CREAM, (left, center_y, width, 18), 2, border_radius=9)

    def _panel(self, rect):
        """Panel semitransparente para los menús."""
        panel = pygame.Surface(rect.size, pygame.SRCALPHA)
        panel.fill((20, 12, 18, 235))
        self.screen.blit(panel, rect.topleft)
        pygame.draw.rect(self.screen, GOLD, rect, 3, border_radius=8)

    def _draw_stars(self, center, count, size=14):
        """Tres estrellas, count de ellas doradas."""
        for index in range(3):
            cx = center[0] + (index - 1) * (size * 2 + 6)
            points = [(cx + (size if step % 2 == 0 else size * 0.45) * math.sin(step * math.pi / 5),
                       center[1] - (size if step % 2 == 0 else size * 0.45) * math.cos(step * math.pi / 5))
                      for step in range(10)]
            pygame.draw.polygon(self.screen, GOLD if index < count else (90, 80, 80), points)

    def _draw_title(self, game):
        """Pantalla de título con las instrucciones, a la derecha para que se
        vea el muñeco y se pueda probar antes de empezar."""
        rect = pygame.Rect(430, 100, 590, 320)
        self._panel(rect)
        self.text("LA MARIONETA", (rect.centerx, rect.y + 40), GOLD, 64, center=True)
        lines = ["Tu mano es la cruceta: muévela y el muñeco la sigue.",
                 "Inclina la mano para mover brazos y piernas.",
                 "Sube la mano para saltar; bájala para agacharte.",
                 "Pinza (pulgar + índice): chuta, golpea o coge, según el reto.",
                 f"{len(LEVELS)} retos: gol, campana, llave y equilibrio."]
        for row, line in enumerate(lines):
            self.text(line, (rect.centerx, rect.y + 92 + row * 30), CREAM, 26, center=True)
        self._draw_hold_bar(game, rect.bottom - 38, "Mantén la pinza para empezar (o Enter)",
                            rect.centerx)

    def _draw_banner(self, game):
        """Cartel breve al empezar un reto."""
        rect = pygame.Rect(270, 150, 560, 100)
        self._panel(rect)
        self.text(game.level.title, (WIDTH / 2, rect.y + 32), GOLD, 44, center=True)
        self.text(game.level.goal, (WIDTH / 2, rect.y + 72), CREAM, 28, center=True)

    def _draw_level_done(self, game):
        """Reto superado: tiempo, intentos, puntos y estrellas."""
        result = game.results[-1]
        rect = pygame.Rect(300, 110, 500, 250)
        self._panel(rect)
        self.text("¡Reto superado!", (WIDTH / 2, rect.y + 36), GOLD, 52, center=True)
        self.text(f"Tiempo: {result['time']:.1f} s    Reintentos: {result['retries']}",
                  (WIDTH / 2, rect.y + 82), CREAM, 30, center=True)
        self.text(f"+{result['points']} puntos", (WIDTH / 2, rect.y + 116), CREAM, 36, center=True)
        self._draw_stars((WIDTH / 2, rect.y + 152), result["stars"])
        last = game.level_index + 1 >= len(LEVELS)
        self._draw_hold_bar(game, rect.bottom - 40,
                            "Mantén la pinza: " + ("ver el resultado" if last else "siguiente reto"))

    def _draw_final(self, game):
        """Pantalla final con la tabla de retos y el total."""
        rect = pygame.Rect(220, 90, 660, 380)
        self._panel(rect)
        self.text("¡Fin de la función!", (WIDTH / 2, rect.y + 38), GOLD, 64, center=True)
        for row, result in enumerate(game.results):
            y = rect.y + 92 + row * 42
            self.text(result["title"], (rect.x + 30, y), CREAM, 30)
            self.text(f"{result['time']:.1f} s", (rect.x + 330, y), CREAM, 30)
            self.text(f"{result['points']}", (rect.x + 430, y), GOLD, 30)
            self._draw_stars((rect.x + 570, y + 10), result["stars"], 10)
        self.text(f"Total: {game.total_points} puntos", (WIDTH / 2, rect.bottom - 100), GOLD, 44,
                  center=True)
        self._draw_hold_bar(game, rect.bottom - 40, "Mantén la pinza para jugar otra vez")


# ---------------------------------------------------------------------------
# 6. BUCLE PRINCIPAL
# ---------------------------------------------------------------------------
def parse_args(argv=None):
    """Opciones de la línea de órdenes."""
    parser = argparse.ArgumentParser(description="La marioneta: teatro controlado con una mano")
    parser.add_argument("--mouse", action="store_true", help="jugar con el ratón, sin cámara")
    parser.add_argument("--camera", type=int, default=0, help="índice de la webcam")
    parser.add_argument("--ventana", action="store_true", help="arrancar en ventana")
    return parser.parse_args(argv)


def open_hand_tracker(camera_index):
    """Abre la cámara y MediaPipe en hilos. Devuelve (tracker, cerrar)."""
    import cv2
    import mediapipe as mp
    if not MODEL_PATH.exists():
        print("Descargando el modelo hand_landmarker.task...")
        partial = MODEL_PATH.with_suffix(".download")
        urlretrieve(MODEL_URL, partial)
        partial.replace(MODEL_PATH)
    camera = cv2.VideoCapture(camera_index)
    if not camera.isOpened():
        print(f"No se pudo abrir la cámara {camera_index}. Usa --camera N o --mouse.")
        return NoCameraTracker(), camera.release
    camera.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    camera.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
    options = mp.tasks.vision.HandLandmarkerOptions(
        base_options=mp.tasks.BaseOptions(model_asset_path=str(MODEL_PATH)),
        running_mode=mp.tasks.vision.RunningMode.VIDEO,
        num_hands=2,
        min_hand_detection_confidence=MIN_CONFIDENCE,
        min_hand_presence_confidence=MIN_CONFIDENCE)
    try:
        landmarker = mp.tasks.vision.HandLandmarker.create_from_options(options)
    except Exception:
        camera.release()
        raise
    tracker = HandThread(camera, landmarker)

    def close():
        """Para los hilos y libera la cámara y MediaPipe."""
        if tracker.stop():
            camera.release()   # con un hilo colgado en read() no se libera
        landmarker.close()
    return tracker, close


def main(argv=None):
    """Arranca pygame, el seguimiento (cámara o ratón) y el bucle del juego."""
    args = parse_args(argv)
    pygame.init()
    flags = pygame.SCALED | (0 if args.ventana else pygame.FULLSCREEN)
    screen = pygame.display.set_mode((WIDTH, HEIGHT), flags)
    pygame.display.set_caption("La marioneta - SIPC P3")
    close = None
    try:
        if args.mouse:
            controller, tracker = MouseController(), None
        else:
            tracker, close = open_hand_tracker(args.camera)
            controller = HandController()
        run(screen, controller, tracker)
    finally:
        if close is not None:
            close()
        pygame.quit()


def run(screen, controller, tracker, max_frames=None):
    """Bucle del juego. max_frames sirve para pruebas automáticas."""
    clock = pygame.time.Clock()
    game = Game()
    renderer = Renderer(screen)
    dt = 1 / FPS
    frames = 0
    running = True
    while running:
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                running = False
            elif event.type == pygame.KEYDOWN:
                if event.key == pygame.K_ESCAPE:
                    running = False
                elif event.key == pygame.K_r and game.state == "play":
                    game.restart_level()
                elif event.key in (pygame.K_RETURN, pygame.K_SPACE):
                    game.confirm()
                elif event.key == pygame.K_d:
                    renderer.debug = not renderer.debug
                elif event.key == pygame.K_F11:
                    pygame.display.toggle_fullscreen()
            if tracker is None:
                controller.handle_event(event)
        if tracker is None:
            controls = controller.update()
        else:
            controls = controller.update(tracker.snapshot(), time.monotonic(), dt)
        game.update(controls, dt)
        renderer.draw(game, controls)
        pygame.display.flip()
        frames += 1
        if max_frames is not None and frames >= max_frames:
            break
        # Tiempo real del fotograma, limitado para no dar saltos enormes
        dt = min(clock.tick(FPS) / 1000, MAX_FRAME_DT) or 1 / FPS
    return game


if __name__ == "__main__":
    main()
