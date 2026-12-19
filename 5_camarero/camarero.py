"""
EL CAMARERO EQUILIBRISTA
Práctica 3 SIPC: interacción con un motor de física 2D (Pymunk) a través del
reconocimiento de gestos (MediaPipe).

Vista lateral de un restaurante. La mano abierta del jugador, mirando a la
cámara, es una BANDEJA: su posición mueve la bandeja y su inclinación (como un
volante) la inclina. La bandeja es un cuerpo DINÁMICO de Pymunk que sigue a la
mano con un PivotJoint (posición) y un GearJoint (ángulo) de fuerza limitada.

Hay que recoger la comanda de la barra (meter la bandeja por debajo y subirla
despacio), llevarla hasta la mesa esquivando obstáculos y dejarla bajando la
bandeja con cuidado a través del mantel. Lo que cae o choca fuerte se rompe.

Física y colisiones (Pymunk):
  * Platos, tazas, vasos, copas, botellas y pisos de tarta son cuerpos
    dinámicos con su forma aproximada (Poly y Circle), su masa, rozamiento y
    elasticidad. La botella vuelca fácil, los platos deslizan.
  * post_solve: un objeto que recibe un impulso por encima de su umbral se
    rompe en fragmentos (que se crean después del step).
  * begin/separate con un sensor sobre la mesa: los objetos quietos dentro
    del sensor, apoyados en el mantel, cuentan como servidos.
  * begin/separate con la corriente de aire de un ventilador, que empuja los
    objetos que están dentro.
  * Lámparas colgantes (PinJoint), puerta batiente de la cocina (PivotJoint,
    DampedRotarySpring y RotaryLimitJoint) y un gato que salta.

Controles: ESC salir · R reiniciar nivel · ESPACIO = pinza · F11 pantalla completa
Sin cámara: python camarero.py --mouse
  (ratón = posición, rueda o Q/E = inclinación, clic izquierdo mantenido = pinza)
"""

import argparse
from dataclasses import dataclass
import math
from pathlib import Path
import random
import threading
import time
from urllib.request import urlretrieve

import cv2
import pygame
import pymunk
from pymunk.vec2d import Vec2d


# ---------------------------------------------------------------------------
# 1. CONFIGURACIÓN
# ---------------------------------------------------------------------------
MODEL_PATH = Path(__file__).with_name("hand_landmarker.task")
MODEL_URL = ("https://storage.googleapis.com/mediapipe-models/hand_landmarker/"
             "hand_landmarker/float16/1/hand_landmarker.task")
CAMERA_INDEX = 0

WIDTH, HEIGHT = 1280, 720
FPS = 60
CEILING_Y = 52               # techo del restaurante (debajo, el marcador)
FLOOR_Y = 600                # suelo (debajo, el panel de estado)
GRAVITY = 1400.0             # px/s²
MAX_SUBSTEP = 1 / 240        # s: paso máximo de la simulación
MAX_FRAME_DT = 1 / 15        # s: tope del dt real de un fotograma

# Seguimiento de la mano
MAX_SAMPLE_AGE = 0.4         # s: un resultado más viejo cuenta como «sin mano»
LOSS_GRACE = 0.35            # s: un corte más corto no suelta la pinza
HAND_MEMORY = 1.0            # s: una mano que vuelve antes conserva su identidad
HAND_JUMP, HAND_JUMP_SPEED, HAND_JUMP_MAX = 0.20, 2.5, 0.60   # alto de imagen: salto creíble entre resultados
POSE_MEMORY = 6.0               # s: si la mano vuelve antes, conserva su zona y su postura natural
HAND_SCALE_RATIO = 1.7          # cambio de tamaño creíble de la misma mano
SWAP_RATIO, SWAP_TIME = 1.25, 0.5   # cambiar de mano: la otra se ve un 25 % más grande durante 0,5 s
MIN_CONFIDENCE = 0.5            # confianza mínima de MediaPipe (las manos falsas las descarta same_hand)
CALIBRATION_TIME = 0.5       # s: se mide la postura natural de la mano nueva
HAND_BOX = (0.40, 0.34)       # ancho y alto de la zona de la mano (fracción de la imagen)
HAND_VIEW = (0.10, 0.90, 0.22, 0.86)   # u_min, u_max, v_min, v_max: donde la cámara ve entera la mano
GLIDE_SPEED = 130            # px/s: al volver o estrenar mano, la bandeja se desliza hasta ella
GLIDE_GAP = 0.1              # s sin ver la mano a partir de los que se desliza en vez de saltar
TRAY_LEASH = 60              # px: si la bandeja se engancha, la pose pedida no se aleja más
POS_MIN_CUTOFF, POS_BETA = 0.9, 0.006     # One Euro de la posición (px)
ROLL_MIN_CUTOFF, ROLL_BETA = 0.7, 0.3     # One Euro de la inclinación (rad)
TILT_DEADZONE = math.radians(3)           # inclinaciones menores no cuentan
TILT_GAIN = 1.3              # inclinación de la bandeja / de la mano
TILT_LIMIT = math.radians(30)
PINCH_CLOSE = 0.30
PINCH_OPEN = 0.48
RELEASE_DELTA = 0.18         # soltar = abrir esto por encima de lo más cerrado
RELEASE_FLOOR = 0.40
PINCH_HOLD = 0.8             # s de pinza mantenida para pulsar un «botón»

# Bandeja
TRAY_WIDTH, TRAY_THICKNESS = 240, 10
TRAY_MASS = 3.0
TRAY_FRICTION = 1.0
TRAY_MAX_FORCE = 9.0e4       # fuerza del PivotJoint: sin ella la bandeja no responde
TRAY_MAX_BIAS = 1400.0       # px/s: velocidad máxima de corrección de la posición
GEAR_MAX_FORCE = 5.0e6       # par del GearJoint
GEAR_MAX_BIAS = 8.0          # rad/s
TRAY_RESPONSE = 10.0         # rad/s: muelle crítico que lleva la bandeja a la mano
RECOVER_SPEED = 260.0        # px/s: velocidad al recuperar la mano (calibrando)
TRAY_MIN_X, TRAY_MAX_X = 140, 1140
TRAY_MIN_Y, TRAY_MAX_Y = 120, 585

# Objetos y servicio
FLOOR_FRAGILITY = 0.45       # contra el suelo se rompen con menos impulso
REST_SPEED = 18.0            # px/s: por debajo, el objeto está quieto
REST_SPIN = 0.5              # rad/s
SERVE_TIME = 0.5             # s quieto sobre la mesa para contar como servido
FLOOR_TIME = 0.3             # s en el suelo: roto aunque cayera suave
LOST_TIME = 1.5              # s quieto en un sitio que no es la mesa ni la barra
UPRIGHT_LIMIT = math.radians(30)  # más inclinado sobre la mesa = volcado
ZONE_HEIGHT = 130            # alto del sensor de servicio sobre la mesa
BREAK_PENALTY = 40
TIP_PER_SECOND = 3
CLEAN_BONUS = 100
END_DELAY = 1.5              # s entre el último objeto y la pantalla de resultado
MAX_FRAGMENTS = 220
FRAGMENT_LIFETIME = 7.0

# Obstáculos
LAMP_DRIVE = 260.0           # px/s²: empuje que mantiene el balanceo
DOOR_STIFFNESS = 2.4e6       # muelle de la puerta al abrirse (~0,6 s)
DOOR_DAMPING = 1.2e6
DOOR_CLOSE_SOFTNESS = 0.3    # al cerrarse el muelle es más blando: tarda más
DOOR_OPEN_ANGLE = 1.55       # rad: la puerta se abre hacia el comedor (derecha)
DOOR_WARNING = 0.9           # s de aviso antes de abrirse
DRAFT_GAIN = 2.6             # fuerza del aire por px² de silueta del objeto (/30)
CAT_JUMP_SPEED = 800.0       # px/s: llega más alto que la bandeja cargada
CAT_CROUCH = 0.9             # s agachado antes de saltar (aviso)
CAT_PATIENCE = (1.0, 1.6)    # s que espera bajo la bandeja antes de agacharse
CAT_RANGE = 200              # px: distancia a la que ve la bandeja
CAT_LEASH = 110              # px que se aleja de su sitio
CAT_WALK = 170               # px/s andando

# Colisiones: tipos (callbacks) y categorías (qué choca con qué)
FLOOR, WALL, BAR, TABLE, SERVED, TRAY, DISH = 1, 2, 3, 4, 5, 6, 7
FRAGMENT, OBSTACLE, ZONE, DRAFT, OTHER_TABLE = 8, 9, 10, 11, 12
CAT_STATIC, CAT_FURNITURE, CAT_TRAY, CAT_DISH = 0b1, 0b10, 0b100, 0b1000
CAT_FRAGMENT, CAT_OBSTACLE, CAT_SENSOR = 0b10000, 0b100000, 0b1000000
ALL = 0b1111111
STATIC_FILTER = pymunk.ShapeFilter(categories=CAT_STATIC, mask=ALL)
# La bandeja atraviesa la barra y la mesa: así recoge y deja la comanda
FURNITURE_FILTER = pymunk.ShapeFilter(categories=CAT_FURNITURE, mask=CAT_DISH | CAT_FRAGMENT)
TRAY_FILTER = pymunk.ShapeFilter(categories=CAT_TRAY, mask=CAT_STATIC | CAT_DISH | CAT_OBSTACLE)
DISH_FILTER = pymunk.ShapeFilter(
    categories=CAT_DISH,
    mask=CAT_STATIC | CAT_FURNITURE | CAT_TRAY | CAT_DISH | CAT_OBSTACLE | CAT_SENSOR)
FRAGMENT_FILTER = pymunk.ShapeFilter(categories=CAT_FRAGMENT, mask=CAT_STATIC | CAT_FURNITURE)
OBSTACLE_FILTER = pymunk.ShapeFilter(categories=CAT_OBSTACLE, mask=CAT_TRAY | CAT_DISH)
CAT_FILTER = pymunk.ShapeFilter(categories=CAT_OBSTACLE, mask=CAT_STATIC | CAT_TRAY | CAT_DISH)
SENSOR_FILTER = pymunk.ShapeFilter(categories=CAT_SENSOR, mask=CAT_DISH)

# Colores
CREAM = (248, 240, 222)
DARK = (30, 24, 26)
GOLD = (240, 190, 70)
RED = (230, 70, 60)
GREEN = (110, 220, 120)
ORANGE = (250, 160, 60)
GREY = (170, 165, 160)
WALL_COLOR = (112, 38, 46)
WALL_STRIPE = (98, 32, 40)
WAINSCOT = (70, 40, 30)
FLOOR_COLOR = (150, 100, 60)
FLOOR_LINE = (120, 78, 45)
WOOD = (96, 58, 34)
WOOD_LIGHT = (140, 88, 50)
CLOTH = (246, 244, 236)
SILVER = (205, 210, 218)

FRAGMENT_COLORS = {
    "glass": [(190, 232, 250), (140, 200, 235), (225, 245, 255)],
    "green_glass": [(70, 190, 90), (40, 130, 60), (120, 220, 120)],
    "ceramic": [(250, 250, 244), (230, 228, 220), (80, 120, 190)],
    "cake": [(252, 196, 214), (255, 250, 250), (130, 74, 44), (220, 40, 60)],
}


def clamp(value, low, high):
    """Limita value al intervalo [low, high]."""
    return max(low, min(high, value))


def wrap_angle(angle):
    """Lleva un ángulo al intervalo [-pi, pi)."""
    return (angle + math.pi) % (2 * math.pi) - math.pi


def trapezoid(bottom_width, top_width, height, bottom=0.0):
    """Vértices de un trapecio con la base en y=bottom (y crece hacia abajo)."""
    return [(-bottom_width / 2, bottom), (bottom_width / 2, bottom),
            (top_width / 2, bottom - height), (-top_width / 2, bottom - height)]


@dataclass
class DishKind:
    """Tipo de objeto de la comanda: forma, material y comportamiento."""
    label: str
    material: str          # clave de FRAGMENT_COLORS
    parts: list            # [("poly", vértices, masa) o ("circle", radio, centro, masa)]
    height: float          # alto total (px), para apilar y para el aire
    width: float
    friction: float
    elasticity: float
    fragility: float       # cambio de velocidad (px/s) que lo rompe
    value: int             # puntos al servirlo
    feminine: bool = False  # para concordar los mensajes («taza rota»)

    def word(self, masculine):
        """Adapta un participio en masculino al género del objeto."""
        return masculine[:-1] + "a" if self.feminine else masculine


DISH_KINDS = {
    # Plato: ancho y plano, resbala (poco rozamiento)
    "plate": DishKind("plato", "ceramic", [("poly", trapezoid(56, 76, 9), 0.6)],
                      9, 76, 0.42, 0.10, 520, 60),
    "cup": DishKind("taza", "ceramic", [("poly", trapezoid(26, 34, 28), 0.35)],
                    28, 34, 0.60, 0.10, 480, 80, True),
    "glass": DishKind("vaso", "glass", [("poly", trapezoid(24, 30, 38), 0.30)],
                      38, 30, 0.55, 0.15, 420, 80),
    # Copa: base ancha y ligera, cáliz arriba: centro de masas alto
    "wine": DishKind("copa", "glass", [
        ("poly", trapezoid(30, 30, 4), 0.10),
        ("poly", trapezoid(5, 5, 24, -4), 0.04),
        ("poly", [(-5, -28), (5, -28), (14, -40), (14, -58), (-14, -58), (-14, -40)], 0.22),
    ], 58, 30, 0.55, 0.15, 360, 120, True),
    # Botella: alta y estrecha, vuelca enseguida
    "bottle": DishKind("botella", "green_glass", [
        ("poly", trapezoid(26, 26, 60), 1.0),
        ("poly", [(-13, -60), (13, -60), (5, -74), (5, -92), (-5, -92), (-5, -74)], 0.12),
    ], 92, 26, 0.50, 0.10, 480, 150, True),
    # Pisos de tarta: pegajosos (mucho rozamiento), blandos y pesados
    "cake_large": DishKind("tarta", "cake", [("poly", trapezoid(92, 92, 30), 1.4)],
                           30, 92, 0.85, 0.0, 400, 150, True),
    "cake_medium": DishKind("tarta", "cake", [("poly", trapezoid(68, 68, 26), 0.9)],
                            26, 68, 0.85, 0.0, 400, 150, True),
    "cake_small": DishKind("tarta", "cake", [("poly", trapezoid(44, 44, 24), 0.5),
                                             ("circle", 6, (0, -29), 0.02)],
                           30, 44, 0.85, 0.0, 400, 150, True),
}

BAR_RECT = (40, 310, 420)        # x0, x1, y de la superficie de la barra

# Niveles: la mesa es (x0, x1, y de la superficie). Los objetos se colocan en
# la barra: (tipo, desplazamiento desde el centro de la barra, índice del
# objeto sobre el que se apila o None).
LEVELS = [
    dict(name="1. Desayuno tranquilo",
         hint="Recoge la comanda y llévala a la mesa del fondo",
         table=(980, 1200, 440), required=2, time=75,
         dishes=[("plate", -60, None), ("cup", -60, 0), ("glass", 55, None)],
         diners=[dict(rect=(560, 720, 470), vase=False)],
         lamps=[(820, 150, 0.22, 0.0)], draft=None, door=None, cat=None),
    dict(name="2. Hora punta",
         hint="Cuidado con las lámparas y con el ventilador",
         table=(1000, 1210, 410), required=3, time=90,
         dishes=[("plate", -70, None), ("plate", -70, 0), ("glass", -70, 1),
                 ("wine", 15, None), ("bottle", 70, None)],
         diners=[dict(rect=(540, 760, 425), vase=True)],
         lamps=[(470, 155, 0.40, 0.0), (870, 160, 0.42, 1.9)],
         draft=dict(rect=(580, 130, 1110, 370), strength=1.0, strong=2.2, weak=3.0,
                    fan=(1190, 230)),
         door=None, cat=None),
    dict(name="3. Cena de gala",
         hint="La puerta de la cocina se abre sola y el gato salta",
         table=(1010, 1220, 420), required=4, time=110,
         dishes=[("cake_large", -55, None), ("cake_medium", -55, 0), ("cake_small", -55, 1),
                 ("wine", 22, None), ("wine", 60, None), ("bottle", 98, None)],
         diners=[], lamps=[], draft=None,
         door=dict(x=600, hinge_y=230, length=280, cycle=8.0, open=4.2),
         cat=dict(x=900)),
]


# ---------------------------------------------------------------------------
# 2. SEGUIMIENTO DE LA MANO (MediaPipe)
# ---------------------------------------------------------------------------
def palm_sample(hand, world, aspect):
    """Devuelve centro de la palma, tamaño aparente, inclinación y pinza.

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

    # Tamaño aparente robusto al giro: el segmento de la palma menos acortado
    # en la imagen da la escala (imagen / 3D)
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
        roll = (roll + math.pi / 2) % math.pi - math.pi / 2
    thumb, fingertip = hand[4], hand[8]
    gap = math.hypot((thumb.x - fingertip.x) * aspect, thumb.y - fingertip.y)
    # Pinza: la menor entre la medida 2D (nunca sale de más) y la 3D (no
    # cambia al girar la mano)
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
    """Filtro One Euro (Casiez et al., 2012): un paso bajo cuyo corte sube
    con la velocidad. Con la mano quieta suaviza mucho (quita el temblor de
    MediaPipe); al moverla rápido apenas añade retraso."""

    def __init__(self, min_cutoff, beta, derivative_cutoff=1.0):
        """Crea el filtro con su corte mínimo y su sensibilidad a la velocidad."""
        self.min_cutoff = min_cutoff
        self.beta = beta
        self.derivative_cutoff = derivative_cutoff
        self.value = None
        self.speed = 0.0
        self.time = None

    @staticmethod
    def _alpha(cutoff, dt):
        """Coeficiente del paso bajo para una frecuencia de corte y un dt."""
        tau = 1 / (2 * math.pi * cutoff)
        return 1 / (1 + tau / dt)

    def reset(self):
        """Olvida el estado: el siguiente valor se toma tal cual."""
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


class TrayHand:
    """Control de la bandeja con UNA mano.

    Posición de la palma -> posición de la bandeja; inclinación de la palma
    (relativa a su postura natural, medida al aparecer) -> ángulo de la
    bandeja. Con dos manos se usa la más grande (la más cercana a la cámara)
    y después la más cercana a su última posición, para no saltar de una a
    otra. La pinza (pulgar + índice) sirve para los menús."""

    def __init__(self):
        """Estado inicial: sin mano, bandeja en el centro y recta."""
        self.target = pygame.Vector2((TRAY_MIN_X + TRAY_MAX_X) / 2, 300)
        self.tilt = 0.0
        self.visible = False
        self.calibrating = False
        self.pinching = False
        self.index = None             # índice de la mano usada (vista previa)
        self.seen = -1e9              # última vez que se vio
        self.last_center = None
        self.last_scale = 1.0
        self.last_side = 0           # izquierda o derecha (palm_side)
        self.swap = HandSwap()
        self.box = HandBox()
        self.returning = False                # la mano acaba de volver tras perderse
        self.swapped = False                  # este resultado estrena mano
        self.offset = pygame.Vector2(0, 0)    # salto al estrenar mano, que se va absorbiendo
        self.offset_time = None
        self.roll_neutral = None
        self.calibration_end = 0.0
        self.calibration_rolls = []
        self.pinch_min = 1.0
        self.pos_filter = OneEuroFilter(POS_MIN_CUTOFF, POS_BETA)
        self.roll_filter = OneEuroFilter(ROLL_MIN_CUTOFF, ROLL_BETA)

    def _choose(self, samples, now):
        """Elige la mano que controla entre las muestras válidas."""
        if not samples:
            return None
        if now - self.seen < HAND_MEMORY and self.last_center is not None:
            found = same_hand(samples, self.last_center, self.last_scale, self.last_side, now - self.seen)
            swap = self.swap.update(samples, found, now) if found else None
            self.swapped = swap is not None
            if found is None:
                self.swap.since = None   # sin la mano que controla no hay cambio que contar
            return swap or found
        return max(samples, key=lambda item: item[1][1])

    def _update_position(self, u, v, now):
        """Lleva la mano, en (u, v) de la imagen, a la posición de la bandeja."""
        width, height = TRAY_MAX_X - TRAY_MIN_X, TRAY_MAX_Y - TRAY_MIN_Y
        fresh = not self.box.placed or self.returning
        self.returning = False
        if not self.box.placed:
            self.box.place(u, v, (self.target.x - TRAY_MIN_X) / width,
                           (self.target.y - TRAY_MIN_Y) / height)
        part_x, part_y = self.box.read(u, v)
        raw = pygame.Vector2(TRAY_MIN_X + part_x * width, TRAY_MIN_Y + part_y * height)
        filtered = pygame.Vector2(self.pos_filter(raw, now))
        if fresh:
            # La bandeja no salta a la mano nueva (tiraría los platos): si la
            # zona no cabe donde haría falta, la diferencia se absorbe poco a poco
            self.offset = self.target - filtered
        elif self.offset.length() > 0:
            # A velocidad constante: un arranque rápido tiraría los platos
            left = max(0.0, self.offset.length() - GLIDE_SPEED * (now - self.offset_time))
            self.offset = self.offset.normalize() * left
        self.offset_time = now
        wanted = filtered + self.offset
        self.target = pygame.Vector2(clamp(wanted.x, TRAY_MIN_X, TRAY_MAX_X),
                                     clamp(wanted.y, TRAY_MIN_Y, TRAY_MAX_Y))
        self.offset = self.target - filtered

    def rebase(self, position):
        """La bandeja está enganchada en position: lo que la mano ha avanzado
        de más se recupera deslizándose, no de un tirón al soltarse."""
        self.offset += pygame.Vector2(position) - self.target
        self.target = pygame.Vector2(position)

    def update(self, hands, aspect, now=None):
        """Procesa un resultado nuevo de MediaPipe (lista de (landmarks, world))."""
        now = time.monotonic() if now is None else now
        samples = [(i, palm_sample(lm, world, aspect)) for i, (lm, world) in enumerate(hands)]
        chosen = self._choose([item for item in samples if item[1] is not None], now)
        if chosen is None:
            self.index = None
            if now - self.seen > LOSS_GRACE:
                # Un corte más breve no frena la bandeja en seco: termina de
                # llegar adonde iba
                self.visible = False
                self.pinching = False
            return
        self.index, (center, self.last_scale, roll, gap, side) = chosen
        other = other_side(side, self.last_side)
        self.last_side = side or (0 if other else self.last_side)
        away = now - self.seen
        if not self.swapped and not other and HAND_MEMORY < away < POSE_MEMORY and self.roll_neutral is not None:
            # La misma mano tras perderse (al moverla rápido sale borrosa):
            # conserva su zona y su postura, y la bandeja se desliza hasta ella
            self.pos_filter.reset()
            self.roll_filter.reset()
            self.returning = True
        elif not self.swapped and GLIDE_GAP < away <= HAND_MEMORY:
            self.returning = True          # corte corto: tampoco salta
            self.pos_filter.reset()
        elif self.swapped or away > HAND_MEMORY:
            self.swapped = False
            self.box.placed = False
            # Mano nueva: se calibra su postura natural y se olvida la pinza
            self.calibrating = True
            self.roll_neutral = None
            self.calibration_end = now + CALIBRATION_TIME
            self.calibration_rolls = []
            self.pinching = False
            self.pos_filter.reset()
            self.roll_filter.reset()
        self.visible = True
        self.seen = now
        self.last_center = center

        # Posición: la zona de la mano abarca toda la sala. Se coloca cuando la
        # mano ya está quieta en su sitio (al acabar la calibración)
        if not self.calibrating:
            self._update_position(center.x / aspect, center.y, now)

        # Inclinación relativa a la postura natural, con zona muerta
        if roll is not None:
            if self.calibrating:
                self.calibration_rolls.append(roll)
                self.tilt = 0.0
                if now >= self.calibration_end:
                    ordered = sorted(self.calibration_rolls)
                    self.roll_neutral = ordered[len(ordered) // 2]
                    self.calibrating = False
            else:
                relative = (roll - self.roll_neutral + math.pi / 2) % math.pi - math.pi / 2
                relative = math.copysign(max(0.0, abs(relative) - TILT_DEADZONE), relative)
                # Mano girada a la derecha del jugador (horario) = bandeja con
                # el lado derecho abajo (ángulo positivo con el eje y hacia abajo)
                wanted = clamp(-relative * TILT_GAIN, -TILT_LIMIT, TILT_LIMIT)
                self.tilt = self.roll_filter(wanted, now)
        elif self.calibrating and now >= self.calibration_end and self.calibration_rolls:
            # Palma de punta justo al acabar: vale lo medido hasta ahora
            ordered = sorted(self.calibration_rolls)
            self.roll_neutral = ordered[len(ordered) // 2]
            self.calibrating = False

        # Pinza con histéresis: se cierra por debajo de PINCH_CLOSE y se abre
        # al separar los dedos un poco respecto a lo más cerrada que estuvo
        if self.pinching:
            self.pinch_min = min(self.pinch_min, gap)
            release_at = min(PINCH_OPEN, max(RELEASE_FLOOR, self.pinch_min + RELEASE_DELTA))
            self.pinching = gap < release_at
        elif gap < PINCH_CLOSE:
            self.pinching = True
            self.pinch_min = gap


class MouseHand:
    """Sustituto de TrayHand para probar sin cámara: ratón = posición,
    rueda o Q/E = inclinación, clic izquierdo mantenido = pinza."""

    def __init__(self):
        """La «mano» del ratón siempre está visible y no se calibra."""
        self.target = pygame.Vector2(640, 300)
        self.tilt = 0.0
        self.visible = True
        self.calibrating = False
        self.pinching = False
        self.index = None

    def rebase(self, position):
        """El ratón manda en posición absoluta: no hay nada que recolocar."""

    def handle_event(self, event):
        """La rueda inclina la bandeja 3º por paso."""
        if event.type == pygame.MOUSEWHEEL:
            self.tilt = clamp(self.tilt + event.y * math.radians(3), -TILT_LIMIT, TILT_LIMIT)

    def update(self, dt, space_held=False):
        """Lee el ratón y el teclado en cada fotograma."""
        mouse_x, mouse_y = pygame.mouse.get_pos()
        self.target = pygame.Vector2(clamp(mouse_x, TRAY_MIN_X, TRAY_MAX_X),
                                     clamp(mouse_y, TRAY_MIN_Y, TRAY_MAX_Y))
        keys = pygame.key.get_pressed()
        turn = (keys[pygame.K_e] - keys[pygame.K_q]) * math.radians(40) * dt
        self.tilt = clamp(self.tilt + turn, -TILT_LIMIT, TILT_LIMIT)
        self.pinching = bool(pygame.mouse.get_pressed()[0]) or space_held


def track_hands(frame, landmarker, previous_timestamp):
    """Detecta las manos en un fotograma BGR de la cámara."""
    import mediapipe as mp
    height, width = frame.shape[:2]
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
    timestamp = max(previous_timestamp + 1, time.monotonic_ns() // 1_000_000)
    result = landmarker.detect_for_video(image, timestamp)
    hands = list(zip(result.hand_landmarks, result.hand_world_landmarks))
    return hands, width / height, timestamp, rgb


class HandThread:
    """Cámara y MediaPipe en hilos aparte, para que el juego se dibuje a su
    ritmo sin esperar a la detección (~50 ms por imagen).

    Un hilo solo lee la cámara y guarda el último fotograma; otro pasa a
    MediaPipe siempre el más reciente. Así no se acumulan fotogramas viejos
    en la cola de la cámara y el juego no va por detrás de la mano."""

    def __init__(self, camera, landmarker):
        """Arranca los dos hilos."""
        self.camera = camera
        self.landmarker = landmarker
        self.lock = threading.Lock()
        self.frame = None
        self.frame_id = 0
        self.latest = ([], 4 / 3, None)  # manos, aspecto, rgb
        self.sample_id = 0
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
                time.sleep(0.05)   # sin imagen: no saturar la CPU reintentando

    def _detect(self):
        """Hilo de MediaPipe: detecta en el fotograma más reciente."""
        timestamp = -1
        done_id = 0
        while self.running:
            with self.lock:
                frame, frame_id = self.frame, self.frame_id
            if frame_id == done_id:
                time.sleep(0.003)
                continue
            done_id = frame_id
            if frame is None:
                hands, aspect, rgb = [], 4 / 3, None
            else:
                try:
                    hands, aspect, timestamp, rgb = track_hands(frame, self.landmarker, timestamp)
                except Exception as error:   # un fallo de MediaPipe no mata el hilo
                    print(f"Hand tracking error: {error!r}")
                    hands, aspect, rgb = [], 4 / 3, None
                    time.sleep(0.1)
            with self.lock:
                self.latest = (hands, aspect, rgb)
                self.sample_id += 1
                self.sample_time = time.monotonic()

    def snapshot(self):
        """Último resultado. Si es más antiguo que MAX_SAMPLE_AGE, sin manos."""
        with self.lock:
            hands, aspect, rgb = self.latest
            sample_id, age = self.sample_id, time.monotonic() - self.sample_time
        stale = age > MAX_SAMPLE_AGE
        if stale:
            hands = []
        return hands, aspect, rgb, sample_id, stale

    def stop(self):
        """Para los hilos. Devuelve False si alguno sigue vivo."""
        self.running = False
        for thread in self.threads:
            thread.join(timeout=3.0)
        return not any(thread.is_alive() for thread in self.threads)


class PinchButton:
    """«Botón» que se pulsa manteniendo la pinza PINCH_HOLD segundos.

    Solo cuenta una pinza empezada en esta pantalla: hay que verla abierta
    antes. Un corte breve de la detección congela el progreso sin borrarlo."""

    def __init__(self):
        """Crea el botón desarmado."""
        self.reset()

    def reset(self):
        """Desarma el botón: hay que soltar la pinza antes de que cuente."""
        self.armed = False
        self.progress = 0.0

    def update(self, pinching, visible, dt):
        """Avanza el progreso. Devuelve True en el instante en que se completa."""
        if not pinching:
            self.armed = self.armed or visible   # hay que ver la mano abierta
            self.progress = 0.0
            return False
        if not self.armed or not visible:
            return False
        self.progress += dt / PINCH_HOLD
        if self.progress >= 1.0:
            self.reset()
            return True
        return False


# ---------------------------------------------------------------------------
# 3. CUERPOS DE LA SIMULACIÓN (Pymunk)
# ---------------------------------------------------------------------------
class Tray:
    """Bandeja: cuerpo DINÁMICO arrastrado por un cuerpo cinemático de control.

    La mano mueve el cuerpo de control (se le da velocidad, no posición) y la
    bandeja lo sigue con un PivotJoint (posición) y un GearJoint (ángulo),
    ambos con fuerza limitada: la bandeja tiene masa, choca con los
    obstáculos y los objetos de encima notan sus aceleraciones."""

    def __init__(self, space, position, angle=0.0):
        """Crea la bandeja, su cuerpo de control y las dos restricciones."""
        self.control = pymunk.Body(body_type=pymunk.Body.KINEMATIC)
        self.control.position = position
        self.control.angle = angle
        moment = pymunk.moment_for_box(TRAY_MASS, (TRAY_WIDTH, TRAY_THICKNESS))
        self.body = pymunk.Body(TRAY_MASS, moment)
        self.body.position = position
        self.body.angle = angle
        self.shape = pymunk.Poly.create_box(self.body, (TRAY_WIDTH, TRAY_THICKNESS), radius=1)
        self.shape.friction = TRAY_FRICTION
        self.shape.elasticity = 0.0
        self.shape.collision_type = TRAY
        self.shape.filter = TRAY_FILTER
        self.pivot = pymunk.PivotJoint(self.control, self.body, (0, 0), (0, 0))
        self.pivot.max_force = TRAY_MAX_FORCE
        self.pivot.max_bias = TRAY_MAX_BIAS
        self.gear = pymunk.GearJoint(self.control, self.body, 0.0, 1.0)
        self.gear.max_force = GEAR_MAX_FORCE
        self.gear.max_bias = GEAR_MAX_BIAS
        space.add(self.control, self.body, self.shape, self.pivot, self.gear)

    def follow(self, target, angle, dt):
        """Da al cuerpo de control la velocidad para llegar al objetivo en dt."""
        self.control.velocity = (Vec2d(*target) - self.control.position) / dt
        self.control.angular_velocity = (angle - self.control.angle) / dt

    def hold(self):
        """Sin mano: el control se para y la bandeja se queda donde está."""
        self.control.velocity = (0, 0)
        self.control.angular_velocity = 0.0


class Dish:
    """Un objeto de la comanda: cuerpo dinámico con una o varias formas."""

    def __init__(self, space, kind_name, base_position):
        """Crea el cuerpo con la base centrada en base_position."""
        self.kind_name = kind_name
        self.kind = DISH_KINDS[kind_name]
        self.body = pymunk.Body()
        self.shapes = []
        for part in self.kind.parts:
            if part[0] == "poly":
                shape = pymunk.Poly(self.body, part[1])
            else:
                shape = pymunk.Circle(self.body, part[1], part[2])
            shape.mass = part[-1]   # Pymunk calcula masa, momento y centro de masas
            shape.friction = self.kind.friction
            shape.elasticity = self.kind.elasticity
            shape.collision_type = DISH
            shape.filter = DISH_FILTER
            self.shapes.append(shape)
        self.body.position = base_position
        space.add(self.body, *self.shapes)
        self.state = "active"       # active, served, spilled, lost, broken
        self.zone_contacts = 0      # formas dentro del sensor de la mesa
        self.draft_contacts = 0     # formas dentro de la corriente de aire
        self.rest_time = 0.0
        self.static_shapes = []     # copia estática al quedar servido


class Fragment:
    """Trozo de un objeto roto: un triángulo dinámico que se desvanece."""

    def __init__(self, space, position, velocity, color, size):
        """Crea un triángulo irregular de tamaño size."""
        angles = sorted(random.uniform(0, 2 * math.pi) for _ in range(3))
        vertices = [(math.cos(a) * size * random.uniform(0.6, 1.0),
                     math.sin(a) * size * random.uniform(0.6, 1.0)) for a in angles]
        self.body = pymunk.Body()
        self.shape = pymunk.Poly(self.body, vertices)
        if self.shape.area < 4:
            self.shape = pymunk.Poly.create_box(self.body, (size, size * 0.7))
        self.shape.mass = 0.02
        self.shape.friction = 0.7
        self.shape.elasticity = 0.2
        self.shape.collision_type = FRAGMENT
        self.shape.filter = FRAGMENT_FILTER
        self.body.position = position
        self.body.velocity = velocity
        self.body.angular_velocity = random.uniform(-14, 14)
        space.add(self.body, self.shape)
        self.color = color
        self.age = 0.0


class Lamp:
    """Lámpara colgante: péndulo unido al techo con un PinJoint.

    Un pequeño empuje en el sentido del movimiento repone la energía que se
    pierde, para que siga balanceándose con su amplitud."""

    def __init__(self, space, anchor_x, length, amplitude, phase):
        """Crea la pantalla y la bombilla y las cuelga del techo."""
        self.anchor = Vec2d(anchor_x, CEILING_Y)
        self.length = length
        self.amplitude = amplitude
        self.body = pymunk.Body()
        shade = pymunk.Poly(self.body, [(-11, 0), (11, 0), (36, 38), (-36, 38)])
        shade.mass = 2.4
        bulb = pymunk.Circle(self.body, 9, (0, 43))
        bulb.mass = 0.3
        self.shapes = [shade, bulb]
        for shape in self.shapes:
            shape.friction = 0.5
            shape.elasticity = 0.3
            shape.collision_type = OBSTACLE
            shape.filter = OBSTACLE_FILTER
        start = amplitude * math.sin(phase)
        self.body.position = self.anchor + Vec2d(math.sin(start), math.cos(start)) * length
        self.body.angle = -start
        # Velocidad inicial coherente con la amplitud (conservación de energía)
        speed = math.sqrt(max(0.0, 2 * GRAVITY * length * (math.cos(start) - math.cos(amplitude))))
        direction = 1 if math.cos(phase) >= 0 else -1
        self.body.velocity = Vec2d(math.cos(start), -math.sin(start)) * speed * direction
        self.body.angular_velocity = -direction * speed / length
        self.joint = pymunk.PinJoint(space.static_body, self.body, self.anchor, (0, 0))
        space.add(self.body, *self.shapes, self.joint)

    def drive(self):
        """Repone energía empujando en el sentido del movimiento."""
        offset = self.body.position - self.anchor
        height = self.length - offset.y
        energy = 0.5 * self.body.velocity.length ** 2 + GRAVITY * height
        wanted = GRAVITY * self.length * (1 - math.cos(self.amplitude))
        if energy >= wanted:
            return
        velocity = self.body.velocity
        if velocity.length < 5:
            direction = Vec2d(1, 0) if offset.x <= 0 else Vec2d(-1, 0)
        else:
            direction = velocity.normalized()
        self.body.apply_force_at_world_point(direction * self.body.mass * LAMP_DRIVE,
                                             self.body.position)


class SwingDoor:
    """Puerta batiente de la cocina, colgada de su bisagra superior.

    Un PivotJoint la une a la bisagra; un DampedRotarySpring la lleva a su
    ángulo de reposo, que cambia con el tiempo (alguien la empuja desde la
    cocina); un RotaryLimitJoint limita su giro.
    Se abre hacia el comedor (a la derecha) y al cerrarse barre lo que
    encuentre. No le afecta la gravedad: solo el muelle y los golpes."""

    def __init__(self, space, hinge_x, hinge_y, length, cycle, open_time):
        """Crea la puerta, el tabique de encima y sus restricciones."""
        self.hinge = Vec2d(hinge_x, hinge_y)
        self.length = length
        self.cycle = cycle
        self.open_time = open_time
        self.body = pymunk.Body()
        self.body.velocity_func = self._no_gravity
        self.shape = pymunk.Poly(self.body, [(-8, 0), (8, 0), (8, length), (-8, length)])
        self.shape.mass = 6.0
        self.shape.friction = 0.6
        self.shape.elasticity = 0.2
        self.shape.collision_type = OBSTACLE
        self.shape.filter = OBSTACLE_FILTER
        self.body.position = self.hinge
        self.pivot = pymunk.PivotJoint(space.static_body, self.body, self.hinge, (0, 0))
        self.spring = pymunk.DampedRotarySpring(space.static_body, self.body, 0.0,
                                                DOOR_STIFFNESS, DOOR_DAMPING)
        self.limit = pymunk.RotaryLimitJoint(space.static_body, self.body, -1.6, 0.3)
        wall = pymunk.Segment(space.static_body, (hinge_x, CEILING_Y), (hinge_x, hinge_y - 6), 10)
        wall.collision_type = WALL
        wall.filter = STATIC_FILTER
        wall.friction = 0.6
        self.wall = wall
        space.add(self.body, self.shape, self.pivot, self.spring, self.limit, wall)

    @staticmethod
    def _no_gravity(body, gravity, damping, dt):
        """Integra la velocidad de la puerta sin gravedad."""
        pymunk.Body.update_velocity(body, (0, 0), damping, dt)

    def phase(self, clock):
        """Devuelve 'closed', 'warning' u 'open' según el instante."""
        moment = clock % self.cycle
        closed_until = self.cycle - self.open_time
        if moment >= closed_until:
            return "open"
        if moment >= closed_until - DOOR_WARNING:
            return "warning"
        return "closed"

    def update(self, clock):
        """Cambia el ángulo de reposo del muelle según el horario."""
        # El muelle de Chipmunk equilibra a.angle - b.angle = rest_angle (a es
        # el cuerpo estático): un reposo positivo gira la puerta en negativo,
        # con la parte de abajo hacia la derecha
        opening = self.phase(clock) == "open"
        self.spring.rest_angle = DOOR_OPEN_ANGLE if opening else 0.0
        softness = 1.0 if opening else DOOR_CLOSE_SOFTNESS
        self.spring.stiffness = DOOR_STIFFNESS * softness
        self.spring.damping = DOOR_DAMPING * math.sqrt(softness)


class Cat:
    """Gato del restaurante, que va a por la tarta.

    Si la bandeja pasa cerca, se pone debajo, espera un momento, se agacha
    (el aviso) y salta hacia arriba. Quien cruza sin entretenerse pasa antes
    de que salte; quien se queda encima recibe el golpe. Cuerpo dinámico de
    momento infinito (no gira) que choca con el suelo, la bandeja y los
    objetos."""

    def __init__(self, space, home_x):
        """Crea el gato sentado en el suelo, en home_x."""
        self.home_x = home_x
        self.body = pymunk.Body(4.0, float("inf"))
        body_shape = pymunk.Poly(self.body, [(-30, 0), (30, 0), (30, -26), (-30, -26)])
        head = pymunk.Circle(self.body, 13, (-30, -30))
        self.shapes = [body_shape, head]
        for shape in self.shapes:
            shape.friction = 0.9
            shape.elasticity = 0.1
            shape.collision_type = OBSTACLE
            shape.filter = CAT_FILTER
        self.body.position = (home_x, FLOOR_Y - 1)
        space.add(self.body, *self.shapes)
        self.state = "idle"
        self.timer = self._patience()
        self.air_time = 0.0

    @staticmethod
    def _patience():
        """Tiempo que espera bajo la bandeja antes de agacharse."""
        return random.uniform(*CAT_PATIENCE)

    def update(self, dt, tray_x):
        """Máquina de estados: idle -> crouch -> air -> idle."""
        on_floor = self.body.position.y >= FLOOR_Y - 3 and abs(self.body.velocity.y) < 30
        hunting = abs(tray_x - self.home_x) < CAT_RANGE
        if self.state == "idle":
            # Anda hacia debajo de la bandeja (sin alejarse mucho de su sitio)
            goal = clamp(tray_x, self.home_x - CAT_LEASH, self.home_x + CAT_LEASH) \
                if hunting else self.home_x
            walk = clamp((goal - self.body.position.x) * 4, -CAT_WALK, CAT_WALK)
            self.body.velocity = (walk, self.body.velocity.y)
            if not hunting:
                self.timer = self._patience()
            else:
                self.timer -= dt
                if self.timer <= 0 and on_floor:
                    self.state, self.timer = "crouch", CAT_CROUCH
        elif self.state == "crouch":
            self.body.velocity = (0, self.body.velocity.y)
            self.timer -= dt
            if self.timer <= 0:
                self.state, self.air_time = "air", 0.0
                self.body.velocity = (0, -CAT_JUMP_SPEED)
        else:
            self.air_time += dt
            if self.air_time > 0.25 and on_floor:
                self.state, self.timer = "idle", self._patience()


# ---------------------------------------------------------------------------
# 4. EL RESTAURANTE: un nivel con su espacio de Pymunk y sus colisiones
# ---------------------------------------------------------------------------
class Restaurant:
    """Espacio físico de un nivel: sala, barra, mesa, obstáculos, bandeja y
    comanda. Gestiona las colisiones (roturas, servicio y corriente de aire)
    y avanza la simulación con subpasos."""

    def __init__(self, level, tray_position=(640, 300), tray_angle=0.0):
        """Construye la sala del nivel con la bandeja en la pose dada."""
        self.level = level
        self.space = pymunk.Space()
        self.space.gravity = (0, GRAVITY)
        self.space.iterations = 25
        self.clock = 0.0
        self.dishes = []
        self.dish_of = {}          # forma -> Dish
        self.fragments = []
        self.to_break = {}         # Dish -> velocidad del golpe (se procesa tras el step)
        self.events = []           # (tipo, Dish, posición) para el marcador
        self.spawned = False
        self.diner_rects = []
        self.vases = []
        self._build_room()
        self.lamps = [Lamp(self.space, *spec) for spec in level["lamps"]]
        door = level["door"]
        self.door = None if door is None else SwingDoor(
            self.space, door["x"], door["hinge_y"], door["length"], door["cycle"], door["open"])
        self.cat = None if level["cat"] is None else Cat(self.space, level["cat"]["x"])
        self.draft = level["draft"]
        if self.draft is not None:
            self._add_sensor(self.draft["rect"], DRAFT)
        self.tray = Tray(self.space, tray_position, tray_angle)
        self._place_tray(tray_position)
        self._register_collisions()

    def _place_tray(self, wanted):
        """Si la bandeja aparece dentro de un obstáculo del nivel nuevo, la
        mueve al primer sitio libre (si no, Pymunk la expulsaría de golpe)."""
        candidates = [wanted, (wanted[0], 575), (800, 300), (420, 300), (640, 575)]
        for candidate in candidates:
            for body in (self.tray.body, self.tray.control):
                body.position = candidate
            self.space.reindex_shapes_for_body(self.tray.body)
            if not self.space.shape_query(self.tray.shape):
                return

    # ----- Construcción -----
    def _static_box(self, rect, collision_type, shape_filter, friction=0.8):
        """Caja estática (x0, y0, x1, y1)."""
        x0, y0, x1, y1 = rect
        shape = pymunk.Poly(self.space.static_body, [(x0, y0), (x1, y0), (x1, y1), (x0, y1)])
        shape.collision_type = collision_type
        shape.filter = shape_filter
        shape.friction = friction
        shape.elasticity = 0.1
        self.space.add(shape)
        return shape

    def _add_sensor(self, rect, collision_type):
        """Zona sensor (no choca: solo avisa con begin/separate)."""
        shape = self._static_box(rect, collision_type, SENSOR_FILTER)
        shape.sensor = True
        return shape

    def _build_room(self):
        """Suelo, techo, paredes, barra, mesa de servicio y mesas ocupadas."""
        self._static_box((-50, FLOOR_Y, WIDTH + 50, FLOOR_Y + 60), FLOOR, STATIC_FILTER, 0.9)
        self._static_box((-50, CEILING_Y - 60, WIDTH + 50, CEILING_Y), WALL, STATIC_FILTER)
        self._static_box((-60, CEILING_Y - 60, 0, FLOOR_Y + 60), WALL, STATIC_FILTER)
        self._static_box((WIDTH, CEILING_Y - 60, WIDTH + 60, FLOOR_Y + 60), WALL, STATIC_FILTER)
        bar_x0, bar_x1, bar_top = BAR_RECT
        self._static_box((bar_x0, bar_top, bar_x1, FLOOR_Y), BAR, FURNITURE_FILTER)
        # Mesa de servicio: tablero y patas (la bandeja las atraviesa)
        x0, x1, top = self.level["table"]
        self._static_box((x0, top, x1, top + 14), TABLE, FURNITURE_FILTER)
        for leg_x in (x0 + 24, x1 - 24):
            self._static_box((leg_x - 6, top + 14, leg_x + 6, FLOOR_Y), TABLE, FURNITURE_FILTER)
        self.zone = self._add_sensor((x0, top - ZONE_HEIGHT, x1, top + 2), ZONE)
        # Mesas ocupadas: mantel hasta el suelo, chocan con todo (también
        # con la bandeja); lo que se queda encima está en la mesa equivocada
        for diner in self.level["diners"]:
            dx0, dx1, dtop = diner["rect"]
            self._static_box((dx0, dtop, dx1, FLOOR_Y), OTHER_TABLE, STATIC_FILTER)
            self.diner_rects.append((dx0, dx1, dtop))
            if diner["vase"]:
                center = (dx0 + dx1) / 2
                vase = pymunk.Poly(self.space.static_body,
                                   [(center - 13, dtop), (center + 13, dtop),
                                    (center + 16, dtop - 20), (center + 8, dtop - 30),
                                    (center - 8, dtop - 30), (center - 16, dtop - 20)])
                vase.collision_type = OTHER_TABLE
                vase.filter = STATIC_FILTER
                vase.friction = 0.6
                self.space.add(vase)
                self.vases.append(vase)

    def _register_collisions(self):
        """Callbacks de colisión de Pymunk 7."""
        self.space.on_collision(DISH, None, post_solve=self._impact)
        self.space.on_collision(DISH, ZONE, begin=self._enter_zone, separate=self._leave_zone)
        self.space.on_collision(DISH, DRAFT, begin=self._enter_draft, separate=self._leave_draft)

    def spawn_dishes(self):
        """Coloca la comanda en la barra, apilada según el nivel."""
        bar_x0, bar_x1, bar_top = BAR_RECT
        center = (bar_x0 + bar_x1) / 2
        tops = []
        for kind_name, offset, under in self.level["dishes"]:
            base_y = bar_top - 0.3 if under is None else tops[under] - 0.3
            dish = Dish(self.space, kind_name, (center + offset, base_y))
            tops.append(base_y - dish.kind.height)
            self.dishes.append(dish)
            for shape in dish.shapes:
                self.dish_of[shape] = dish
        self.spawned = True

    def tray_over_bar(self):
        """True si la bandeja está donde aparecería la comanda."""
        bar_x0, bar_x1, bar_top = BAR_RECT
        region = pymunk.BB(bar_x0 - 10, bar_top - 130, bar_x1 + 10, bar_top + 12)
        return self.tray.shape.cache_bb().intersects(region)

    # ----- Callbacks de colisión (no cambian el espacio) -----
    def _impact(self, arbiter, space, data):
        """post_solve: un golpe fuerte rompe el objeto (tras el step).

        Solo cuentan los primeros contactos (impactos): un objeto que se
        apoya en otro recibe impulso en cada paso, pero no es un golpe. El
        umbral es un cambio de velocidad: impulso / masa del objeto."""
        shape, other = arbiter.shapes
        dish = self.dish_of.get(shape)
        if dish is None or dish.state != "active" or not arbiter.is_first_contact:
            return
        change = arbiter.total_impulse.length / dish.body.mass
        limit = dish.kind.fragility * (FLOOR_FRAGILITY if other.collision_type == FLOOR else 1.0)
        if change > limit:
            self.to_break.setdefault(dish, change)

    def _enter_zone(self, arbiter, space, data):
        """begin con el sensor de la mesa."""
        dish = self.dish_of.get(arbiter.shapes[0])
        if dish is not None:
            dish.zone_contacts += 1

    def _leave_zone(self, arbiter, space, data):
        """separate con el sensor de la mesa."""
        dish = self.dish_of.get(arbiter.shapes[0])
        if dish is not None:
            dish.zone_contacts = max(0, dish.zone_contacts - 1)

    def _enter_draft(self, arbiter, space, data):
        """begin con la corriente de aire."""
        dish = self.dish_of.get(arbiter.shapes[0])
        if dish is not None:
            dish.draft_contacts += 1

    def _leave_draft(self, arbiter, space, data):
        """separate con la corriente de aire."""
        dish = self.dish_of.get(arbiter.shapes[0])
        if dish is not None:
            dish.draft_contacts = max(0, dish.draft_contacts - 1)

    # ----- Cambios en el espacio (siempre después del step) -----
    def _remove_dish(self, dish):
        """Saca el cuerpo dinámico del objeto del espacio."""
        for shape in dish.shapes:
            self.dish_of.pop(shape, None)
        self.space.remove(dish.body, *dish.shapes)

    def _shatter(self, dish, reason="broken"):
        """Rompe el objeto: lo quita y crea fragmentos con su velocidad."""
        if dish.state != "active":
            return
        position = dish.body.local_to_world(dish.body.center_of_gravity)
        velocity = dish.body.velocity
        self._remove_dish(dish)
        dish.state = "broken"
        colors = FRAGMENT_COLORS[dish.kind.material]
        count = int(clamp(dish.kind.width * dish.kind.height / 90, 6, 14))
        for _ in range(count):
            spread = Vec2d(random.uniform(-dish.kind.width / 2, dish.kind.width / 2),
                           random.uniform(-dish.kind.height, 0)).rotated(dish.body.angle)
            burst = Vec2d(random.uniform(-260, 260), random.uniform(-380, -80))
            fragment = Fragment(self.space, position + spread * 0.6, velocity * 0.4 + burst,
                                random.choice(colors), random.uniform(4, 9))
            self.fragments.append(fragment)
        while len(self.fragments) > MAX_FRAGMENTS:
            old = self.fragments.pop(0)
            self.space.remove(old.body, old.shape)
        self.events.append((reason, dish, Vec2d(*position)))

    def _freeze(self, dish, state):
        """Deja el objeto fijo donde está: una copia estática con su forma.

        Así un objeto servido sostiene lo que tenga encima y la bandeja ya
        no lo puede mover (los muebles no chocan con la bandeja)."""
        body = dish.body
        for shape in dish.shapes:
            if isinstance(shape, pymunk.Poly):
                vertices = [body.local_to_world(v) for v in shape.get_vertices()]
                static = pymunk.Poly(self.space.static_body, vertices)
            else:
                static = pymunk.Circle(self.space.static_body, shape.radius,
                                       body.local_to_world(shape.offset))
            static.friction = shape.friction
            static.collision_type = SERVED
            static.filter = FURNITURE_FILTER
            dish.static_shapes.append(static)
        self._remove_dish(dish)
        self.space.add(*dish.static_shapes)
        dish.state = state
        self.events.append((state, dish, Vec2d(*body.local_to_world(body.center_of_gravity))))

    # ----- Avance de la simulación -----
    def draft_strength(self):
        """Intensidad actual (0..1) de la corriente de aire, con rachas."""
        if self.draft is None:
            return 0.0
        period = self.draft["strong"] + self.draft["weak"]
        moment = self.clock % period
        ramp = 0.4
        if moment < ramp:
            gust = moment / ramp
        elif moment < self.draft["strong"]:
            gust = 1.0
        elif moment < self.draft["strong"] + ramp:
            gust = 1 - (moment - self.draft["strong"]) / ramp
        else:
            gust = 0.0
        return self.draft["strength"] * (0.15 + 0.85 * gust)

    def _apply_draft(self):
        """El aire empuja hacia la izquierda los objetos que están dentro,
        más cuanto más altos (más superficie)."""
        strength = self.draft_strength()
        for dish in self.dishes:
            if dish.state == "active" and dish.draft_contacts > 0:
                force = Vec2d(-DRAFT_GAIN * strength * dish.kind.height * dish.kind.width / 30, 0)
                point = dish.body.local_to_world((0, -dish.kind.height * 0.6))
                dish.body.apply_force_at_world_point(force, point)

    def step(self, dt):
        """Avanza dt segundos con subpasos de MAX_SUBSTEP como máximo."""
        if self.door is not None:
            self.door.update(self.clock)
        if self.cat is not None:
            self.cat.update(dt, self.tray.body.position.x)
        steps = max(1, math.ceil(dt / MAX_SUBSTEP - 1e-9))
        substep = dt / steps
        for _ in range(steps):
            if self.draft is not None:
                self._apply_draft()
            for lamp in self.lamps:
                lamp.drive()
            self.space.step(substep)
            self.clock += substep
            # Los objetos rotos se quitan FUERA del callback de colisión
            if self.to_break:
                for dish in list(self.to_break):
                    self._shatter(dish)
                self.to_break.clear()
        self._check_dishes(dt)
        self._age_fragments(dt)

    def _contacts(self, dish):
        """Tipos de colisión de lo que toca el objeto (sin sensores)."""
        touched = set()

        def collect(arbiter):
            """Anota el tipo de la otra forma de cada contacto."""
            for shape in arbiter.shapes:
                if shape.body is not dish.body and not shape.sensor:
                    touched.add(shape.collision_type)

        dish.body.each_arbiter(collect)
        return touched

    def _check_dishes(self, dt):
        """Servido, volcado, perdido o en el suelo: se decide con el objeto quieto."""
        for dish in self.dishes:
            if dish.state != "active":
                continue
            body = dish.body
            moving = body.velocity.length > REST_SPEED or abs(body.angular_velocity) > REST_SPIN
            dish.rest_time = 0.0 if moving else dish.rest_time + dt
            touched = self._contacts(dish)
            if TRAY in touched:
                continue
            on_table = touched & {TABLE, SERVED}
            if dish.zone_contacts > 0 and on_table and dish.rest_time >= SERVE_TIME:
                upright = abs(wrap_angle(body.angle)) < UPRIGHT_LIMIT
                self._freeze(dish, "served" if upright else "spilled")
            elif FLOOR in touched and dish.rest_time >= FLOOR_TIME:
                self._shatter(dish)
            elif dish.rest_time >= LOST_TIME and (
                    OTHER_TABLE in touched
                    or (touched and not touched & {BAR, TABLE, SERVED, DISH, TRAY})):
                self._freeze(dish, "lost")
            elif not -100 < body.position.y < FLOOR_Y + 50:
                self._shatter(dish)

    def _age_fragments(self, dt):
        """Los fragmentos desaparecen poco a poco."""
        for fragment in self.fragments[:]:
            fragment.age += dt
            if fragment.age > FRAGMENT_LIFETIME:
                self.space.remove(fragment.body, fragment.shape)
                self.fragments.remove(fragment)

    def resolved(self):
        """True si ya no queda ningún objeto en juego."""
        return self.spawned and all(dish.state != "active" for dish in self.dishes)

    def count(self, state):
        """Número de objetos en un estado."""
        return sum(1 for dish in self.dishes if dish.state == state)


# ---------------------------------------------------------------------------
# 5. EL JUEGO: estados, niveles y puntuación
# ---------------------------------------------------------------------------
class Game:
    """Menú, niveles, pantallas de resultado y final. La bandeja sigue a la
    mano en todas las pantallas (el menú sirve para practicar)."""

    def __init__(self):
        """Empieza en el menú, con la sala del nivel 1 vacía."""
        self.level_index = 0
        self.world = Restaurant(LEVELS[0])
        self.shown = pygame.Vector2(self.world.tray.body.position)
        self.goal = pygame.Vector2(self.shown)
        self.velocity = pygame.Vector2()
        self.shown_tilt = 0.0
        self.tilt_speed = 0.0
        self.button = PinchButton()
        self.popups = []
        self.state = "menu"
        self.level_time = 0.0
        self.end_timer = 0.0
        self.level_points = 0
        self.result = None
        self.reset_totals()

    def reset_totals(self):
        """Pone a cero el marcador de la partida."""
        self.totals = dict(score=0, served=0, broken=0, tips=0, time=0.0, attempts=0)

    def start_level(self, index):
        """Monta el nivel index con la bandeja donde está ahora."""
        tray = self.world.tray.body
        self.level_index = index
        self.world = Restaurant(LEVELS[index], tuple(tray.position), tray.angle)
        self.shown = pygame.Vector2(self.world.tray.body.position)
        self.goal = pygame.Vector2(self.shown)
        self.velocity = pygame.Vector2()
        self.state = "play"
        self.level_time = 0.0
        self.level_points = 0
        self.end_timer = 0.0
        self.popups = []
        self.button.reset()
        self.totals["attempts"] += 1

    def _finish_level(self):
        """Calcula el resultado del nivel y pasa a la pantalla de resultado."""
        level = LEVELS[self.level_index]
        served = self.world.count("served")
        broken = self.world.count("broken")
        passed = served >= level["required"]
        time_left = max(0.0, level["time"] - self.level_time)
        tip = 0
        if passed:
            tip = round(time_left * TIP_PER_SECOND) + (CLEAN_BONUS if broken == 0 else 0)
        points = max(0, self.level_points) + tip
        self.result = dict(passed=passed, served=served, broken=broken, tip=tip,
                           points=points, time=self.level_time,
                           lost=self.world.count("spilled") + self.world.count("lost"),
                           total=len(self.world.dishes), required=level["required"])
        self.totals["broken"] += broken     # también los de los intentos fallidos
        if passed:
            self.totals["score"] += points
            self.totals["served"] += served
            self.totals["tips"] += tip
            self.totals["time"] += self.level_time
        self.state = "result"
        self.popups = []
        self.button.reset()

    def advance(self):
        """Acción del «botón» de pinza en el menú y en las pantallas finales."""
        if self.state == "menu":
            self.reset_totals()
            self.start_level(0)
        elif self.state == "result":
            if not self.result["passed"]:
                self.start_level(self.level_index)
            elif self.level_index + 1 < len(LEVELS):
                self.start_level(self.level_index + 1)
            else:
                self.state = "final"
                self.button.reset()
        elif self.state == "final":
            self.reset_totals()
            self.start_level(0)

    def _move_tray(self, controls, dt):
        """La bandeja va hacia la pose de la mano; sin mano, se queda.

        La pose pasa por un muelle con amortiguamiento crítico (segundo
        orden): la velocidad de la bandeja es continua y el temblor de la
        detección (resultados a saltos, ~30 por segundo) no se convierte en
        aceleraciones que tirarían los objetos. Un gesto brusco de verdad sí."""
        if not controls.visible:
            self.world.tray.hold()
            self.velocity = pygame.Vector2()
            self.tilt_speed = 0.0
            return
        tray = pygame.Vector2(*self.world.tray.body.position)
        lag = self.shown - tray
        if lag.length() > TRAY_LEASH:
            lag.scale_to_length(TRAY_LEASH)
            self.shown = tray + lag
            self.velocity = pygame.Vector2()
            controls.rebase(self.shown)
        target = pygame.Vector2(controls.target)
        if controls.calibrating:
            # Mano recién encontrada: el objetivo se acerca despacio
            step = target - self.goal
            if step.length() > RECOVER_SPEED * dt:
                step.scale_to_length(RECOVER_SPEED * dt)
            self.goal += step
        else:
            self.goal = target
        omega = TRAY_RESPONSE
        self.velocity += ((self.goal - self.shown) * omega ** 2 - self.velocity * 2 * omega) * dt
        self.shown += self.velocity * dt
        self.tilt_speed += ((controls.tilt - self.shown_tilt) * omega ** 2
                            - self.tilt_speed * 2 * omega) * dt
        self.shown_tilt += self.tilt_speed * dt
        self.world.tray.follow(self.shown, self.shown_tilt, dt)

    def update(self, controls, dt):
        """Un fotograma de juego con el dt real (ya limitado)."""
        self._move_tray(controls, dt)
        playing = self.state == "play"
        if playing:
            if not self.world.spawned:
                if not self.world.tray_over_bar():
                    self.world.spawn_dishes()
            elif not self.world.resolved():
                self.level_time += dt
        self.world.step(dt)
        self._collect_events()
        for popup in self.popups:
            popup[1].y -= 40 * dt
            popup[3] -= dt
        self.popups = [popup for popup in self.popups if popup[3] > 0]
        if playing:
            level = LEVELS[self.level_index]
            if self.world.spawned and self.level_time >= level["time"]:
                self._finish_level()
            elif self.world.resolved():
                # Una pausa para ver los últimos textos antes del resultado
                self.end_timer += dt
                if self.end_timer >= END_DELAY:
                    self._finish_level()
        elif self.button.update(controls.pinching, controls.visible, dt):
            self.advance()

    def _collect_events(self):
        """Convierte los sucesos de la física en puntos y textos flotantes."""
        for kind, dish, position in self.world.events:
            if kind == "served":
                self.level_points += dish.kind.value
                text = f"+{dish.kind.value} {dish.kind.label} {dish.kind.word('servido')}"
                color = GREEN
            elif kind == "broken":
                self.level_points -= BREAK_PENALTY
                text, color = f"-{BREAK_PENALTY} ¡{dish.kind.label} {dish.kind.word('roto')}!", RED
            elif kind == "spilled":
                text, color = f"¡{dish.kind.label} {dish.kind.word('volcado')}!", ORANGE
            else:
                text, color = f"{dish.kind.label}: mesa equivocada", ORANGE
            spot = pygame.Vector2(position.x, position.y - 30)
            # Si coincide con otro texto, se apila encima para que no se tapen
            while any(abs(other[1].x - spot.x) < 170 and abs(other[1].y - spot.y) < 22
                      for other in self.popups):
                spot.y -= 24
            self.popups.append([text, spot, color, 1.6])
        self.world.events.clear()


# ---------------------------------------------------------------------------
# 6. DIBUJO
# ---------------------------------------------------------------------------
class Renderer:
    """Dibuja el restaurante, los objetos, el marcador y los menús."""

    def __init__(self, screen):
        """Prepara las fuentes y el fondo fijo."""
        self.screen = screen
        self.font_big = pygame.font.Font(None, 64)
        self.font = pygame.font.Font(None, 32)
        self.font_small = pygame.font.Font(None, 24)
        self.font_tiny = pygame.font.Font(None, 19)
        self.background = self._make_background()

    # ----- Utilidades -----
    def text(self, text, position, color=CREAM, font=None, center=False, shadow=True):
        """Escribe un texto con sombra para que se lea sobre cualquier fondo."""
        font = font or self.font
        surface = font.render(text, True, color)
        rect = surface.get_rect()
        if center:
            rect.center = position
        else:
            rect.topleft = position
        if shadow:
            self.screen.blit(font.render(text, True, DARK), rect.move(2, 2))
        self.screen.blit(surface, rect)
        return rect

    def poly(self, body, vertices, fill, outline=None, width=2):
        """Polígono en coordenadas locales de un cuerpo."""
        points = [body.local_to_world(v) for v in vertices]
        pygame.draw.polygon(self.screen, fill, points)
        if outline is not None:
            pygame.draw.polygon(self.screen, outline, points, width)

    def _make_background(self):
        """Pared con papel a rayas, zócalo, suelo de tablas y techo."""
        surface = pygame.Surface((WIDTH, HEIGHT))
        surface.fill(WALL_COLOR)
        for x in range(0, WIDTH, 40):
            pygame.draw.rect(surface, WALL_STRIPE, (x, CEILING_Y, 14, FLOOR_Y - CEILING_Y))
        pygame.draw.rect(surface, WAINSCOT, (0, 500, WIDTH, FLOOR_Y - 500))
        pygame.draw.line(surface, GOLD, (0, 500), (WIDTH, 500), 3)
        for x in range(30, WIDTH, 120):
            pygame.draw.rect(surface, (82, 48, 36), (x, 515, 90, 70), 2)
        pygame.draw.rect(surface, FLOOR_COLOR, (0, FLOOR_Y, WIDTH, 10))
        pygame.draw.rect(surface, (60, 36, 24), (0, CEILING_Y - 6, WIDTH, 6))
        # Ventana con la calle de noche (decoración, detrás de todo)
        pygame.draw.rect(surface, (40, 50, 90), (380, 110, 120, 150))
        for star in ((400, 130), (470, 150), (430, 200), (485, 230)):
            pygame.draw.circle(surface, (250, 240, 180), star, 2)
        pygame.draw.rect(surface, WOOD, (374, 104, 132, 162), 6)
        pygame.draw.line(surface, WOOD, (440, 104), (440, 266), 4)
        pygame.draw.line(surface, WOOD, (374, 185), (506, 185), 4)
        # Estantería con botellas detrás de la barra
        pygame.draw.rect(surface, WOOD, (40, 260, 270, 8))
        for i, color in enumerate(((60, 140, 70), (150, 60, 50), (200, 170, 90), (70, 90, 150),
                                   (60, 140, 70), (190, 120, 50), (120, 40, 70))):
            shelf_x = 58 + i * 36
            pygame.draw.rect(surface, color, (shelf_x, 222, 18, 38), border_radius=3)
            pygame.draw.rect(surface, color, (shelf_x + 6, 206, 6, 18))
        return surface

    # ----- Escena -----
    def draw(self, game, controls, camera, mouse_mode):
        """Dibuja un fotograma completo."""
        world = game.world
        self.screen.blit(self.background, (0, 0))
        if world.draft is not None:
            self._draw_fan(world)
        self._draw_bar()
        self._draw_table(world)
        for rect in world.diner_rects:
            self._draw_diner_table(rect)
        for vase in world.vases:
            self._draw_vase(vase)
        if world.door is not None:
            self._draw_door(world)
        for lamp in world.lamps:
            self._draw_lamp(lamp)
        if world.cat is not None:
            self._draw_cat(world.cat)
        for dish in world.dishes:
            if dish.state in ("served", "spilled", "lost"):
                self._draw_dish(dish)
        self._draw_tray(world.tray)
        for dish in world.dishes:
            if dish.state == "active":
                self._draw_dish(dish)
        for fragment in world.fragments:
            self._draw_fragment(fragment)
        if world.draft is not None:
            self._draw_draft(world)
        for text, position, color, ttl in game.popups:
            self.text(text, position, color, self.font_small, center=True)
        self._draw_hud(game)
        self._draw_panel(game, controls, camera, mouse_mode)
        if game.state == "menu":
            self._draw_menu()
        elif game.state == "result":
            self._draw_result(game)
        elif game.state == "final":
            self._draw_final(game)

    def _draw_bar(self):
        """Barra de madera con encimera y barra de latón."""
        x0, x1, top = BAR_RECT
        pygame.draw.rect(self.screen, WOOD, (x0, top, x1 - x0, FLOOR_Y - top))
        for x in range(x0 + 20, x1 - 10, 50):
            pygame.draw.rect(self.screen, (80, 48, 28), (x, top + 30, 34, FLOOR_Y - top - 50), 3)
        pygame.draw.rect(self.screen, WOOD_LIGHT, (x0 - 8, top, x1 - x0 + 16, 12))
        pygame.draw.line(self.screen, GOLD, (x0, FLOOR_Y - 30), (x1, FLOOR_Y - 30), 4)
        self.text("BARRA", ((x0 + x1) / 2, top + 60), GOLD, self.font_small, center=True)

    def _draw_table(self, world):
        """Mesa de servicio con mantel y la zona de entrega resaltada."""
        x0, x1, top = world.level["table"]
        for leg_x in (x0 + 24, x1 - 24):
            pygame.draw.rect(self.screen, (60, 36, 24),
                             (leg_x - 6, top + 14, 12, FLOOR_Y - top - 14))
        pygame.draw.polygon(self.screen, CLOTH, [(x0 - 6, top), (x1 + 6, top),
                                                 (x1 + 12, top + 70), (x0 - 12, top + 70)])
        for i in range(int(x0) - 12, int(x1) + 12, 16):
            pygame.draw.rect(self.screen, (200, 50, 50), (i, top + 60, 8, 10))
        pygame.draw.line(self.screen, (190, 185, 175), (x0 - 6, top), (x1 + 6, top), 3)
        # Zona de entrega: marco dorado discontinuo; se ilumina si hay algo dentro
        inside = any(d.state == "active" and d.zone_contacts > 0 for d in world.dishes)
        color = GREEN if inside else GOLD
        zone_top = top - ZONE_HEIGHT
        for x in range(int(x0), int(x1), 18):
            pygame.draw.line(self.screen, color, (x, zone_top), (min(x + 10, x1), zone_top), 2)
        for y in range(int(zone_top), int(top), 18):
            pygame.draw.line(self.screen, color, (x0, y), (x0, min(y + 10, top)), 2)
            pygame.draw.line(self.screen, color, (x1, y), (x1, min(y + 10, top)), 2)
        self.text("MESA 4", ((x0 + x1) / 2, zone_top - 14), color, self.font_small, center=True)

    def _draw_diner_table(self, rect):
        """Mesa ocupada (mantel largo) con un cartel de reservado."""
        x0, x1, top = rect
        pygame.draw.rect(self.screen, (236, 222, 190), (x0, top, x1 - x0, FLOOR_Y - top))
        pygame.draw.rect(self.screen, (170, 150, 110), (x0, top, x1 - x0, FLOOR_Y - top), 3)
        pygame.draw.line(self.screen, (200, 60, 60), (x0, top + 18), (x1, top + 18), 4)
        self.text("RESERVADO", ((x0 + x1) / 2, top + 50), (120, 60, 40), self.font_small,
                  center=True, shadow=False)

    def _draw_vase(self, vase):
        """Jarrón con flores sobre una mesa ocupada."""
        points = vase.get_vertices()
        pygame.draw.polygon(self.screen, (70, 110, 170), points)
        pygame.draw.polygon(self.screen, (30, 50, 90), points, 2)
        top = min(p.y for p in points)
        center = sum(p.x for p in points) / len(points)
        for dx, color in ((-10, (240, 90, 120)), (0, (250, 220, 80)), (10, (240, 90, 120))):
            pygame.draw.line(self.screen, (60, 140, 60), (center, top), (center + dx, top - 18), 2)
            pygame.draw.circle(self.screen, color, (center + dx, top - 20), 6)

    def _draw_lamp(self, lamp):
        """Cable, pantalla de latón y bombilla con brillo."""
        body = lamp.body
        pygame.draw.line(self.screen, (25, 20, 20), lamp.anchor, body.position, 3)
        glow = pygame.Surface((120, 120), pygame.SRCALPHA)
        pygame.draw.circle(glow, (255, 230, 150, 50), (60, 60), 58)
        bulb = body.local_to_world((0, 43))
        self.screen.blit(glow, (bulb.x - 60, bulb.y - 60))
        pygame.draw.circle(self.screen, (255, 245, 190), bulb, 9)
        self.poly(body, [(-11, 0), (11, 0), (36, 38), (-36, 38)], (200, 150, 50), (110, 75, 20))

    def _draw_door(self, world):
        """Tabique, puerta batiente con ojo de buey y semáforo de aviso."""
        door = world.door
        pygame.draw.rect(self.screen, (225, 215, 200), (door.hinge.x - 10, CEILING_Y,
                                                        20, door.hinge.y - CEILING_Y))
        self.text("COCINA", (door.hinge.x + 18, CEILING_Y + 10), CREAM, self.font_small)
        body = door.body
        self.poly(body, [(-8, 0), (8, 0), (8, door.length), (-8, door.length)],
                  (170, 110, 60), (90, 55, 30), 3)
        pygame.draw.circle(self.screen, (160, 210, 230), body.local_to_world((0, 90)), 6)
        pygame.draw.circle(self.screen, (230, 230, 240), body.local_to_world((0, 200)), 5)
        phase = door.phase(world.clock)
        color = {"closed": RED, "warning": ORANGE, "open": GREEN}[phase]
        light = (door.hinge.x + 40, door.hinge.y - 40)
        pygame.draw.circle(self.screen, DARK, light, 13)
        pygame.draw.circle(self.screen, color, light, 10)
        if phase == "warning":
            self.text("¡SE ABRE!", (door.hinge.x - 140, door.hinge.y + 20), ORANGE,
                      self.font_small)

    def _draw_cat(self, cat):
        """Gato atigrado naranja; agachado avisa con una exclamación."""
        feet_x, feet_y = cat.body.position
        fur, stripe, outline = (232, 140, 50), (160, 80, 25), (60, 30, 10)
        squash = 0.6 if cat.state == "crouch" else 1.0
        height = 26 * squash
        pygame.draw.arc(self.screen, outline, (feet_x + 16, feet_y - 62, 44, 62), -0.3, 1.8, 9)
        pygame.draw.arc(self.screen, fur, (feet_x + 18, feet_y - 60, 40, 60), -0.3, 1.8, 6)
        body = pygame.Rect(feet_x - 32, feet_y - height - 2, 64, height + 2)
        pygame.draw.ellipse(self.screen, fur, body)
        for stripe_x in (-14, -2, 10, 22):
            pygame.draw.line(self.screen, stripe, (feet_x + stripe_x, body.top + 3),
                             (feet_x + stripe_x - 4, body.top + height * 0.6), 3)
        pygame.draw.ellipse(self.screen, outline, body, 2)
        head = (feet_x - 30, feet_y - 30 * squash - 4)
        for side in (-1, 1):
            ear = [(head[0] + side * 4, head[1] - 10), (head[0] + side * 13, head[1] - 4),
                   (head[0] + side * 11, head[1] - 22)]
            pygame.draw.polygon(self.screen, fur, ear)
            pygame.draw.polygon(self.screen, outline, ear, 2)
        pygame.draw.circle(self.screen, fur, head, 14)
        pygame.draw.circle(self.screen, outline, head, 14, 2)
        for side in (-1, 1):
            eye = (head[0] + side * 5 - 2, head[1] - 2)
            pygame.draw.circle(self.screen, (40, 120, 40), eye, 3)
        pygame.draw.circle(self.screen, (240, 120, 140), (head[0] - 2, head[1] + 4), 2)
        if cat.state == "crouch":
            self.text("!", (feet_x - 30, feet_y - 80), ORANGE, self.font_big, center=True)

    def _draw_fan(self, world):
        """Ventilador de pared que sopla hacia la izquierda."""
        fan_x, fan_y = world.draft["fan"]
        pygame.draw.line(self.screen, (60, 60, 64), (fan_x, fan_y), (WIDTH, fan_y), 6)
        pygame.draw.circle(self.screen, (90, 100, 110), (fan_x, fan_y), 40)
        pygame.draw.circle(self.screen, (40, 44, 50), (fan_x, fan_y), 40, 3)
        spin = world.clock * (4 + 20 * world.draft_strength())
        for i in range(3):
            angle = spin + i * 2 * math.pi / 3
            tip = (fan_x + math.cos(angle) * 34, fan_y + math.sin(angle) * 34)
            pygame.draw.line(self.screen, (210, 215, 220), (fan_x, fan_y), tip, 8)
        pygame.draw.circle(self.screen, GOLD, (fan_x, fan_y), 7)

    def _draw_draft(self, world):
        """Líneas de viento, más visibles cuanto más fuerte sopla."""
        x0, y0, x1, y1 = world.draft["rect"]
        strength = world.draft_strength()
        alpha = int(40 + 150 * strength)
        layer = pygame.Surface((x1 - x0, y1 - y0), pygame.SRCALPHA)
        for i in range(9):
            line_y = (i + 0.5) * (y1 - y0) / 9
            offset = (world.clock * (120 + 500 * strength) + i * 97) % (x1 - x0 + 120)
            line_x = (x1 - x0) - offset
            pygame.draw.line(layer, (220, 240, 255, alpha), (line_x, line_y),
                             (line_x + 70, line_y), 2)
        self.screen.blit(layer, (x0, y0))
        if strength > 0.6:
            self.text("RACHA DE AIRE", (x0 + 10, y0 + 6), (200, 230, 255), self.font_small)

    def _draw_tray(self, tray):
        """Bandeja plateada con un guante blanco debajo."""
        body = tray.body
        glove = body.local_to_world((0, 14))
        pygame.draw.circle(self.screen, (245, 245, 245), glove, 11)
        pygame.draw.circle(self.screen, (150, 150, 150), glove, 11, 2)
        half_w, half_h = TRAY_WIDTH / 2, TRAY_THICKNESS / 2
        self.poly(body, [(-half_w, -half_h), (half_w, -half_h), (half_w - 6, half_h),
                         (-half_w + 6, half_h)], SILVER, (90, 95, 105), 2)
        start = body.local_to_world((-half_w + 10, -1))
        end = body.local_to_world((half_w - 10, -1))
        pygame.draw.line(self.screen, (250, 252, 255), start, end, 2)

    def _draw_dish(self, dish):
        """Dibuja un objeto reconocible según su tipo."""
        body = dish.body
        name = dish.kind_name
        if name == "plate":
            self.poly(body, trapezoid(56, 76, 9), (250, 250, 246), (110, 110, 125))
            pygame.draw.line(self.screen, (70, 110, 180), body.local_to_world((-34, -7)),
                             body.local_to_world((34, -7)), 2)
        elif name == "cup":
            pygame.draw.circle(self.screen, (110, 110, 125), body.local_to_world((19, -15)), 9, 4)
            self.poly(body, trapezoid(26, 34, 28), (250, 250, 246), (110, 110, 125))
            self.poly(body, trapezoid(32, 33, 3, -24), (110, 65, 35))
        elif name == "glass":
            self.poly(body, trapezoid(24, 30, 38), (200, 235, 250), (70, 140, 190))
            self.poly(body, trapezoid(24, 28, 22, -2), (120, 190, 235))
        elif name == "wine":
            self.poly(body, trapezoid(30, 30, 4), (215, 240, 250), (70, 140, 190))
            self.poly(body, trapezoid(5, 5, 24, -4), (215, 240, 250), (70, 140, 190), 1)
            bowl = [(-5, -28), (5, -28), (14, -40), (14, -58), (-14, -58), (-14, -40)]
            self.poly(body, bowl, (215, 240, 250), (70, 140, 190))
            self.poly(body, [(-4, -30), (4, -30), (12, -41), (12, -46), (-12, -46), (-12, -41)],
                      (170, 30, 60))
        elif name == "bottle":
            self.poly(body, trapezoid(26, 26, 60), (60, 160, 75), (220, 250, 220))
            self.poly(body, [(-13, -60), (13, -60), (5, -74), (5, -92), (-5, -92), (-5, -74)],
                      (60, 160, 75), (220, 250, 220))
            self.poly(body, trapezoid(24, 24, 20, -18), (245, 232, 200))
            self.poly(body, trapezoid(10, 10, 8, -84), GOLD)
        else:
            width = dish.kind.width
            tier = -dish.kind.parts[0][1][2][1]     # alto del piso (sin la guinda)
            self.poly(body, trapezoid(width, width, tier), (250, 196, 214), (170, 90, 120))
            self.poly(body, trapezoid(width - 2, width - 2, 7, 7 - tier), (255, 252, 252))
            for i in range(int(-width / 2) + 6, int(width / 2) - 4, 12):
                pygame.draw.circle(self.screen, (255, 252, 252),
                                   body.local_to_world((i + 3, 8 - tier)), 4)
            if name == "cake_small":
                pygame.draw.circle(self.screen, (220, 30, 50), body.local_to_world((0, -29)), 6)
        if dish.state == "served":
            mark = body.local_to_world((0, -dish.kind.height - 12))
            pygame.draw.circle(self.screen, GREEN, mark, 6)

    def _draw_fragment(self, fragment):
        """Fragmento de vidrio, cerámica o tarta; se desvanece al final."""
        points = [fragment.body.local_to_world(v) for v in fragment.shape.get_vertices()]
        fade = clamp((FRAGMENT_LIFETIME - fragment.age) / 1.5, 0, 1)
        color = [int(own * fade + floor * (1 - fade))
                 for own, floor in zip(fragment.color, FLOOR_COLOR)]
        pygame.draw.polygon(self.screen, color, points)
        pygame.draw.polygon(self.screen, (40, 40, 50), points, 1)

    # ----- Marcador y paneles -----
    def _draw_hud(self, game):
        """Franja superior: nivel, servidos, rotos, tiempo, puntos y nivel de burbuja."""
        pygame.draw.rect(self.screen, DARK, (0, 0, WIDTH, CEILING_Y - 6))
        level = LEVELS[game.level_index]
        world = game.world
        if game.state in ("menu", "final"):
            self.text("EL CAMARERO EQUILIBRISTA", (20, 12), GOLD)
        else:
            self.text(level["name"], (20, 12), GOLD)
            served = world.count("served")
            served_color = GREEN if served >= level["required"] else CREAM
            self.text(f"Servidos {served}/{len(level['dishes'])} (mín. {level['required']})",
                      (330, 12), served_color)
            self.text(f"Rotos {world.count('broken')}", (650, 12),
                      RED if world.count("broken") else CREAM)
            left = max(0, level["time"] - game.level_time)
            self.text(f"Tiempo {int(left) // 60}:{int(left) % 60:02d}", (780, 12),
                      RED if left < 15 else CREAM)
            current = max(0, game.level_points) if game.state == "play" else 0
            shown = game.totals["score"] + current
            self.text(f"Puntos {shown}", (960, 12))
        # Nivel de burbuja: muestra la inclinación de la bandeja
        angle = wrap_angle(world.tray.body.angle)
        rect = pygame.Rect(1150, 14, 110, 18)
        pygame.draw.rect(self.screen, (60, 80, 60), rect, border_radius=9)
        pygame.draw.rect(self.screen, CREAM, rect, 2, border_radius=9)
        pygame.draw.line(self.screen, CREAM, (rect.centerx, rect.top + 2),
                         (rect.centerx, rect.bottom - 2))
        bubble_x = rect.centerx + clamp(angle / TILT_LIMIT, -1, 1) * 46
        pygame.draw.circle(self.screen, (200, 255, 160), (bubble_x, rect.centery), 7)

    def _status(self, game, controls, camera, mouse_mode):
        """Mensaje de estado principal y su color."""
        if not mouse_mode and camera is None:
            return "SIN CÁMARA: revisa la webcam o usa --mouse", RED
        if not controls.visible:
            return "NO SE VE LA MANO: la bandeja se queda quieta", RED
        if controls.calibrating:
            return "CALIBRANDO: mano abierta, recta y quieta", ORANGE
        if game.state != "play":
            return "Mantén la pinza (pulgar + índice) para continuar", CREAM
        world = game.world
        if not world.spawned:
            return "Aparta la bandeja de la barra para recibir la comanda", ORANGE
        active = [dish for dish in world.dishes if dish.state == "active"]
        on_bar = [dish for dish in active if dish.body.position.x < BAR_RECT[1]]
        if on_bar and len(on_bar) == len(active):
            return "Mete la bandeja bajo la comanda y súbela despacio", CREAM
        return "Llévalo a la mesa y baja la bandeja despacio a través del mantel", CREAM

    def _draw_panel(self, game, controls, camera, mouse_mode):
        """Panel inferior: estado, ayuda, barra de la pinza y webcam."""
        top = FLOOR_Y + 10
        pygame.draw.rect(self.screen, DARK, (0, top, WIDTH, HEIGHT - top))
        status, color = self._status(game, controls, camera, mouse_mode)
        self.text(status, (20, top + 10), color)
        level = LEVELS[game.level_index]
        hint = ("Mano abierta mirando a la cámara = bandeja. Muévela para llevarla, "
                "gírala como un volante para inclinarla.")
        if game.state == "play":
            hint = level["hint"] + ". Si algo cae o choca fuerte, se rompe."
        self.text(hint, (20, top + 44), GREY, self.font_small, shadow=False)
        if mouse_mode:
            self.text("MODO RATÓN: rueda o Q/E inclinan, clic mantenido = pinza", (20, top + 70),
                      GREY, self.font_small, shadow=False)
        if game.state != "play":
            bar = pygame.Rect(780, top + 14, 240, 18)
            pygame.draw.rect(self.screen, (70, 64, 60), bar, border_radius=8)
            fill = bar.copy()
            fill.width = int(bar.width * game.button.progress)
            if fill.width > 0:
                pygame.draw.rect(self.screen, GOLD, fill, border_radius=8)
            label = "PINZA" if game.button.armed else "SUELTA"
            self.text(label, (bar.right + 10, bar.y), GOLD if game.button.armed else GREY,
                      self.font_small, shadow=False)
        self._draw_camera(controls, camera, mouse_mode)

    def _draw_camera(self, controls, camera, mouse_mode):
        """Miniatura de la webcam con el esqueleto de la mano que manda."""
        width, height = 128, 96
        left, top = WIDTH - width - 10, HEIGHT - height - 8
        pygame.draw.rect(self.screen, (60, 54, 50), (left - 3, top - 3, width + 6, height + 6))
        if mouse_mode or camera is None or camera[0] is None:
            message = "MODO RATÓN" if mouse_mode else "SIN IMAGEN"
            self.text(message, (left + width / 2, top + height / 2), CREAM, self.font_tiny,
                      center=True)
            return
        rgb, hands = camera
        thumbnail = cv2.flip(cv2.resize(rgb, (width, height), interpolation=cv2.INTER_AREA), 1)
        surface = pygame.image.frombuffer(thumbnail.tobytes(), (width, height), "RGB")
        self.screen.blit(surface, (left, top))
        chains = ((0, 1, 2, 3, 4), (0, 5, 6, 7, 8), (5, 9, 10, 11, 12),
                  (9, 13, 14, 15, 16), (13, 17, 18, 19, 20), (17, 0))
        if controls.box.placed and controls.visible:
            zone = pygame.Rect(left + round(controls.box.left * width), top + round(controls.box.top * height),
                               round(HAND_BOX[0] * width), round(HAND_BOX[1] * height))
            pygame.draw.rect(self.screen, (120, 220, 120), zone, 1)
        for index, (hand, _) in enumerate(hands):
            color = GOLD if index == controls.index else GREY
            points = [(left + clamp(1 - point.x, 0, 1) * (width - 1),
                       top + clamp(point.y, 0, 1) * (height - 1)) for point in hand]
            for chain in chains:
                pygame.draw.lines(self.screen, color, False, [points[i] for i in chain], 2)
        self.text("WEBCAM", (left + 3, top + 2), CREAM, self.font_tiny)

    def _card(self, lines, height):
        """Tarjeta centrada sobre la sala para los menús."""
        rect = pygame.Rect(0, 0, 760, height)
        rect.center = (WIDTH // 2, (CEILING_Y + FLOOR_Y) // 2)
        layer = pygame.Surface(rect.size, pygame.SRCALPHA)
        layer.fill((25, 20, 22, 235))
        self.screen.blit(layer, rect)
        pygame.draw.rect(self.screen, GOLD, rect, 3, border_radius=6)
        line_top = rect.top + 26
        for text, color, font in lines:
            if text:
                center = (rect.centerx, line_top + font.get_height() // 2)
                self.text(text, center, color, font, center=True)
            line_top += font.get_height() + 10

    def _draw_menu(self):
        """Pantalla de inicio con las instrucciones."""
        self._card([
            ("EL CAMARERO EQUILIBRISTA", GOLD, self.font_big),
            ("Tu mano abierta, mirando a la cámara, es la bandeja.", CREAM, self.font),
            ("Muévela para llevarla. Gírala como un volante para inclinarla.",
             CREAM, self.font_small),
            ("Recoge la comanda: mete la bandeja bajo la barra y súbela despacio.",
             CREAM, self.font_small),
            ("Sírvela: baja la bandeja despacio a través del mantel de la mesa.",
             CREAM, self.font_small),
            ("Si algo cae al suelo o choca fuerte, se rompe.", CREAM, self.font_small),
            ("", CREAM, self.font_small),
            ("Mantén la pinza 0,8 s para empezar", GOLD, self.font),
        ], 360)

    def _draw_result(self, game):
        """Resultado del nivel: servidos, rotos, propina."""
        result = game.result
        title = "¡Servicio completado!" if result["passed"] else "El cliente se ha ido..."
        action = ("Pinza: siguiente nivel" if game.level_index + 1 < len(LEVELS) else
                  "Pinza: ver la cuenta final") if result["passed"] else "Pinza: reintentar"
        self._card([
            (title, GREEN if result["passed"] else RED, self.font_big),
            (f"Servidos {result['served']} de {result['total']} (mínimo {result['required']})",
             CREAM, self.font),
            (f"Rotos {result['broken']}   ·   Volcados o perdidos {result['lost']}",
             CREAM, self.font),
            (f"Tiempo {result['time']:.0f} s   ·   Propina {result['tip']}", CREAM, self.font),
            (f"Puntos del nivel {result['points']}", GOLD, self.font),
            ("", CREAM, self.font_small),
            (action, GOLD, self.font),
        ], 340)

    def _draw_final(self, game):
        """Cuenta final de la partida."""
        totals = game.totals
        if totals["broken"] == 0:
            rank = "Camarero del año: ni una copa rota"
        elif totals["score"] >= 1500:
            rank = "Camarero del mes"
        else:
            rank = "Aprendiz con futuro (y con delantal)"
        self._card([
            ("LA CUENTA, POR FAVOR", GOLD, self.font_big),
            (f"Puntuación total {totals['score']}", CREAM, self.font),
            (f"Servidos {totals['served']}   ·   Rotos {totals['broken']}", CREAM, self.font),
            (f"Propinas {totals['tips']}   ·   Tiempo {totals['time']:.0f} s   ·   "
             f"Intentos {totals['attempts']}", CREAM, self.font_small),
            (rank, GREEN, self.font),
            ("", CREAM, self.font_small),
            ("Pinza: jugar otra vez", GOLD, self.font),
        ], 330)


# ---------------------------------------------------------------------------
# 7. BUCLE PRINCIPAL
# ---------------------------------------------------------------------------
def ensure_model():
    """Descarga el modelo de MediaPipe si no está junto al programa."""
    if MODEL_PATH.exists():
        return
    print("Downloading the MediaPipe Hand Landmarker model...")
    partial = MODEL_PATH.with_suffix(".download")
    try:
        urlretrieve(MODEL_URL, partial)
        partial.replace(MODEL_PATH)
    except OSError as error:
        partial.unlink(missing_ok=True)
        raise SystemExit(f"Model download failed: {error}\n"
                         f"Save {MODEL_URL} as {MODEL_PATH}") from error


def run_game(screen, tracker, mouse_mode):
    """Bucle del juego: entrada, física, dibujo. tracker es None con ratón."""
    clock = pygame.time.Clock()
    game = Game()
    renderer = Renderer(screen)
    controls = MouseHand() if mouse_mode else TrayHand()
    last_sample = -1
    dt = 1 / FPS
    running = True
    while running:
        space_pressed = False
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                running = False
            elif event.type == pygame.KEYDOWN:
                if event.key == pygame.K_ESCAPE:
                    running = False
                elif event.key == pygame.K_F11:
                    pygame.display.toggle_fullscreen()
                elif event.key == pygame.K_r and game.state == "play":
                    game.start_level(game.level_index)
                elif event.key in (pygame.K_SPACE, pygame.K_RETURN) and game.state != "play":
                    space_pressed = True
            if mouse_mode:
                controls.handle_event(event)
        if mouse_mode:
            controls.update(dt)
            camera = None
        else:
            hands, aspect, rgb, sample_id, stale = tracker.snapshot()
            # Los gestos se evalúan una vez por resultado nuevo de MediaPipe
            if sample_id != last_sample or stale:
                controls.update(hands, aspect)
                last_sample = sample_id
            camera = (rgb, hands)
        if space_pressed:
            game.advance()
        game.update(controls, dt)
        renderer.draw(game, controls, camera, mouse_mode)
        pygame.display.flip()
        # Tiempo real del fotograma, limitado para no dar saltos enormes
        dt = min(clock.tick(FPS) / 1000, MAX_FRAME_DT) or 1 / FPS


def main():
    """Lee los argumentos, abre la ventana y, si hace falta, la cámara."""
    parser = argparse.ArgumentParser(description="El camarero equilibrista (SIPC P3)")
    parser.add_argument("--mouse", action="store_true", help="play with the mouse, without camera")
    parser.add_argument("--camera", type=int, default=CAMERA_INDEX, help="webcam index")
    parser.add_argument("--ventana", action="store_true", help="start in a window")
    args = parser.parse_args()

    pygame.init()
    flags = pygame.SCALED | (0 if args.ventana else pygame.FULLSCREEN)
    screen = pygame.display.set_mode((WIDTH, HEIGHT), flags)
    pygame.display.set_caption("El camarero equilibrista - SIPC P3")
    try:
        if args.mouse:
            run_game(screen, None, True)
            return
        import mediapipe as mp
        ensure_model()
        options = mp.tasks.vision.HandLandmarkerOptions(
            base_options=mp.tasks.BaseOptions(model_asset_path=str(MODEL_PATH)),
            running_mode=mp.tasks.vision.RunningMode.VIDEO,
            num_hands=2,
            min_hand_detection_confidence=MIN_CONFIDENCE,
            min_hand_presence_confidence=MIN_CONFIDENCE,
        )
        camera = cv2.VideoCapture(args.camera)
        if not camera.isOpened():
            print(f"Could not open webcam {args.camera}. Use --camera N or --mouse.")
        camera.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        camera.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
        stopped = True
        try:
            with mp.tasks.vision.HandLandmarker.create_from_options(options) as landmarker:
                tracker = HandThread(camera, landmarker)
                try:
                    run_game(screen, tracker, False)
                finally:
                    stopped = tracker.stop()
        finally:
            # Con un hilo colgado en camera.read() no se libera la cámara
            if stopped:
                camera.release()
    finally:
        pygame.quit()


if __name__ == "__main__":
    main()
