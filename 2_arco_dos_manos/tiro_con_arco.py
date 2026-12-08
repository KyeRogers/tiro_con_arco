"""
ARQUERO - Tiro con arco controlado con las manos
Práctica 3 SIPC: Interacción con un motor de física 2D (Pymunk)
a través del reconocimiento de gestos (MediaPipe).

Idea: se juega como un arquero de verdad, con DOS MANOS.
  * MANO DEL ARCO (la más adelantada, la más cercana a la cámara): su POSICIÓN mueve el arco y su ORIENTACIÓN (vector
    muñeca -> nudillo del dedo corazón) lo inclina para apuntar.
    El arco es un cuerpo DINÁMICO de Pymunk que sigue a la mano mediante
    restricciones (PivotJoint + GearJoint), no se teletransporta.
  * MANO DE LA CUERDA: se acerca al arco, hace PINZA (pulgar + índice) para
    coger la cuerda, se aleja hacia atrás (hacia el jugador o hacia un lado)
    para tensarla (más distancia = más potencia) y al ABRIR la pinza se
    dispara la flecha.
  * Con una sola mano visible: pinza con la mano del arco para cargar
    (la potencia sube con el tiempo) y se abre para disparar.
  * En la pantalla final, mantener la pinza 2 s vuelve a empezar.

Física y colisiones (Pymunk):
  * Las flechas tienen aerodinámica: una fuerza de arrastre en la cola hace
    que se orienten según su trayectoria. El viento las desvía.
  * space.on_collision gestiona:
      - flecha / diana      -> se clava; puntos según el anillo (2..10)
      - flecha / péndulo    -> se clava y le transmite su impulso (se balancea)
      - flecha / globo      -> el globo explota y la flecha sigue su vuelo
      - flecha / suelo      -> se clava en el suelo (fallo)
  * Las flechas clavadas se unen al objeto con dos PivotJoint.
  * Niveles: la diana empieza a moverse, el viento aumenta y salen globos
    dorados. Cámara lenta al hacer diana.

Controles: ESC salir · R reiniciar · D depuración · F11 pantalla completa
Sin cámara: python tiro_con_arco.py --mouse
  (ratón = mano del arco, rueda = inclinar, mantener clic izq. = cargar)
"""

import math
import os
import random
import sys
import time
from urllib.request import urlretrieve

import cv2
import numpy as np
import pygame
import pymunk
from pymunk.vec2d import Vec2d

# ---------------------------------------------------------------------------
# Configuración
# ---------------------------------------------------------------------------
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, "hand_landmarker.task")
MODEL_URL = ("https://storage.googleapis.com/mediapipe-models/hand_landmarker/"
             "hand_landmarker/float16/1/hand_landmarker.task")

W, H = 1100, 650
FPS = 60
GROUND_Y = H - 40
N_ARROWS = 15                       # flechas por partida
ARCHER_ZONE = (40, 380, 120, H - 110)   # x_min, x_max, y_min, y_max del arco
AIM_LIMITS = (math.radians(-85), math.radians(60))
MAX_RESULT_AGE = 400                # ms: resultados de MediaPipe más viejos se ignoran
RELEASE_FRAMES = 1                  # muestras nuevas seguidas con la pinza abierta para disparar
PINCH_CLOSE, PINCH_OPEN = 0.30, 0.55  # pinza (3D): cerrar por debajo, abrir por encima (histéresis)
RELEASE_DELTA = 0.18                # soltar = abrir la pinza esto por encima de su punto más cerrado
RELEASE_FLOOR = 0.40                # ...pero nunca por debajo de esto (con la mano lejos la medida es ruidosa)
RELEASE_LOOKBACK = 0.4              # s: la flecha sale con la potencia máxima de este último tramo
LOSS_GRACE = 0.35                   # s: una mano perdida menos que esto no cancela la tensión
ROLE_SWAP_MS = 400                  # ms que la cuerda debe estar más adelantada para pasar a ser el arco
ROLE_MEMORY_MS = 1500               # una mano que reaparece antes de esto recupera su rol
LATERAL_FULL = 1.8                  # tensión lateral máxima: palmas que se aleja la mano
DEPTH_FULL = 0.30                   # tensión en profundidad máxima: la palma se ve un 30 % más pequeña
RESTART_HOLD = 2.0                  # s de pinza mantenida para jugar otra vez al acabar
DEPTH_ROLE_MARGIN = 1.15            # el arco es la mano un 15 % más grande (más cerca de la cámara)
MIN_SPEED, MAX_SPEED = 350, 1600    # velocidad de la flecha (px/s)
DRAG = 0.02                        # constante aerodinámica de las plumas

# Tipos de colisión
COLL_ARROW, COLL_BOARD, COLL_PENDULUM, COLL_BALLOON, COLL_GROUND = 1, 2, 3, 4, 5
ARCHER_GROUP = 1     # flechas en el mismo grupo => no chocan entre ellas
CAT_GROUND = 0b10    # categoría del suelo (los globos no chocan con él)

# Landmarks de MediaPipe
WRIST, THUMB_TIP, INDEX_TIP, MIDDLE_MCP = 0, 4, 8, 9
INDEX_MCP, PINKY_MCP = 5, 17
# Segmentos rígidos de la palma: miden la escala de la mano en la imagen
PALM_SEGMENTS = [(WRIST, INDEX_MCP), (WRIST, MIDDLE_MCP), (WRIST, PINKY_MCP), (INDEX_MCP, PINKY_MCP)]
HAND_CONNECTIONS = [
    (0, 1), (1, 2), (2, 3), (3, 4), (0, 5), (5, 6), (6, 7), (7, 8),
    (5, 9), (9, 10), (10, 11), (11, 12), (9, 13), (13, 14), (14, 15),
    (15, 16), (13, 17), (17, 18), (18, 19), (19, 20), (0, 17),
]

# Colores
WHITE = (245, 245, 245)
BLACK = (25, 25, 25)
GOLD = (255, 205, 40)
RED = (225, 50, 50)
BLUE = (50, 120, 230)
GREEN = (90, 200, 110)
CYAN = (90, 210, 255)
WOOD = (150, 95, 45)
DARK_WOOD = (100, 60, 25)

# Anillos de la diana: (semialtura máxima en px, puntos, color)
RINGS = [(10, 10, GOLD), (27, 8, RED), (45, 6, BLUE), (65, 4, BLACK), (85, 2, WHITE)]


def wrap_angle(a):
    return (a + math.pi) % (2 * math.pi) - math.pi


def clamp(v, lo, hi):
    return max(lo, min(hi, v))


# ---------------------------------------------------------------------------
# 1. RECONOCIMIENTO DE LAS MANOS (MediaPipe)
# ---------------------------------------------------------------------------
class HandInfo:
    """Estado filtrado de una mano con un rol (arco o cuerda)."""

    def __init__(self):
        self.detected = False
        self.pos = Vec2d(200, H / 2)   # posición en pantalla (zona del arquero)
        self.cam = Vec2d(0, 0)         # posición en píxeles de la cámara
        self.angle = 0.0               # orientación (rad); 0 = mano vertical
        self.palm = 80.0               # tamaño de la palma en px (referencia)
        self.pinch = False
        self.pinch_min = 1.0           # medida más cerrada de la pinza actual
        self._prev_raw = None
        self._unwrapped = 0.0

    def update(self, m):
        """m = medidas en bruto de una mano (ver HandTracker._measure)."""
        first = not self.detected
        self.detected = True
        a = 1.0 if first else 0.5          # filtro exponencial (0.5 = suave)

        # Posición: la imagen completa se mapea a la zona del arquero
        x0, x1, y0, y1 = ARCHER_ZONE
        nx = clamp((m["norm"].x - 0.1) / 0.8, 0, 1)
        ny = clamp((m["norm"].y - 0.1) / 0.8, 0, 1)
        target = Vec2d(x0 + nx * (x1 - x0), y0 + ny * (y1 - y0))
        self.pos = self.pos + (target - self.pos) * a
        self.cam = self.cam + (m["cam"] - self.cam) * a
        self.palm = self.palm + (m["palm"] - self.palm) * a

        # Orientación con "desenrollado" para evitar saltos de 2*pi
        raw = m["angle"]
        if self._prev_raw is None or first:
            self._unwrapped = wrap_angle(raw)
            self.angle = self._unwrapped
        else:
            self._unwrapped += wrap_angle(raw - self._prev_raw)
        self._prev_raw = raw
        self.angle = self.angle + (self._unwrapped - self.angle) * a

        # Pinza con histéresis. Se cierra por debajo de PINCH_CLOSE. Se abre
        # al separar los dedos RELEASE_DELTA respecto a lo más cerrada que ha
        # estado esta pinza (cada orientación de la mano da un valor distinto,
        # así basta con abrir un poco) o al pasar de PINCH_OPEN.
        r = m["pinch_ratio"]
        if self.pinch:
            self.pinch_min = min(self.pinch_min, r)
            self.pinch = r < min(PINCH_OPEN, max(RELEASE_FLOOR, self.pinch_min + RELEASE_DELTA))
        elif r < PINCH_CLOSE:
            self.pinch = True
            self.pinch_min = r

    def lost(self):
        """La mano deja de verse. La pinza conserva su estado: si la mano
        vuelve enseguida todavía en pinza, no debe contar como soltar la
        cuerda (disparar exige además verla detectada y abierta)."""
        self.detected = False
        self._prev_raw = None


class Controls:
    def __init__(self):
        self.bow = HandInfo()
        self.draw = HandInfo()
        self.error = ""            # problema de cámara que se muestra en el HUD
        self.lock_roles = False    # True mientras se tensa: los roles no se intercambian
        # True solo en el tick en que llega un resultado NUEVO de MediaPipe.
        # Los gestos (confirmar que se suelta la pinza) se cuentan por
        # muestras, no por frames de juego, que pueden ir más rápido.
        self.new_sample = False


class HandTracker:
    def __init__(self, camera_index=0):
        import mediapipe as mp
        if not os.path.exists(MODEL_PATH):
            # El modelo está en el campus; si falta, se descarga una vez
            print("Descargando el modelo hand_landmarker.task...")
            urlretrieve(MODEL_URL, MODEL_PATH + ".download")
            os.replace(MODEL_PATH + ".download", MODEL_PATH)
        self.mp = mp
        self.cap = cv2.VideoCapture(camera_index)
        # (resultado, timestamp_ms) publicado por el callback como UNA tupla
        self.latest = None
        self.last_processed_ms = -1  # último timestamp ya aplicado a las manos
        self.min_result_ms = 0       # tras un fallo de cámara, ignorar lo anterior
        self.frame_rgb = None
        self.controls = Controls()
        self.labeled = []          # [(landmarks, "ARCO"/"CUERDA")] para dibujar
        self._last_ts = 0
        self.seen_ms = {"bow": -10**9, "draw": -10**9}  # última vez que se vio cada rol
        self.swap_since = None     # desde cuándo la cuerda está más adelantada que el arco
        try:
            self.landmarker = self._create_landmarker(mp)
        except Exception:
            self.cap.release()       # no dejar la cámara abierta si falla MediaPipe
            raise

    def _create_landmarker(self, mp):
        options = mp.tasks.vision.HandLandmarkerOptions(
            base_options=mp.tasks.BaseOptions(model_asset_path=MODEL_PATH),
            running_mode=mp.tasks.vision.RunningMode.LIVE_STREAM,
            num_hands=2,
            min_hand_detection_confidence=0.6,
            min_tracking_confidence=0.5,
            result_callback=self._on_result,
        )
        return mp.tasks.vision.HandLandmarker.create_from_options(options)

    def _on_result(self, result, output_image, timestamp_ms):
        # Callback asíncrono: guardamos el resultado CON su timestamp para
        # poder descartarlo si se queda antiguo.
        self.latest = (result, timestamp_ms)

    def _measure(self, lm, world):
        """Medidas de una mano: lm son los landmarks de la imagen (normalizados)
        y world los mismos puntos en 3D, en metros y centrados en la mano."""
        h, w = self.frame_rgb.shape[:2]

        def px(i):
            return Vec2d(lm[i].x * w, lm[i].y * h)

        def dist3(i, j):
            a, b = world[i], world[j]
            return math.dist((a.x, a.y, a.z), (b.x, b.y, b.z))

        center = (px(WRIST) + px(MIDDLE_MCP)) / 2
        v = px(MIDDLE_MCP) - px(WRIST)
        palm_3d = max(dist3(WRIST, MIDDLE_MCP), 1e-6)
        # Escala (px por metro) ~ inversa de la distancia a la cámara. Al girar
        # la mano, los segmentos se ven acortados; el menos acortado es el que
        # mejor mide la escala, por eso se toma el máximo.
        scale = max((px(i) - px(j)).length / max(dist3(i, j), 1e-6) for i, j in PALM_SEGMENTS)
        palm_px = scale * palm_3d
        # Pinza: distancia pulgar-índice relativa a la palma, medida de dos
        # formas. En 3D no le afecta girar la mano, pero si la palma no mira a
        # la cámara los dedos se tapan y MediaPipe estima mal su profundidad
        # (la distancia sale de más). En la imagen (2D) una distancia nunca
        # sale de más, solo acortada. Basta con que una de las dos vea los
        # dedos juntos: se toma la menor.
        pinch_3d = dist3(THUMB_TIP, INDEX_TIP) / palm_3d
        pinch_2d = (px(THUMB_TIP) - px(INDEX_TIP)).length / max(palm_px, 1e-6)
        return {
            "norm": Vec2d(center.x / w, center.y / h),
            "cam": center,
            # Mano vertical (dedos arriba) => vector (0,-1) => ángulo 0.
            # Al inclinar la mano hacia atrás el arco apunta hacia arriba.
            "angle": math.atan2(v.y, v.x) + math.pi / 2,
            # Tamaño de la palma en px como si estuviera de frente: no cambia al
            # girar la mano, solo al acercarla o alejarla de la cámara.
            "palm": palm_px,
            "pinch_ratio": min(pinch_3d, pinch_2d),
            "pinch_3d": pinch_3d,
            "pinch_2d": pinch_2d,
        }

    def update(self):
        c = self.controls
        c.new_sample = False
        ok, frame = self.cap.read() if self.cap.isOpened() else (False, None)
        if not ok:
            # Sin imagen no hay manos: nunca seguimos con datos antiguos, y al
            # recuperar la imagen solo valen resultados posteriores al fallo.
            c.bow.lost()
            c.draw.lost()
            self.labeled = []
            self.frame_rgb = None
            self.min_result_ms = max(self._last_ts, time.monotonic_ns() // 1_000_000) + 1
            c.error = "Cámara sin imagen"
            return c
        frame = cv2.flip(frame, 1)                       # espejo
        self.frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        img = self.mp.Image(image_format=self.mp.ImageFormat.SRGB, data=self.frame_rgb)
        ts = max(time.monotonic_ns() // 1_000_000, self._last_ts + 1)
        self._last_ts = ts
        self.landmarker.detect_async(img, ts)

        latest = self.latest                 # se lee UNA vez por tick
        if latest is None or latest[1] < self.min_result_ms:
            # Aún no hay un resultado posterior al arranque o al fallo
            c.bow.lost()
            c.draw.lost()
            self.labeled = []
            c.error = ""
            return c
        result, result_ms = latest
        # Un resultado de hace más de MAX_RESULT_AGE ms se considera perdido
        if ts - result_ms > MAX_RESULT_AGE:
            c.bow.lost()
            c.draw.lost()
            self.labeled = []
            c.error = "Seguimiento retrasado"
            return c
        c.error = ""
        if result_ms == self.last_processed_ms:
            return c                         # mismo resultado: se conserva la pose
        self.last_processed_ms = result_ms
        c.new_sample = True
        measured = [(lm, self._measure(lm, world))
                    for lm, world in zip(result.hand_landmarks, result.hand_world_landmarks)]
        bow_hand, draw_hand = self._assign_roles(measured, c, result_ms)
        # Cambio de manos: sin tensar, si la cuerda queda claramente más
        # adelantada (más cerca de la cámara) que el arco durante ROLE_SWAP_MS,
        # se intercambian los roles.
        if bow_hand and draw_hand and not c.lock_roles \
                and draw_hand[1]["palm"] > DEPTH_ROLE_MARGIN * bow_hand[1]["palm"]:
            if self.swap_since is None:
                self.swap_since = result_ms
            elif result_ms - self.swap_since >= ROLE_SWAP_MS:
                bow_hand, draw_hand = draw_hand, bow_hand
                self.swap_since = None
        else:
            self.swap_since = None
        self.labeled = []
        for hand, info, role, label in ((bow_hand, c.bow, "bow", "ARCO"),
                                        (draw_hand, c.draw, "draw", "CUERDA")):
            if hand is None:
                info.lost()
            else:
                info.update(hand[1])
                self.seen_ms[role] = result_ms
                self.labeled.append((hand[0], label))
        return c

    def _assign_roles(self, measured, c, now_ms):
        """Decide qué mano detectada es el arco y cuál la cuerda.

        Los roles tienen memoria: un rol visto hace menos de ROLE_MEMORY_MS se
        queda con la mano más cercana a su última posición, aunque se haya
        perdido un momento o se cruce con la otra. Solo cuando no se recuerda
        ningún rol se asignan por profundidad: el arco
        es la más adelantada (la más cercana a la cámara, que se ve más grande)
        y, si están a la misma distancia, la de más a la derecha (la más
        cercana a las dianas). Vale para diestros y zurdos."""
        bow_known = now_ms - self.seen_ms["bow"] < ROLE_MEMORY_MS
        draw_known = now_ms - self.seen_ms["draw"] < ROLE_MEMORY_MS

        def dist(hand, info):
            return (hand[1]["cam"] - info.cam).length

        if len(measured) == 2:
            a, b = measured
            if bow_known and draw_known:
                same = dist(a, c.bow) + dist(b, c.draw)
                swap = dist(b, c.bow) + dist(a, c.draw)
                return (b, a) if swap < same else (a, b)
            if bow_known:                    # la otra mano acaba de entrar
                return (a, b) if dist(a, c.bow) <= dist(b, c.bow) else (b, a)
            if draw_known:
                return (b, a) if dist(a, c.draw) <= dist(b, c.draw) else (a, b)
            a, b = sorted(measured, key=lambda t: t[1]["cam"].x, reverse=True)
            if b[1]["palm"] > DEPTH_ROLE_MARGIN * a[1]["palm"]:
                a, b = b, a
            return a, b
        if len(measured) == 1:
            hand = measured[0]
            if bow_known and draw_known and dist(hand, c.draw) < dist(hand, c.bow):
                return None, hand            # es la cuerda; el arco se ha perdido
            return hand, None
        return None, None

    def camera_surface(self, size):
        if self.frame_rgb is None:
            return None
        img = self.frame_rgb.copy()
        h, w = img.shape[:2]
        for lm, label in self.labeled:
            pts = [(int(p.x * w), int(p.y * h)) for p in lm]
            col = (255, 200, 40) if label == "ARCO" else (90, 210, 255)
            for a, b in HAND_CONNECTIONS:
                cv2.line(img, pts[a], pts[b], col, 2)
            for i, p in enumerate(pts):
                cv2.circle(img, p, 4, (255, 60, 60) if i in (THUMB_TIP, INDEX_TIP) else (255, 255, 255), -1)
            if label == "ARCO":
                cv2.arrowedLine(img, pts[WRIST], pts[MIDDLE_MCP], (255, 80, 0), 3)
            cv2.putText(img, label, (pts[WRIST][0] - 30, pts[WRIST][1] + 30),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, col, 2)
        img = cv2.resize(img, size)
        return pygame.image.frombuffer(img.tobytes(), size, "RGB")

    def close(self):
        self.landmarker.close()
        self.cap.release()


class MouseTracker:
    """Para probar sin cámara: modo de una mano con el ratón."""

    def __init__(self):
        self.controls = Controls()
        self.controls.bow.detected = True
        self.controls.bow.palm = 80

    def handle_event(self, e):
        if e.type == pygame.MOUSEWHEEL:
            self.controls.bow.angle -= e.y * 0.06

    def update(self):
        b = self.controls.bow
        mx, my = pygame.mouse.get_pos()
        x0, x1, y0, y1 = ARCHER_ZONE
        b.pos = Vec2d(clamp(mx, x0, x1), clamp(my, y0, y1))
        b.pinch = pygame.mouse.get_pressed()[0]
        self.controls.new_sample = True      # cada lectura del ratón es una muestra
        return self.controls

    def camera_surface(self, size):
        return None

    def close(self):
        pass


# ---------------------------------------------------------------------------
# 2. OBJETOS DEL MUNDO FÍSICO (Pymunk)
# ---------------------------------------------------------------------------
class Bow:
    """Arco: cuerpo DINÁMICO arrastrado por un cuerpo cinemático de control.

    La mano mueve el cuerpo de control (le damos velocidad, no posición) y el
    arco lo sigue con un PivotJoint (posición) y un GearJoint (ángulo), ambos
    con fuerza limitada. El arco tiene masa e inercia: se nota el peso.
    En coordenadas locales el arco apunta hacia +x.
    """

    # Forma del arco: arco de circunferencia de centro (-60,0) y radio 70
    ARC = [Vec2d(-60 + 70 * math.cos(t), 70 * math.sin(t))
           for t in np.linspace(math.radians(-70), math.radians(70), 9)]
    TIP_TOP, TIP_BOTTOM = ARC[0], ARC[-1]
    STRING_X = ARC[0].x            # x de la cuerda en reposo (~ -36)
    MAX_PULL = 70                  # cuánto se puede tensar la cuerda (px)

    def __init__(self, space):
        self.control = pymunk.Body(body_type=pymunk.Body.KINEMATIC)
        self.control.position = (200, H / 2)
        mass = 3.0
        shapes_tmp = []
        self.body = pymunk.Body(mass, 1)  # el momento se calcula abajo
        for a, b in zip(self.ARC[:-1], self.ARC[1:]):
            s = pymunk.Segment(self.body, a, b, 4)
            s.sensor = True          # el arco no choca con nada
            shapes_tmp.append(s)
        self.body.moment = sum(pymunk.moment_for_segment(mass / len(shapes_tmp), s.a, s.b, 4)
                               for s in shapes_tmp)
        self.body.position = self.control.position
        self.shapes = shapes_tmp

        self.pivot = pymunk.PivotJoint(self.control, self.body, (0, 0), (0, 0))
        self.pivot.max_bias = 2500
        self.pivot.max_force = 150000
        self.gear = pymunk.GearJoint(self.control, self.body, 0.0, 1.0)
        self.gear.max_bias = 20
        self.gear.max_force = 1e7
        space.add(self.control, self.body, *self.shapes, self.pivot, self.gear)

    def follow(self, pos, angle, dt):
        target = Vec2d(*pos)
        self.control.velocity = (target - self.control.position) / dt
        self.control.angular_velocity = (angle - self.control.angle) / dt

    @property
    def aim(self):
        return Vec2d(1, 0).rotated(self.body.angle)


class Arrow:
    LENGTH = 90
    VERTS = [(-45, -2), (-45, 2), (38, 2), (45, 0), (38, -2)]

    def __init__(self, space, pos, angle, velocity):
        mass = 0.6
        self.body = pymunk.Body(mass, pymunk.moment_for_poly(mass, self.VERTS))
        self.body.position = pos
        self.body.angle = angle
        self.body.velocity = velocity
        self.shape = pymunk.Poly(self.body, self.VERTS)
        self.shape.friction = 0.5
        self.shape.elasticity = 0.2
        self.shape.collision_type = COLL_ARROW
        self.shape.filter = pymunk.ShapeFilter(group=ARCHER_GROUP)
        space.add(self.body, self.shape)
        self.flying = True
        self.slow_time = 0.0      # tiempo casi parada (tras rebotar)
        self.stuck_to = None
        self.joints = []

    @property
    def tip(self):
        return self.body.local_to_world((45, 0))

    def apply_aerodynamics(self, dt, wind):
        """Las plumas de la cola frenan la componente de la velocidad que es
        perpendicular a la flecha. Esa fuerza aplicada en la cola genera un
        par que endereza la flecha según su trayectoria (como una veleta)."""
        b = self.body
        pointing = b.rotation_vector
        speed = b.velocity.length
        if speed < 1:
            return
        v_perp = b.velocity - pointing * b.velocity.dot(pointing)
        force = -v_perp * speed * DRAG * b.mass
        tail = b.position - pointing * 40
        b.apply_impulse_at_world_point(force * dt, tail)
        b.angular_velocity *= 0.97 ** (dt * 240)  # amortiguación (por subpaso de 1/240 s)
        b.velocity += Vec2d(wind, 0) * dt       # el viento es una aceleración


class Board:
    """Diana de paja vista de canto (de lado). Cuerpo cinemático para poder
    moverla en niveles altos."""

    HALF_H = 85

    def __init__(self, space):
        self.body = pymunk.Body(body_type=pymunk.Body.KINEMATIC)
        self.base = Vec2d(W - 70, GROUND_Y - 190)
        self.body.position = self.base
        self.shape = pymunk.Poly.create_box(self.body, (18, self.HALF_H * 2))
        self.shape.collision_type = COLL_BOARD
        self.shape.friction = 1.0
        space.add(self.body, self.shape)

    def score_for(self, point):
        dy = abs(point.y - self.body.position.y)
        for half, pts, _ in RINGS:
            if dy <= half:
                return pts
        return 2


class Pendulum:
    """Diana colgante: un disco dinámico colgado de una cuerda (PinJoint)."""

    def __init__(self, space):
        self.anchor = Vec2d(700, 25)
        self.body = pymunk.Body(4.0, pymunk.moment_for_circle(4.0, 0, 28))
        self.body.position = self.anchor + (0, 190)
        self.shape = pymunk.Circle(self.body, 28)
        self.shape.collision_type = COLL_PENDULUM
        self.shape.friction = 1.0
        self.joint = pymunk.PinJoint(space.static_body, self.body, self.anchor, (0, 0))
        space.add(self.body, self.shape, self.joint)
        self.body.angular_velocity = 0


class Balloon:
    RADIUS = 20

    def __init__(self, space, x, golden=False):
        self.golden = golden
        self.body = pymunk.Body(0.3, pymunk.moment_for_circle(0.3, 0, self.RADIUS))
        self.body.position = (x, H + 30)
        lift = -160 if golden else -90
        # Gravedad propia: los globos "caen hacia arriba"
        # Rozamiento con el aire: conserva el 40% de la velocidad por segundo
        # (se eleva a dt para que no dependa del número de subpasos)
        self.body.velocity_func = lambda body, g, damping, dt: \
            pymunk.Body.update_velocity(body, Vec2d(0, lift), 0.4 ** dt, dt)
        self.shape = pymunk.Circle(self.body, self.RADIUS)
        self.shape.collision_type = COLL_BALLOON
        self.shape.elasticity = 0.6
        # Los globos nacen bajo el suelo y lo atraviesan al subir
        self.shape.filter = pymunk.ShapeFilter(mask=pymunk.ShapeFilter.ALL_MASKS() ^ CAT_GROUND)
        space.add(self.body, self.shape)
        self.color = GOLD if golden else random.choice([(230, 70, 90), (90, 160, 240), (120, 210, 120), (240, 140, 50)])
        self.wobble = random.uniform(0, 6.28)


# ---------------------------------------------------------------------------
# 3. JUEGO: estado, colisiones y lógica
# ---------------------------------------------------------------------------
class Game:
    def __init__(self):
        self.reset()

    def reset(self):
        self.space = pymunk.Space()
        self.space.gravity = (0, 900)
        self.space.iterations = 20

        ground = pymunk.Segment(self.space.static_body, (-500, GROUND_Y), (W + 500, GROUND_Y), 6)
        ground.collision_type = COLL_GROUND
        ground.friction = 1.0
        ground.filter = pymunk.ShapeFilter(categories=CAT_GROUND)
        self.space.add(ground)

        self.bow = Bow(self.space)
        self.board = Board(self.space)
        self.pendulum = Pendulum(self.space)
        self.arrows = []
        self.balloons = []
        self.to_stick = []        # flechas a clavar tras el step
        self.to_pop = []          # globos a explotar tras el step

        self.score = 0
        self.level = 1
        self.arrows_left = N_ARROWS
        self.shots = 0
        self.wind = 0.0
        self.drawing = False
        self.draw_mode = None     # "dos manos" / "una mano"
        self.draw_amount = 0.0
        self.pull_start = 0.0
        self.draw_palm_start = 1.0  # tamaño de la palma de la cuerda al cogerla
        # "Mano vista y abierta" en el frame anterior: solo así una pinza
        # nueva cuenta como coger la cuerda (rearme tras perder la mano).
        self.prev_bow_open = False
        self.prev_draw_open = False
        self.release_frames = 0
        self.missing_time = 0.0   # tiempo seguido sin ver una mano necesaria al tensar
        self.draw_history = []    # (tiempo de juego, tensión) para la suelta
        self.game_time = 0.0      # tiempo de juego (se ralentiza en cámara lenta)
        self.next_balloon = time.time() + 1.5
        self.slowmo = 0.0
        self.game_over = False
        self.restart_hold = 0.0   # tiempo con la pinza mantenida en la pantalla final
        self.restart_armed = False  # se ha visto la mano abierta en la pantalla final
        self.end_timer = 0.0
        self.popups = []
        self.particles = []
        self.last_hit = ""
        self._register_collisions()

    # ---------------- Colisiones ----------------
    def _register_collisions(self):
        sp = self.space
        sp.on_collision(COLL_ARROW, COLL_BOARD, begin=self._hit_board)
        sp.on_collision(COLL_ARROW, COLL_PENDULUM, begin=self._hit_pendulum)
        sp.on_collision(COLL_ARROW, COLL_BALLOON, begin=self._hit_balloon)
        sp.on_collision(COLL_ARROW, COLL_GROUND, begin=self._hit_ground)

    def _arrow_of(self, shape):
        for a in self.arrows:
            if a.shape is shape:
                return a
        return None

    def _tip_first(self, arrow, arbiter):
        """¿Ha chocado con la punta, a suficiente velocidad?"""
        cps = arbiter.contact_point_set.points
        if not cps or arrow.body.velocity.length < 200:
            return None
        # La flecha debe APUNTAR hacia la superficie (normal del contacto,
        # de la flecha hacia el objeto): si llega muy de lado, rebota.
        if arrow.body.rotation_vector.dot(arbiter.normal) < 0.35:
            return None
        # ...y el contacto debe estar en la mitad delantera (la punta)
        p = cps[0].point_a
        if (p - arrow.body.position).dot(arrow.body.rotation_vector) > 10:
            return p
        return None

    def _hit_board(self, arbiter, space, data):
        arrow = self._arrow_of(arbiter.shapes[0])
        if arrow is None or not arrow.flying:
            return
        p = self._tip_first(arrow, arbiter)
        if p is None:
            return                       # rebota (choca de lado o lenta)
        arbiter.process_collision = False
        pts = self.board.score_for(p)
        self.to_stick.append((arrow, self.board.body, p))
        self._add_points(pts, p, "¡DIANA!" if pts == 10 else "")
        if pts == 10:
            self.slowmo = 0.9
            self._burst(p, GOLD, 50)

    def _hit_pendulum(self, arbiter, space, data):
        arrow = self._arrow_of(arbiter.shapes[0])
        if arrow is None or not arrow.flying:
            return
        p = self._tip_first(arrow, arbiter)
        if p is None:
            return
        arbiter.process_collision = False
        self.to_stick.append((arrow, self.pendulum.body, p))
        self._add_points(5, p, "¡PÉNDULO!")

    def _hit_balloon(self, arbiter, space, data):
        arrow = self._arrow_of(arbiter.shapes[0])
        balloon = next((b for b in self.balloons if b.shape is arbiter.shapes[1]), None)
        if arrow is None or balloon is None or not arrow.flying:
            return
        arbiter.process_collision = False    # la flecha atraviesa el globo
        if balloon not in self.to_pop:
            self.to_pop.append(balloon)
            pts = 10 if balloon.golden else 3
            self._add_points(pts, balloon.body.position, "¡ORO!" if balloon.golden else "¡POP!")

    def _hit_ground(self, arbiter, space, data):
        arrow = self._arrow_of(arbiter.shapes[0])
        if arrow is None or not arrow.flying:
            return
        p = self._tip_first(arrow, arbiter)
        if p is None:
            return                       # de lado o lenta: rebota y se queda en el suelo
        arbiter.process_collision = False
        self.to_stick.append((arrow, space.static_body, p))

    def _stick(self, arrow, body, point):
        """Clava la flecha: la hunde un poco y la une al objeto con dos
        PivotJoint (dos puntos fijan posición y orientación)."""
        if not arrow.flying:
            return
        arrow.flying = False
        arrow.stuck_to = body
        pointing = arrow.body.rotation_vector
        if body.body_type == pymunk.Body.DYNAMIC:
            # Conservación (aprox.) del momento: el péndulo recibe el impulso
            body.apply_impulse_at_world_point(arrow.body.velocity * arrow.body.mass * 1.5, point)
        arrow.body.position = point + pointing * (14 - 45)   # punta 14 px dentro
        arrow.body.velocity = body.velocity_at_world_point(point)
        arrow.body.angular_velocity = body.angular_velocity
        arrow.shape.sensor = True            # ya no choca con nada
        for local_x in (45, 0):
            wp = arrow.body.local_to_world((local_x, 0))
            j = pymunk.PivotJoint(arrow.body, body, wp)
            j.collide_bodies = False
            arrow.joints.append(j)
        self.space.add(*arrow.joints)

    def _add_points(self, pts, pos, label):
        self.score += pts
        self.last_hit = f"+{pts} {label}".strip()
        self.popups.append([self.last_hit, Vec2d(*pos) + (0, -30), 1.6,
                            GOLD if pts >= 10 else WHITE])
        self.level = 1 + self.score // 30

    def _burst(self, pos, color, n=30):
        for _ in range(n):
            a = random.uniform(0, 2 * math.pi)
            v = Vec2d(math.cos(a), math.sin(a)) * random.uniform(60, 330)
            self.particles.append([Vec2d(*pos), v, 1.0, color])

    # ---------------- Disparo ----------------
    def _start_draw(self, mode, controls):
        if self.arrows_left <= 0 or self.game_over:
            return
        self.drawing = True
        self.draw_mode = mode
        self.draw_amount = 0.0
        if mode == "dos manos":
            self.pull_start = (controls.bow.cam - controls.draw.cam).dot(self.bow.aim)
            self.draw_palm_start = controls.draw.palm

    def _release(self):
        """Dispara con la potencia máxima de los últimos RELEASE_LOOKBACK
        segundos: al abrir la pinza la mano se mueve y la tensión medida baja
        justo antes del disparo."""
        amount = max([a for t, a in self.draw_history if self.game_time - t <= RELEASE_LOOKBACK]
                     + [self.draw_amount])
        if self.drawing and amount >= 0.12:
            self._fire(amount)
        self._cancel_draw()

    def _cancel_draw(self):
        """Suelta la cuerda SIN disparar (p. ej. al perder una mano)."""
        self.drawing = False
        self.draw_amount = 0.0
        self.release_frames = 0
        self.missing_time = 0.0

    def _released(self, hand, new_sample):
        """La pinza cuenta como soltada solo si la mano SIGUE detectada y
        abierta en RELEASE_FRAMES muestras NUEVAS seguidas de MediaPipe (un
        mismo resultado repetido en varios frames de juego cuenta una vez)."""
        if not (hand.detected and not hand.pinch):
            self.release_frames = 0
        elif new_sample:
            self.release_frames += 1
        return self.release_frames >= RELEASE_FRAMES

    def arrow_launch(self, amount):
        """Centro y velocidad con que sale la flecha. Lo usan el disparo y la
        guía de puntería, para que coincidan."""
        aim = self.bow.aim
        nock = self.bow.body.local_to_world((Bow.STRING_X - Bow.MAX_PULL * amount, 0))
        speed = MIN_SPEED + (MAX_SPEED - MIN_SPEED) * amount
        return nock + aim * 45, aim * speed

    def _fire(self, amount):
        center, velocity = self.arrow_launch(amount)
        arrow = Arrow(self.space, center, self.bow.body.angle, velocity)
        self.arrows.append(arrow)
        self.arrows_left -= 1
        self.shots += 1
        if self.shots % 3 == 0:             # el viento cambia cada 3 tiros
            strength = {1: 40, 2: 90}.get(self.level, 150)
            self.wind = random.uniform(-strength, strength)

    def _update_drawing(self, c, dt):
        bow, draw = c.bow, c.draw
        two_hands = bow.detected and draw.detected
        if not self.drawing:
            if two_hands:
                near = (draw.cam - bow.cam).length < 3.5 * bow.palm
                if draw.pinch and self.prev_draw_open and near:
                    self._start_draw("dos manos", c)
            elif bow.detected and bow.pinch and self.prev_bow_open:
                self._start_draw("una mano", c)
        elif self.draw_mode == "dos manos":
            if not two_hands:
                # Mano perdida: la tensión se congela y solo se cancela si no
                # vuelve en LOSS_GRACE segundos. Nunca se dispara sin verla.
                self.missing_time += dt
                if self.missing_time > LOSS_GRACE:
                    self._cancel_draw()
            elif self._released(draw, c.new_sample):
                self._release()
            elif draw.pinch:
                self.release_frames = 0
                # Tensión = cuánto se ha alejado la mano de la cuerda hacia
                # atrás (proyección sobre la dirección de tiro), normalizada
                # por el tamaño de la palma => no depende de la distancia a
                # la cámara.
                pull = (bow.cam - draw.cam).dot(self.bow.aim) - self.pull_start
                lateral = pull / (LATERAL_FULL * bow.palm)
                # Tensión en profundidad: al llevar la mano hacia atrás (lejos
                # de la cámara) su palma se ve más pequeña que al coger la cuerda.
                depth = (1 - draw.palm / self.draw_palm_start) / DEPTH_FULL
                self.draw_amount = clamp(max(lateral, depth), 0, 1)
        else:
            if draw.detected:
                self._cancel_draw()          # aparece la segunda mano: cambio de modo
            elif not bow.detected:
                self.missing_time += dt      # mano perdida: igual que a dos manos
                if self.missing_time > LOSS_GRACE:
                    self._cancel_draw()
            elif self._released(bow, c.new_sample):
                self._release()
            elif bow.pinch:
                self.release_frames = 0
                self.draw_amount = min(1.0, self.draw_amount + dt / 1.2)
        if bow.detected and (draw.detected or self.draw_mode != "dos manos"):
            self.missing_time = 0.0
        if self.drawing:
            self.draw_history = [(t, a) for t, a in self.draw_history
                                 if self.game_time - t <= RELEASE_LOOKBACK]
            self.draw_history.append((self.game_time, self.draw_amount))
        else:
            self.draw_history = []
        self.prev_bow_open = bow.detected and not bow.pinch
        self.prev_draw_open = draw.detected and not draw.pinch

    # ---------------- Bucle de simulación ----------------
    def _check_restart(self, c, dt):
        """En la pantalla final, mantener la pinza RESTART_HOLD segundos con
        cualquier mano reinicia la partida sin usar el teclado."""
        pinching = (c.bow.detected and c.bow.pinch) or (c.draw.detected and c.draw.pinch)
        if not pinching:
            # Solo cuenta una pinza hecha en esta pantalla, no una que ya venía
            # cerrada de la partida
            self.restart_armed = True
            self.restart_hold = 0.0
        elif self.restart_armed:
            self.restart_hold += dt
        if self.restart_hold >= RESTART_HOLD:
            self.reset()   # deja prev_*_open en False: hay que abrir antes de tensar
            return True
        return False

    def update(self, c, dt):
        """dt = tiempo real transcurrido desde el frame anterior."""
        c.lock_roles = self.drawing   # el seguimiento no cambia los roles al tensar
        if self.game_over and self._check_restart(c, dt):
            return
        now = time.time()
        # Cámara lenta tras una diana: la simulación avanza sim_dt (< dt)
        sim_dt = dt * (0.3 if self.slowmo > 0 else 1.0)
        self.slowmo = max(0, self.slowmo - dt)
        self.game_time += sim_dt

        # Los cuerpos cinemáticos reciben la velocidad para llegar a su
        # objetivo en sim_dt, que es lo que avanzará la simulación.
        if c.bow.detected:
            angle = clamp(c.bow.angle, *AIM_LIMITS)
            self.bow.follow(c.bow.pos, angle, sim_dt)
        else:
            self.bow.control.velocity = (0, 0)
            self.bow.control.angular_velocity = 0
        self._update_drawing(c, dt)

        # Nivel 2+: la diana sube y baja (con el tiempo de juego)
        if self.level >= 2:
            target_y = self.board.base.y + 110 * math.sin(self.game_time * 0.8)
            self.board.body.velocity = (0, (target_y - self.board.body.position.y) / sim_dt)

        # Globos
        if now > self.next_balloon and len(self.balloons) < 5 and not self.game_over:
            golden = random.random() < (0.08 + 0.07 * (self.level - 1))
            self.balloons.append(Balloon(self.space, random.uniform(480, 950), golden))
            self.next_balloon = now + random.uniform(1.8, 3.5)

        # Subpasos de como mucho 1/240 s, sea cual sea el FPS
        steps = max(4, math.ceil(sim_dt * 240))
        for _ in range(steps):
            for a in self.arrows:
                if a.flying:
                    a.apply_aerodynamics(sim_dt / steps, self.wind)
            for b in self.balloons:
                b.body.apply_force_at_local_point((self.wind * 0.3 * b.body.mass, 0))
            self.space.step(sim_dt / steps)
            # Cambios en el espacio FUERA de los callbacks de colisión
            for arrow, body, p in self.to_stick:
                self._stick(arrow, body, p)
            self.to_stick.clear()
            for b in self.to_pop:
                self._burst(b.body.position, b.color, 25)
                self.space.remove(b.body, b.shape)
                self.balloons.remove(b)
            self.to_pop.clear()

        # Una flecha que rebotó y casi no se mueve deja de contar como en vuelo
        for a in self.arrows:
            if a.flying:
                a.slow_time = a.slow_time + dt if a.body.velocity.length < 40 else 0.0
                if a.slow_time > 0.8:
                    a.flying = False
                    self.popups.append(["Fallo", Vec2d(*a.body.position) + (0, -30), 1.0, (200, 200, 200)])

        # Limpieza: flechas fuera de pantalla y globos que se escapan
        for a in self.arrows[:]:
            p = a.body.position
            if a.flying and (p.x > W + 100 or p.x < -100 or p.y > H + 100):
                self.space.remove(a.body, a.shape)
                self.arrows.remove(a)
                self.popups.append(["Fallo", Vec2d(clamp(p.x, 60, W - 60), clamp(p.y, 60, H - 60)), 1.0, (200, 200, 200)])
        for b in self.balloons[:]:
            if b.body.position.y < -60:
                self.space.remove(b.body, b.shape)
                self.balloons.remove(b)

        # Fin de partida
        if self.arrows_left == 0 and not any(a.flying for a in self.arrows):
            self.end_timer += dt
            if self.end_timer > 1.5:
                self.game_over = True

        # Efectos
        for p in self.popups:
            p[1] += (0, -35 * dt)
            p[2] -= dt
        self.popups = [p for p in self.popups if p[2] > 0]
        for p in self.particles:
            p[1] += (0, 500 * dt)
            p[0] += p[1] * dt
            p[2] -= dt * 1.3
        self.particles = [p for p in self.particles if p[2] > 0]

    def trajectory_preview(self, seconds=0.35):
        """Trayectoria prevista de la PUNTA de la flecha. Parte del mismo
        punto que el disparo real (arrow_launch). Es una aproximación: solo
        gravedad + viento, sin la aerodinámica."""
        center, v = self.arrow_launch(self.draw_amount)
        p = center + self.bow.aim * 45
        pts = []
        dt = 1 / 60
        for _ in range(int(seconds / dt)):
            v += Vec2d(self.wind, 900) * dt
            p += v * dt
            pts.append(p)
        return pts


# ---------------------------------------------------------------------------
# 4. RENDERIZADO (pygame)
# ---------------------------------------------------------------------------
class Renderer:
    def __init__(self, screen):
        self.screen = screen
        self.font = pygame.font.SysFont("arial", 22, bold=True)
        self.small = pygame.font.SysFont("arial", 16)
        self.big = pygame.font.SysFont("arial", 60, bold=True)
        self.bg = self._background()
        self.debug = False

    def _background(self):
        s = pygame.Surface((W, H))
        top, bottom = (110, 170, 230), (200, 225, 245)
        for y in range(H):
            t = y / H
            pygame.draw.line(s, [int(top[i] * (1 - t) + bottom[i] * t) for i in range(3)], (0, y), (W, y))
        rnd = random.Random(3)
        for layer, (col, base, amp) in enumerate([((150, 180, 160), GROUND_Y - 120, 60),
                                                   ((110, 160, 110), GROUND_Y - 50, 35)]):
            pts = [(0, H)]
            for x in range(0, W + 50, 50):
                pts.append((x, base - amp * (0.5 + 0.5 * math.sin(x * 0.01 + layer * 2)) - rnd.uniform(0, 12)))
            pts.append((W, H))
            pygame.draw.polygon(s, col, pts)
        pygame.draw.rect(s, (80, 140, 70), (0, GROUND_Y, W, H - GROUND_Y))
        pygame.draw.line(s, (60, 110, 50), (0, GROUND_Y), (W, GROUND_Y), 4)
        return s

    def draw(self, g, c, cam):
        sc = self.screen
        sc.blit(self.bg, (0, 0))
        self._draw_board(g.board)
        self._draw_pendulum(g.pendulum)
        for b in g.balloons:
            self._draw_balloon(b)
        for a in g.arrows:
            self._draw_arrow(a.body)
        self._draw_bow(g)
        if g.drawing:
            pts = g.trajectory_preview(0.35 if g.level < 3 else 0.2)
            for i, p in enumerate(pts):
                if i % 3 == 0:
                    pygame.draw.circle(sc, WHITE, (int(p.x), int(p.y)), 2)
        for pos, vel, life, col in g.particles:
            pygame.draw.circle(sc, col, (int(pos.x), int(pos.y)), max(1, int(4 * life)))
        for text, pos, life, col in g.popups:
            t = self.font.render(text, True, col)
            t.set_alpha(int(255 * min(1, life)))
            sc.blit(t, t.get_rect(center=pos))
        self._draw_hud(g, c)
        if cam is not None:
            r = cam.get_rect(topright=(W - 10, 10))
            sc.blit(cam, r)
            pygame.draw.rect(sc, WHITE, r, 2)
        if g.game_over:
            ov = pygame.Surface((W, H), pygame.SRCALPHA)
            ov.fill((0, 0, 0, 170))
            sc.blit(ov, (0, 0))
            t1 = self.big.render(f"{g.score} puntos", True, GOLD)
            t2 = self.font.render(f"Mantén la PINZA {RESTART_HOLD:.0f} s (o pulsa R) para jugar otra vez",
                                  True, WHITE)
            sc.blit(t1, t1.get_rect(center=(W / 2, H / 2 - 20)))
            sc.blit(t2, t2.get_rect(center=(W / 2, H / 2 + 40)))
            # Barra de progreso del gesto de reinicio
            bar = pygame.Rect(0, 0, 300, 14)
            bar.center = (W / 2, H / 2 + 80)
            pygame.draw.rect(sc, WHITE, bar, 2)
            fill = bar.inflate(-4, -4)
            fill.width = int(fill.width * min(1.0, g.restart_hold / RESTART_HOLD))
            pygame.draw.rect(sc, GOLD, fill)

    def _draw_bow(self, g):
        bow = g.bow
        body = bow.body
        pts = [body.local_to_world(p) for p in Bow.ARC]
        pygame.draw.lines(self.screen, DARK_WOOD, False, pts, 8)
        pygame.draw.lines(self.screen, WOOD, False, pts, 4)
        top, bot = body.local_to_world(Bow.TIP_TOP), body.local_to_world(Bow.TIP_BOTTOM)
        nock_local = Vec2d(Bow.STRING_X - Bow.MAX_PULL * g.draw_amount, 0)
        nock = body.local_to_world(nock_local)
        pygame.draw.lines(self.screen, (240, 240, 230), False, [top, nock, bot], 2)
        if g.drawing or (g.arrows_left > 0 and not g.game_over):
            # Flecha preparada en la cuerda
            tmp = pymunk.Body()
            tmp.position = body.local_to_world(nock_local + (45, 0))
            tmp.angle = body.angle
            self._draw_arrow(tmp)
        if self.debug:
            pygame.draw.circle(self.screen, RED, bow.control.position, 6, 2)

    def _draw_arrow(self, body):
        tail = body.local_to_world((-45, 0))
        pygame.draw.line(self.screen, (120, 80, 40), tail, body.local_to_world((36, 0)), 3)
        head = [body.local_to_world(p) for p in [(48, 0), (34, 6), (34, -6)]]
        pygame.draw.polygon(self.screen, (90, 90, 100), head)
        for side in (1, -1):
            f = [body.local_to_world(p) for p in [(-45, 0), (-30, 0), (-40, 7 * side), (-50, 7 * side)]]
            pygame.draw.polygon(self.screen, RED, f)

    def _draw_board(self, board):
        b = board.body
        x, y = b.position
        # Soporte de madera
        pygame.draw.line(self.screen, DARK_WOOD, (x - 25, GROUND_Y), (x, y), 6)
        pygame.draw.line(self.screen, DARK_WOOD, (x + 25, GROUND_Y), (x, y), 6)
        # Anillos vistos de canto, de fuera hacia dentro
        for half, _, col in reversed(RINGS):
            pygame.draw.rect(self.screen, col, (x - 9, y - half, 18, 2 * half))
        pygame.draw.rect(self.screen, (60, 60, 60), (x - 9, y - Board.HALF_H, 18, 2 * Board.HALF_H), 2)

    def _draw_pendulum(self, pend):
        p = pend.body.position
        pygame.draw.line(self.screen, (90, 70, 50), pend.anchor, p, 2)
        pygame.draw.rect(self.screen, DARK_WOOD, (pend.anchor.x - 40, 15, 80, 10))
        for r, col in [(28, WHITE), (21, BLACK), (14, BLUE), (8, RED), (3, GOLD)]:
            pygame.draw.circle(self.screen, col, (int(p.x), int(p.y)), r)

    def _draw_balloon(self, b):
        p = b.body.position
        b.wobble += 0.05
        string_end = p + (6 * math.sin(b.wobble), 45)
        pygame.draw.line(self.screen, (70, 70, 70), p + (0, b.RADIUS), string_end, 1)
        rect = pygame.Rect(0, 0, b.RADIUS * 2, int(b.RADIUS * 2.3))
        rect.center = (int(p.x), int(p.y))
        pygame.draw.ellipse(self.screen, b.color, rect)
        pygame.draw.circle(self.screen, (255, 255, 255), (int(p.x - 6), int(p.y - 9)), 4)

    def _draw_hud(self, g, c):
        sc = self.screen
        sc.blit(self.font.render(f"Puntos: {g.score}   Nivel: {g.level}", True, BLACK), (16, 12))
        # Flechas restantes
        for i in range(g.arrows_left):
            x = 18 + i * 12
            pygame.draw.line(sc, (120, 80, 40), (x, 48), (x, 78), 2)
            pygame.draw.polygon(sc, (90, 90, 100), [(x, 44), (x - 4, 52), (x + 4, 52)])
        # Viento
        cx = W / 2
        sc.blit(self.small.render("Viento", True, BLACK), (cx - 24, 10))
        L = g.wind * 0.6
        pygame.draw.line(sc, BLUE, (cx, 40), (cx + L, 40), 5)
        if abs(L) > 4:
            d = 1 if L > 0 else -1
            pygame.draw.polygon(sc, BLUE, [(cx + L + 10 * d, 40), (cx + L, 33), (cx + L, 47)])
        # Barra de potencia
        if g.drawing:
            bx, by = g.bow.body.position + (-60, 85)
            pygame.draw.rect(sc, BLACK, (bx, by, 120, 12), 2)
            col = GREEN if g.draw_amount < 0.7 else GOLD if g.draw_amount < 0.95 else RED
            pygame.draw.rect(sc, col, (bx + 2, by + 2, int(116 * g.draw_amount), 8))
        # Estado de las manos
        if c.error:
            msg, col = f"Problema de cámara: {c.error}", RED
        elif not c.bow.detected:
            msg, col = "Mano no detectada", RED
        elif c.draw.detected:
            msg, col = "Dos manos: coge la cuerda con una PINZA, tira hacia atrás y suelta", WHITE
        else:
            msg, col = "Una mano: mantén la PINZA para cargar y suelta para disparar", WHITE
        t = self.small.render(msg, True, WHITE if col != RED else (255, 200, 200))
        sc.blit(t, t.get_rect(center=(W / 2, GROUND_Y + 20)))
        if self.debug:
            s = (f"ángulo mano: {math.degrees(c.bow.angle):.0f}º  ángulo arco: "
                 f"{math.degrees(g.bow.body.angle):.0f}º  tensión: {g.draw_amount:.2f}  "
                 f"viento: {g.wind:.0f}  cuerpos: {len(g.space.bodies)}")
            sc.blit(self.small.render(s, True, BLACK), (16, 90))


# ---------------------------------------------------------------------------
# 5. BUCLE PRINCIPAL
# ---------------------------------------------------------------------------
def main():
    use_mouse = "--mouse" in sys.argv
    pygame.init()
    # Pantalla completa escalada (SCALED mantiene la resolución lógica W x H);
    # F11 alterna con ventana y --ventana arranca en ventana
    flags = pygame.SCALED | (0 if "--ventana" in sys.argv else pygame.FULLSCREEN)
    screen = pygame.display.set_mode((W, H), flags)
    pygame.display.set_caption("Arquero - SIPC P3")
    clock = pygame.time.Clock()
    tracker = None
    try:
        tracker = MouseTracker() if use_mouse else HandTracker(0)
        game = Game()
        renderer = Renderer(screen)
        _main_loop(clock, tracker, game, renderer, use_mouse)
    finally:
        # Liberar siempre cámara y MediaPipe, aunque haya una excepción
        if tracker is not None:
            tracker.close()
        pygame.quit()


def _main_loop(clock, tracker, game, renderer, use_mouse):
    running = True
    dt = 1.0 / FPS
    while running:
        for e in pygame.event.get():
            if e.type == pygame.QUIT:
                running = False
            elif e.type == pygame.KEYDOWN:
                if e.key == pygame.K_ESCAPE:
                    running = False
                elif e.key == pygame.K_r:
                    game.reset()
                elif e.key == pygame.K_d:
                    renderer.debug = not renderer.debug
                elif e.key == pygame.K_F11:
                    pygame.display.toggle_fullscreen()
            if use_mouse:
                tracker.handle_event(e)
        controls = tracker.update()
        game.update(controls, dt)
        renderer.draw(game, controls, tracker.camera_surface((240, 180)))
        pygame.display.flip()
        # Tiempo REAL del frame: si la cámara baja de FPS la física no se
        # ralentiza (límite de 1/15 s para no dar saltos enormes).
        dt = min(clock.tick(FPS) / 1000, 1 / 15) or 1.0 / FPS


if __name__ == "__main__":
    main()
