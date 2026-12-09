"""Tilt Park — height for speed, hand rotation for steering.

Run:
    python juego_aparcar.py
    python juego_aparcar.py --no-camera
    python juego_aparcar.py --camera 1

Dependencies (Python 3.10+):
    python -m pip install -r requirements.txt
    (pygame, pymunk >= 7, mediapipe >= 0.10.21, opencv-python)

Hand tracking uses the MediaPipe Tasks HandLandmarker. The model file
hand_landmarker.task is downloaded next to this script the first time.
"""

import argparse
import json
import math
from dataclasses import dataclass
from pathlib import Path
from threading import Event, Lock, Thread
from time import monotonic
from urllib.request import urlretrieve

import pygame as pg
import pymunk as pm


# ---------- Camera controls ----------

# Vertical distances are fractions of the camera image height.
# Raising the speed hand about 5% of the image height starts moving the car.
SPEED_DEAD = 0.05
SPEED_FULL = 0.22

# Steering angles are measured from your calibrated resting pose.
# La muñeca se inclina mucho menos hacia fuera (con la mano derecha, los
# dedos hacia la derecha: unos 10º) que hacia dentro (50º o más), así que el
# volante llega al tope antes hacia fuera.
STEER_DEAD = 3.0
STEER_FULL_OUT = 12.0
STEER_FULL_IN = 25.0

MODEL_PATH = Path(__file__).with_name("hand_landmarker.task")
LEVELS_PATH = Path(__file__).with_name("levels.json")
MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/hand_landmarker/"
    "hand_landmarker/float16/1/hand_landmarker.task"
)

CALIBRATION_TIME = 0.65
SMOOTH_TIME = 0.075
MAX_FRAME_AGE = 0.40
ROLE_MEMORY = 1.5    # s: una mano que reaparece antes conserva su rol por cercanía
ROLE_NEAR = 0.2      # fracción de la imagen: "cerca" de la última posición de un rol
LOSS_GRACE = 0.35    # s: un corte más breve conserva el último valor del mando
PINCH_CLOSE, PINCH_OPEN = 0.35, 0.55   # pinza: se cierra por debajo, se abre por encima
PINCH_HOLD = 0.8     # s de pinza mantenida para el gesto (siguiente nivel / cambiar manos)
PINCH_RELEASE = 0.25  # s abierta para que la pinza cuente como soltada


# ---------- Game settings ----------

WIDTH, HEIGHT = 1080, 700
LOT = pg.Rect(24, 108, 732, 554)
PREVIEW = pg.Rect(795, 153, 240, 180)
SWAP_BUTTON = pg.Rect(790, 558, 250, 36)
STEP = 1 / 120

CAR_LENGTH, CAR_WIDTH = 62, 30
CONE_RADIUS = 7

# Collision types
CAR, SOLID, CONE = 1, 2, 3
BAY_LENGTH, BAY_WIDTH = 94, 48
TURN_RADIUS = 55       # px: radio de giro con el volante al tope
TURN_MIN_SPEED = 45    # px/s: velocidad mínima que cuenta para girar al acelerar
TURN_MIN_RADIUS = 30   # px: nunca gira más cerrado que esto
FORWARD_SPEED = 125
REVERSE_SPEED = 85

BG = "#111a20"
PANEL = "#1a292f"
ASPHALT = "#26363c"
GRID = "#304249"
WHITE = "#edf4eb"
MUTED = "#a3b4b6"
MINT = "#a9f6a0"
GOLD = "#ffd081"

def load_levels():
    try:
        with LEVELS_PATH.open(encoding="utf-8") as levels_file:
            levels = json.load(levels_file)
    except OSError as error:
        raise RuntimeError(f"Unable to load parking levels from {LEVELS_PATH}: {error}") from error
    except json.JSONDecodeError as error:
        raise ValueError(
            f"Invalid parking levels JSON in {LEVELS_PATH} at line {error.lineno}: {error.msg}"
        ) from error

    if not isinstance(levels, list) or not levels:
        raise ValueError(f"Parking levels in {LEVELS_PATH} must be a non-empty JSON array.")

    def valid_coordinates(value, size):
        return (
            isinstance(value, list)
            and len(value) == size
            and all(type(item) in (int, float) and math.isfinite(item) for item in value)
        )

    for index, level in enumerate(levels, start=1):
        if not isinstance(level, dict):
            raise ValueError(f"Level {index} in {LEVELS_PATH} must be a JSON object.")
        if not isinstance(level.get("name"), str) or not level["name"]:
            raise ValueError(f"Level {index} in {LEVELS_PATH} must have a non-empty name.")
        for field in ("spawn", "bay"):
            if not valid_coordinates(level.get(field), 3):
                raise ValueError(f"Level {index} field '{field}' must contain 3 finite numbers.")
        for field, size in (("obstacles", 3), ("cones", 2)):
            positions = level.get(field, [] if field == "cones" else None)
            if not isinstance(positions, list):
                raise ValueError(f"Level {index} field '{field}' must be an array.")
            if any(not valid_coordinates(position, size) for position in positions):
                raise ValueError(
                    f"Level {index} entries in '{field}' must contain {size} finite numbers."
                )

    return tuple(levels)


LEVELS = load_levels()


def wrap_degrees(angle):
    return (angle + 180) % 360 - 180


def proportional(value, dead, full):
    """Gentle response near neutral, full response at the outer threshold."""
    amount = (abs(value) - dead) / (full - dead)
    amount = max(0.0, min(1.0, amount))
    return math.copysign(amount ** 1.25, value)


@dataclass(frozen=True)
class Palm:
    x: float
    y: float
    angle: float
    wrist: tuple
    knuckles: tuple
    pinch: float = 1.0   # distancia pulgar-índice / tamaño de la palma



@dataclass(frozen=True)
class Frame:
    status: str
    palms: tuple = ()
    image: bytes | None = None
    stamp: float = 0.0


def read_palm(points, world, width, height):
    """points: the 21 normalized landmarks of one hand (MediaPipe Tasks);
    world: the same points in 3D (metres), used for the pinch."""
    wrist = (points[0].x, points[0].y)
    knuckles = (
        sum(points[i].x for i in (5, 9, 13, 17)) / 4,
        sum(points[i].y for i in (5, 9, 13, 17)) / 4,
    )

    # Pixel coordinates preserve the actual angle on a nonsquare image.
    dx = (knuckles[0] - wrist[0]) * width
    dy = (knuckles[1] - wrist[1]) * height
    if math.hypot(dx, dy) < 14:
        return None

    return Palm(
        x=(wrist[0] + knuckles[0]) / 2,
        y=(wrist[1] + knuckles[1]) / 2,
        angle=math.degrees(math.atan2(dx, -dy)),
        wrist=wrist,
        knuckles=knuckles,
        pinch=pinch_ratio(points, world, width, height),
    )


def pinch_ratio(points, world, width, height):
    """Distancia pulgar-índice relativa a la palma (muñeca-nudillo del
    corazón), en 3D: no cambia al girar la mano, así que girar el volante no
    se confunde con una pinza (en la imagen, los dedos se acercan al girar)."""
    def dist3(i, j):
        a, b = world[i], world[j]
        return math.dist((a.x, a.y, a.z), (b.x, b.y, b.z))

    return dist3(4, 8) / max(dist3(0, 9), 1e-6)


class HandCamera:
    """Cámara y MediaPipe en hilos aparte. Un hilo solo lee la cámara y
    guarda el último fotograma; el otro pasa a MediaPipe siempre el más
    reciente. Si se leyera y detectara en el mismo hilo, la cámara (30 FPS)
    acumularía fotogramas en su cola mientras se detecta y cada lectura
    devolvería uno viejo: el coche respondería tarde a las manos."""

    def __init__(self, index):
        self.stop = Event()
        self.frame = Frame("Opening camera...")
        self.raw = None            # (fotograma, instante) más reciente de la cámara
        self.raw_lock = Lock()
        self.reader = None
        self.worker = Thread(target=self.track, args=(index,), daemon=True)
        self.worker.start()

    def read_camera(self, camera):
        """Hilo de la cámara: guarda siempre el último fotograma."""
        while not self.stop.is_set():
            try:
                ok, raw = camera.read()
            except Exception:
                ok, raw = False, None
            with self.raw_lock:
                self.raw = (raw, monotonic()) if ok else None
            if not ok:
                return     # el hilo de detección muestra el error

    def track(self, index):
        """Hilo de MediaPipe: abre la cámara y el modelo y detecta las manos
        en el fotograma más reciente."""
        camera = None
        try:
            import cv2
            import mediapipe as mp

            if not MODEL_PATH.exists():
                self.frame = Frame("Downloading hand model...")
                partial = MODEL_PATH.with_suffix(".download")
                urlretrieve(MODEL_URL, partial)
                partial.replace(MODEL_PATH)

            camera = cv2.VideoCapture(index)
            if not camera.isOpened():
                self.frame = Frame("ERROR: camera unavailable / use keys")
                return

            camera.set(cv2.CAP_PROP_FRAME_WIDTH, 480)
            camera.set(cv2.CAP_PROP_FRAME_HEIGHT, 360)

            vision = mp.tasks.vision
            options = vision.HandLandmarkerOptions(
                base_options=mp.tasks.BaseOptions(model_asset_path=str(MODEL_PATH)),
                running_mode=vision.RunningMode.VIDEO,
                num_hands=2,
                min_hand_detection_confidence=0.6,
                min_hand_presence_confidence=0.6,
                min_tracking_confidence=0.6,
            )
            self.reader = Thread(target=self.read_camera, args=(camera,), daemon=True)
            self.reader.start()
            last_ms = -1
            last_stamp = None
            with vision.HandLandmarker.create_from_options(options) as landmarker:
                while not self.stop.is_set():
                    with self.raw_lock:
                        latest = self.raw
                    if latest is None or latest[1] == last_stamp:
                        if not self.reader.is_alive():
                            # Cámara desconectada. Se avisa aquí, después de
                            # la última detección, para que no lo tape.
                            if not self.stop.is_set():
                                self.frame = Frame("ERROR: camera disconnected / use keys")
                            return
                        self.stop.wait(0.003)   # aún no hay fotograma nuevo
                        continue
                    raw, stamp = latest
                    last_stamp = stamp

                    rgb = cv2.cvtColor(cv2.flip(raw, 1), cv2.COLOR_BGR2RGB)
                    height, width = rgb.shape[:2]
                    # VIDEO mode needs strictly increasing timestamps (ms).
                    last_ms = max(last_ms + 1, int(stamp * 1000))
                    image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
                    result = landmarker.detect_for_video(image, last_ms)

                    palms = []
                    for hand, world in zip(result.hand_landmarks, result.hand_world_landmarks):
                        palm = read_palm(hand, world, width, height)
                        if palm is not None:
                            palms.append(palm)

                    # Ordenadas de izquierda a derecha en la vista en espejo;
                    # los roles los decide Controls con memoria.
                    palms.sort(key=lambda palm: palm.x)
                    image = cv2.resize(rgb, PREVIEW.size).tobytes()
                    self.frame = Frame("Tracking", tuple(palms), image, stamp)

        except Exception as error:
            # Never fall back to the keyboard silently: show why on screen.
            print(f"Hand tracking error: {error!r}")
            self.frame = Frame(f"ERROR: {type(error).__name__} / use keys")
        finally:
            self.stop.set()
            if camera is not None:
                # Con el hilo lector colgado en read(), liberar la cámara
                # puede colgar el proceso: se deja al sistema al salir.
                if self.reader is not None:
                    self.reader.join(timeout=2.0)
                if self.reader is None or not self.reader.is_alive():
                    camera.release()

    def close(self):
        self.stop.set()
        self.worker.join(timeout=3.0)


class Controls:
    """Convierte las palmas en mandos del coche: drive (altura de la mano de
    velocidad) y steer (ángulo de la mano del volante), entre -1 y 1.

    Cada rol tiene memoria: la mano que estaba más cerca de la última
    posición de un rol se queda con él, aunque cruce el centro de la imagen.
    Al principio (o tras perder las dos manos), la de la izquierda es la
    velocidad y la de la derecha el volante, salvo que se intercambien."""

    def __init__(self):
        self.speed_left = True
        self.pinching = False
        self.pinch_time = 0.0       # tiempo con la pinza mantenida (cualquier mano)
        self.pinch_used = False     # el gesto ya se usó: hay que soltar la pinza
        self.open_time = 0.0        # tiempo seguido con la pinza abierta
        self.reset()

    def pinch_gesture(self):
        """True una sola vez cuando la pinza lleva PINCH_HOLD segundos."""
        if self.pinching and not self.pinch_used and self.pinch_time >= PINCH_HOLD:
            self.pinch_used = True
            return True
        return False

    def _update_pinch(self, palms, dt):
        """Pinza con histéresis de cualquiera de las manos visibles. Cuenta
        como soltada solo tras PINCH_RELEASE segundos abierta (o sin verse):
        un fotograma suelto no reinicia el gesto ni permite repetirlo."""
        closest = min((palm.pinch for palm in palms), default=1.0)
        self.pinching = closest < (PINCH_OPEN if self.pinching else PINCH_CLOSE)
        if self.pinching:
            self.pinch_time += dt
            self.open_time = 0.0
        else:
            self.open_time += dt
            if self.open_time >= PINCH_RELEASE:
                self.pinch_time = 0.0
                self.pinch_used = False

    def block_pinch(self):
        """El gesto no está permitido ahora (conduciendo): una pinza que ya
        estaba hecha no cuenta; hay que soltarla y volver a hacerla."""
        if self.pinch_time > 0:
            self.pinch_used = True

    def reset(self):
        self.neutral_y = None
        self.neutral_angle = None
        self.last_frame = None
        self.samples = []
        self.speed_palm = None      # palmas asignadas en el último fotograma
        self.steer_palm = None
        self.speed_seen = -1e9      # última vez que se vio cada rol
        self.steer_seen = -1e9
        self.lose_tracking()
        self.status = "Hold both palms still"

    def lose_tracking(self):
        """Frena y centra el volante. La mano de velocidad tendrá que pasar
        por la banda de freno antes de volver a mover el coche."""
        self.steer = 0.0
        self.drive = 0.0
        self.filtered_y = None
        self.filtered_angle = None
        self.armed = False

    def swap(self):
        self.speed_left = not self.speed_left
        self.reset()

    def _assign(self, palms, stamp):
        """Devuelve (palma de velocidad, palma del volante); cualquiera puede
        ser None si no se ve."""
        # Hasta calibrar (con las dos manos a la vista) los roles van por el
        # lado de la imagen, sin memoria: si no, la primera mano en aparecer
        # se quedaría con un rol aunque fuera la del otro lado.
        calibrated = self.neutral_y is not None
        speed_known = calibrated and stamp - self.speed_seen < ROLE_MEMORY
        steer_known = calibrated and stamp - self.steer_seen < ROLE_MEMORY

        def dist(palm, other):
            return math.hypot(palm.x - other.x, palm.y - other.y)

        if len(palms) >= 2:
            a, b = palms[0], palms[-1]
            if speed_known and steer_known:
                same = dist(a, self.speed_palm) + dist(b, self.steer_palm)
                swap = dist(b, self.speed_palm) + dist(a, self.steer_palm)
                return (b, a) if swap < same else (a, b)
            if speed_known:
                return (a, b) if dist(a, self.speed_palm) <= dist(b, self.speed_palm) else (b, a)
            if steer_known:
                return (b, a) if dist(a, self.steer_palm) <= dist(b, self.steer_palm) else (a, b)
            return (a, b) if self.speed_left else (b, a)
        if len(palms) == 1:
            palm = palms[0]
            if speed_known and steer_known:
                if dist(palm, self.speed_palm) <= dist(palm, self.steer_palm):
                    return palm, None
                return None, palm
            # Un solo rol recordado: la mano solo lo hereda si está cerca de
            # donde se vio; si no, es la otra mano.
            if speed_known:
                return (palm, None) if dist(palm, self.speed_palm) < ROLE_NEAR else (None, palm)
            if steer_known:
                return (None, palm) if dist(palm, self.steer_palm) < ROLE_NEAR else (palm, None)
            # Sin memoria: decide el lado de la imagen
            return (palm, None) if (palm.x < 0.5) == self.speed_left else (None, palm)
        return None, None

    def update(self, frame, now):
        if not frame.image or now - frame.stamp > MAX_FRAME_AGE:
            self.lose_tracking()
            self.last_frame = None
            self.status = frame.status if not frame.image else "Waiting for camera"
            return

        # A camera frame should contribute only once to smoothing/calibration.
        if self.last_frame == frame.stamp:
            return
        previous = self.last_frame
        self.last_frame = frame.stamp
        stamp = frame.stamp

        self._update_pinch(frame.palms, stamp - previous if previous is not None else 0.0)
        speed_hand, steer_hand = self._assign(frame.palms, stamp)
        if speed_hand is not None:
            self.speed_palm, self.speed_seen = speed_hand, stamp
        if steer_hand is not None:
            self.steer_palm, self.steer_seen = steer_hand, stamp

        if self.neutral_y is None:
            self._calibrate(speed_hand, steer_hand, stamp)
            return

        dt = stamp - previous if previous is not None else 0.0
        alpha = 1 - math.exp(-dt / SMOOTH_TIME) if dt > 0 else 1.0

        # Mano de velocidad. Un corte breve conserva el último valor; uno
        # largo frena y obliga a pasar por la banda de freno para rearrancar.
        if speed_hand is not None:
            signed_height = self.neutral_y - speed_hand.y   # y de pantalla crece hacia abajo
            if self.filtered_y is None:
                self.filtered_y = signed_height
            else:
                self.filtered_y += alpha * (signed_height - self.filtered_y)
            if not self.armed and abs(self.filtered_y) <= SPEED_DEAD:
                self.armed = True
            self.drive = proportional(self.filtered_y, SPEED_DEAD, SPEED_FULL) if self.armed else 0.0
        elif stamp - self.speed_seen > LOSS_GRACE:
            self.drive = 0.0
            self.filtered_y = None
            self.armed = False

        # Volante: responde en cuanto vuelve a verse; un corte largo lo centra.
        if steer_hand is not None:
            signed_angle = wrap_degrees(steer_hand.angle - self.neutral_angle)
            if self.filtered_angle is None:
                self.filtered_angle = signed_angle
            else:
                difference = wrap_degrees(signed_angle - self.filtered_angle)
                self.filtered_angle = wrap_degrees(self.filtered_angle + alpha * difference)
            # Hacia fuera = alejándose del centro del cuerpo: a la derecha si
            # el volante es la mano de la derecha (la que está a la derecha
            # de la de velocidad; si no se ve, la de su lado inicial).
            if self.speed_palm is not None and self.steer_palm is not None:
                steer_on_right = self.steer_palm.x > self.speed_palm.x
            else:
                steer_on_right = self.speed_left
            outward = (self.filtered_angle > 0) == steer_on_right
            full = STEER_FULL_OUT if outward else STEER_FULL_IN
            self.steer = proportional(self.filtered_angle, STEER_DEAD, full)
        elif stamp - self.steer_seen > LOSS_GRACE:
            self.steer = 0.0
            self.filtered_angle = None

        if speed_hand is None and stamp - self.speed_seen > LOSS_GRACE:
            self.status = "Show your speed hand"
        elif steer_hand is None and stamp - self.steer_seen > LOSS_GRACE:
            self.status = "Show your steering hand"
        elif not self.armed:
            self.status = "Speed hand to the gold band"
        else:
            self.status = "Forward" if self.drive > 0 else "Reverse" if self.drive < 0 else "Brake"

    def _calibrate(self, speed_hand, steer_hand, stamp):
        """Postura de reposo: las dos palmas quietas un momento."""
        if speed_hand is None or steer_hand is None:
            self.samples.clear()
            self.status = "Show both palms"
            return
        height = speed_hand.y
        angle = steer_hand.angle
        # Leave room to move both up and down from the resting height.
        if not 0.25 <= height <= 0.75:
            self.samples.clear()
            self.status = "Speed hand near mid-height"
            return
        if abs(angle) > 55:
            self.samples.clear()
            self.status = "Steering fingertips upward"
            return
        if self.samples:
            _, first_y, first_angle = self.samples[0]
            if abs(height - first_y) > 0.035 or abs(angle - first_angle) > 6:
                self.samples.clear()
        self.samples.append((stamp, height, angle))
        self.status = "Hold both palms still..."
        if stamp - self.samples[0][0] < CALIBRATION_TIME:
            return
        count = len(self.samples)
        self.neutral_y = sum(s[1] for s in self.samples) / count
        self.neutral_angle = sum(s[2] for s in self.samples) / count
        self.samples.clear()
        self.armed = True    # recién calibrado, la mano está en reposo


def box_points(x, y, length, width, angle):
    center = pm.Vec2d(x, y)
    forward = pm.Vec2d(math.cos(angle), math.sin(angle))
    side = forward.perpendicular()
    return [
        center + forward * a + side * b
        for a, b in (
            (-length / 2, -width / 2),
            (length / 2, -width / 2),
            (length / 2, width / 2),
            (-length / 2, width / 2),
        )
    ]


def pixels(points):
    return [(round(p.x), round(p.y)) for p in points]


class ParkingLot:
    def __init__(self, index):
        self.index = index
        level = LEVELS[index]
        self.name = level["name"]
        spawn = level["spawn"]
        self.bay = level["bay"]
        self.obstacles = level["obstacles"]
        cone_spots = level.get("cones", [])
        self.space = pm.Space()
        self.car = pm.Body(1, pm.moment_for_box(1, (CAR_LENGTH, CAR_WIDTH)))
        self.car.position = spawn[:2]
        self.car.angle = spawn[2]

        shape = pm.Poly.create_box(self.car, (CAR_LENGTH, CAR_WIDTH), radius=1)
        shape.collision_type = CAR
        shape.friction = 0.55
        self.space.add(self.car, shape)

        corners = (LOT.topleft, LOT.topright, LOT.bottomright, LOT.bottomleft)
        for a, b in zip(corners, corners[1:] + corners[:1]):
            wall = pm.Segment(self.space.static_body, a, b, 4)
            wall.collision_type = SOLID
            wall.friction = 0.65
            self.space.add(wall)

        for x, y, angle in self.obstacles:
            parked = pm.Poly(
                self.space.static_body,
                box_points(x, y, CAR_LENGTH, CAR_WIDTH, angle),
                radius=1,
            )
            parked.collision_type = SOLID
            parked.friction = 0.65
            self.space.add(parked)

        # Traffic cones are light DYNAMIC bodies: the car pushes them around.
        # Seen from above there is no gravity, so ground friction is modelled
        # as strong damping in a custom velocity function.
        def ground_friction(body, gravity, damping, dt):
            pm.Body.update_velocity(body, (0, 0), 0.02 ** dt, dt)
            body.angular_velocity *= 0.02 ** dt

        self.cones = []
        for x, y in cone_spots:
            cone = pm.Body(0.25, pm.moment_for_circle(0.25, 0, CONE_RADIUS))
            cone.position = (x, y)
            cone.velocity_func = ground_friction
            cone_shape = pm.Circle(cone, CONE_RADIUS)
            cone_shape.collision_type = CONE
            cone_shape.friction = 0.4
            cone_shape.elasticity = 0.3
            self.space.add(cone, cone_shape)
            self.cones.append(cone)
        self.cones_hit = set()

        self.elapsed = 0.0
        self.bumps = 0
        self.last_bump = -1.0
        self.hold = 0.0
        self.done = False
        self.feedback = "Park in the green bay facing the arrow."
        self.space.on_collision(CAR, SOLID, post_solve=self.impact)
        self.space.on_collision(CAR, CONE, begin=self.hit_cone)

    def impact(self, arbiter, _space, _data):
        if arbiter.total_impulse.length > 7 and self.elapsed - self.last_bump > 0.5:
            self.bumps += 1
            self.last_bump = self.elapsed

    def hit_cone(self, arbiter, _space, _data):
        cone = arbiter.shapes[1].body
        if cone not in self.cones_hit:
            self.cones_hit.add(cone)

    def penalties(self):
        return self.bumps + len(self.cones_hit)

    def step(self, steer, drive):
        if self.done:
            return

        self.elapsed += STEP
        car = self.car
        forward = pm.Vec2d(1, 0).rotated(car.angle)
        speed = car.velocity.dot(forward)
        lateral = car.velocity - forward * speed

        target = drive * (FORWARD_SPEED if drive >= 0 else REVERSE_SPEED)
        response = 4.0 if drive else 13.0
        speed += (target - speed) * min(1.0, response * STEP)
        car.velocity = forward * speed + lateral * (1 - 15 * STEP)
        # El coche gira en proporción a su velocidad (parado no gira). Con el
        # acelerador pisado se cuenta al menos TURN_MIN_SPEED, para que ir
        # despacio no anule el volante.
        # El sentido del giro sale del movimiento real (al cambiar de sentido,
        # el acelerador ya apunta al otro lado antes de que el coche se pare).
        if abs(speed) > 2:
            direction = math.copysign(1, speed)
        else:
            direction = math.copysign(1, drive) if drive else 0
        turning_speed = abs(speed)
        if drive:
            # Sin bajar de TURN_MIN_RADIUS: casi parado no gira sobre sí mismo
            turning_speed = max(turning_speed, min(TURN_MIN_SPEED, abs(speed) * TURN_RADIUS / TURN_MIN_RADIUS))
        car.angular_velocity = steer * direction * turning_speed / TURN_RADIUS
        self.space.step(STEP)

        bx, by, heading = self.bay
        center = pm.Vec2d(bx, by)
        corners = box_points(*car.position, CAR_LENGTH, CAR_WIDTH, car.angle)
        local = [(point - center).rotated(-heading) for point in corners]
        inside = all(abs(p.x) <= BAY_LENGTH / 2 and abs(p.y) <= BAY_WIDTH / 2 for p in local)
        aligned = abs(wrap_degrees(math.degrees(car.angle - heading))) < 13
        stopped = car.velocity.length < 6

        if inside and aligned and stopped:
            self.hold += STEP
            self.feedback = "Hold still..."
            if self.hold >= 0.7:
                self.done = True
                self.feedback = "Parked!"
        else:
            self.hold = 0.0
            if (car.position - center).length > 78:
                self.feedback = "Park in the green bay facing the arrow."
            elif not aligned:
                self.feedback = "Face the direction of the arrow."
            elif not inside:
                self.feedback = "Bring the whole car inside the bay."
            else:
                self.feedback = "Brake and hold still."


def draw_car(screen, x, y, angle, paint, player=False):
    forward = pm.Vec2d(math.cos(angle), math.sin(angle))
    side = forward.perpendicular()
    center = pm.Vec2d(x, y)

    def panel(offset, length, width, color):
        position = center + forward * offset
        pg.draw.polygon(screen, color, pixels(box_points(*position, length, width, angle)))

    pg.draw.polygon(
        screen, "#162128",
        pixels(box_points(x + 3, y + 4, CAR_LENGTH + 2, CAR_WIDTH + 2, angle)),
    )
    panel(0, CAR_LENGTH, CAR_WIDTH, paint)
    panel(-3, 29, 23, "#22363d")
    panel(-1, 13, 20, "#54717a")

    for edge in (-1, 1):
        for end in (-1, 1):
            point = center + forward * (end * 27) + side * (edge * 10)
            pg.draw.circle(
                screen, "#fff1c8" if end == 1 else "#ef917e",
                (round(point.x), round(point.y)), 3,
            )

    if player:
        nose = center + forward * 39
        pg.draw.circle(screen, MINT, (round(nose.x), round(nose.y)), 3)


def draw_meter(screen, x, y, width, value, color):
    center = x + width // 2
    pg.draw.rect(screen, "#101c22", (x, y, width, 9), border_radius=4)
    end = center + round(value * (width // 2 - 3))
    if end != center:
        pg.draw.rect(screen, color, (min(center, end), y, abs(end - center), 9))
    pg.draw.line(screen, WHITE, (center, y - 2), (center, y + 11))


def draw_preview(screen, frame, controls):
    pg.draw.rect(screen, BG, PREVIEW)
    if not frame.image or monotonic() - frame.stamp > MAX_FRAME_AGE:
        return

    preview = pg.image.frombuffer(frame.image, PREVIEW.size, "RGB")
    screen.blit(preview, PREVIEW.topleft)

    def project(x, y):
        return (
            PREVIEW.left + round(x * (PREVIEW.width - 1)),
            PREVIEW.top + round(y * (PREVIEW.height - 1)),
        )

    if controls.neutral_y is not None and controls.speed_palm is not None:
        # Banda de freno alrededor de la mano de velocidad
        x1 = max(0.0, controls.speed_palm.x - 0.15)
        x2 = min(1.0, controls.speed_palm.x + 0.15)
        for offset in (-SPEED_DEAD, SPEED_DEAD):
            y = controls.neutral_y + offset
            pg.draw.line(screen, GOLD, project(x1, y), project(x2, y), 2)

    for palm in frame.palms:
        if palm != controls.speed_palm and palm != controls.steer_palm:
            continue       # mano sin rol asignado en este fotograma
        if palm == controls.speed_palm:
            point = project(palm.x, palm.y)
            pg.draw.circle(screen, BG, point, 7)
            pg.draw.circle(screen, GOLD, point, 5)
        else:
            wrist = project(*palm.wrist)
            knuckles = project(*palm.knuckles)
            if controls.neutral_angle is not None:
                angle = math.radians(controls.neutral_angle)
                neutral_tip = (
                    wrist[0] + round(32 * math.sin(angle)),
                    wrist[1] - round(32 * math.cos(angle)),
                )
                pg.draw.line(screen, WHITE, wrist, neutral_tip, 1)
            pg.draw.line(screen, MINT, wrist, knuckles, 4)
            pg.draw.circle(screen, MINT, knuckles, 5)


def render(screen, fonts, lot, frame, controls, steer, drive, total_bumps, keys_active):
    small, medium, title = fonts

    def text(message, x, y, color=WHITE, font=small):
        screen.blit(font.render(message, True, color), (x, y))

    screen.fill(BG)
    text("TILT PARK", 24, 14, MINT, title)
    text(f"LOT {lot.index + 1} / {len(LEVELS)}    {lot.name}", 27, 73, WHITE, medium)
    text(f"{lot.elapsed:05.1f}s     {lot.bumps} bumps     {len(lot.cones_hit)} cones", 470, 77, MUTED)

    pg.draw.rect(screen, ASPHALT, LOT, border_radius=7)
    for gx in range(LOT.left + 18, LOT.right, 25):
        for gy in range(LOT.top + 18, LOT.bottom, 25):
            pg.draw.circle(screen, GRID, (gx, gy), 1)
    pg.draw.rect(screen, "#566970", LOT, width=4, border_radius=7)

    bx, by, heading = lot.bay
    bay = pixels(box_points(bx, by, BAY_LENGTH, BAY_WIDTH, heading))
    pg.draw.polygon(screen, "#355241", bay)
    pg.draw.polygon(screen, MINT, bay, 2)

    arrow = [
        pm.Vec2d(a, b).rotated(heading) + (bx, by)
        for a, b in ((-15, -2), (5, -2), (5, -8), (17, 0), (5, 8), (5, 2), (-15, 2))
    ]
    pg.draw.polygon(screen, MINT, pixels(arrow))

    for x, y, angle in lot.obstacles:
        pg.draw.polygon(
            screen, "#637278",
            pixels(box_points(x, y, BAY_LENGTH, BAY_WIDTH, angle)), 1,
        )
        draw_car(screen, x, y, angle, "#819aa4")

    for cone in lot.cones:
        x, y = round(cone.position.x), round(cone.position.y)
        hit = cone in lot.cones_hit
        pg.draw.circle(screen, "#162128", (x + 2, y + 3), CONE_RADIUS)
        pg.draw.circle(screen, "#b8613a" if hit else "#ff8c42", (x, y), CONE_RADIUS)
        pg.draw.circle(screen, WHITE, (x, y), 3)

    draw_car(screen, *lot.car.position, lot.car.angle, MINT, player=True)
    text(lot.feedback, 28, 670, MINT if lot.done else MUTED)

    pg.draw.rect(screen, PANEL, (775, 108, 280, 554), border_radius=8)
    text("HAND CONTROLS", 790, 119, MINT, medium)
    draw_preview(screen, frame, controls)
    status = "Keyboard driving" if keys_active else controls.status
    text(status, 792, 343, "#ff8a7a" if status.startswith("ERROR") else WHITE)

    speed_side = "LEFT" if controls.speed_left else "RIGHT"
    steer_side = "RIGHT" if controls.speed_left else "LEFT"
    text(f"{speed_side} HAND  /  SPEED", 792, 384, GOLD)
    text("Up to drive, down to reverse", 792, 408)
    text("Rest in the gold band to brake", 792, 428, MUTED)
    draw_meter(screen, 793, 452, 238, drive, GOLD)

    text(f"{steer_side} HAND  /  STEERING", 792, 479, MINT)
    text("Turn the hand like a wheel (wrist still)", 792, 503)
    draw_meter(screen, 793, 530, 238, steer, MINT)

    hover = SWAP_BUTTON.collidepoint(pg.mouse.get_pos())
    pg.draw.rect(screen, "#385449" if hover else "#2b4039", SWAP_BUTTON, border_radius=6)
    pg.draw.rect(screen, MINT, SWAP_BUTTON, width=1, border_radius=6)
    button_label = small.render("Swap hands   [Tab]", True, WHITE)
    screen.blit(button_label, button_label.get_rect(center=SWAP_BUTTON.center))

    # Progreso del gesto de la pinza
    action = "next lot" if lot.done else "swap hands"
    progress = min(1.0, controls.pinch_time / PINCH_HOLD) if controls.pinching and not controls.pinch_used else 0.0
    text(f"Hold a pinch: {action}", 792, 598, GOLD if progress else MUTED)
    pg.draw.rect(screen, "#2b4039", (965, 600, 70, 10), border_radius=4)
    if progress:
        pg.draw.rect(screen, GOLD, (965, 600, round(70 * progress), 10), border_radius=4)
    text("C recalibrate    R retry    Esc quit", 792, 618, MUTED)
    text("Arrows / WASD     Space brake", 792, 635, MUTED)

    if lot.done:
        shade = pg.Surface(LOT.size, pg.SRCALPHA)
        shade.fill((12, 21, 25, 205))
        screen.blit(shade, LOT.topleft)
        last = lot.index == len(LEVELS) - 1
        text("ALL LOTS CLEARED" if last else "PARKED!", 132, 278, MINT, title)
        text(f"{lot.elapsed:.1f} seconds    {lot.bumps} bumps    {len(lot.cones_hit)} cones",
             137, 348, WHITE, medium)
        if last:
            text(f"{total_bumps + lot.penalties()} penalties across all lots", 137, 389, MUTED)
        text("Enter or hold a pinch to play again" if last else "Enter or hold a pinch for the next lot",
             137, 434, GOLD)


def main():
    parser = argparse.ArgumentParser(description="Hand-controlled parking game")
    parser.add_argument("--camera", type=int, default=0, help="webcam index")
    parser.add_argument("--no-camera", action="store_true", help="keyboard controls only")
    args = parser.parse_args()

    pg.display.init()
    pg.font.init()
    # Pantalla completa escalada; F11 alterna con ventana
    screen = pg.display.set_mode((WIDTH, HEIGHT), pg.SCALED | pg.FULLSCREEN)
    pg.display.set_caption("Tilt Park")
    fonts = tuple(pg.font.Font(None, size) for size in (20, 29, 58))
    clock = pg.time.Clock()

    camera = None if args.no_camera else HandCamera(args.camera)
    keyboard_frame = Frame("Keyboard mode")
    controls = Controls()
    lot = ParkingLot(0)
    total_bumps = 0
    accumulator = 0.0

    try:
        while True:
            accumulator += min(clock.tick(60) / 1000, 0.06)

            for event in pg.event.get():
                if event.type == pg.QUIT:
                    return

                if event.type == pg.MOUSEBUTTONDOWN and event.button == 1:
                    if SWAP_BUTTON.collidepoint(event.pos):
                        controls.swap()

                if event.type == pg.KEYDOWN:
                    if event.key == pg.K_ESCAPE:
                        return
                    if event.key == pg.K_F11:
                        pg.display.toggle_fullscreen()
                    if event.key == pg.K_TAB:
                        controls.swap()
                    if event.key == pg.K_c:
                        controls.reset()
                    if event.key == pg.K_r:
                        lot = ParkingLot(lot.index)
                        # Disarm: the car must not start moving until both
                        # hands return to neutral (calibration is kept).
                        controls.lose_tracking()
                    if event.key == pg.K_RETURN and lot.done:
                        next_index = (lot.index + 1) % len(LEVELS)
                        total_bumps = total_bumps + lot.penalties() if next_index else 0
                        lot = ParkingLot(next_index)
                        controls.lose_tracking()

            frame = camera.frame if camera is not None else keyboard_frame
            controls.update(frame, monotonic())
            keys = pg.key.get_pressed()
            left = keys[pg.K_LEFT] or keys[pg.K_a]
            right = keys[pg.K_RIGHT] or keys[pg.K_d]
            forward = keys[pg.K_UP] or keys[pg.K_w]
            reverse = keys[pg.K_DOWN] or keys[pg.K_s]
            brake = keys[pg.K_SPACE]
            keys_active = any((left, right, forward, reverse, brake))

            # Pinza mantenida: siguiente nivel si está aparcado; si no, con el
            # coche parado y sin usar el teclado, cambiar las manos (y
            # recalibrar). Mientras se conduce, el gesto se bloquea.
            stopped = controls.drive == 0 and lot.car.velocity.length < 6 and not keys_active
            if not (lot.done or stopped):
                controls.block_pinch()
            elif controls.pinch_gesture():
                if lot.done:
                    next_index = (lot.index + 1) % len(LEVELS)
                    total_bumps = total_bumps + lot.penalties() if next_index else 0
                    lot = ParkingLot(next_index)
                    controls.lose_tracking()
                else:
                    controls.swap()

            if keys_active:
                steer = int(right) - int(left)
                drive = 0 if brake else int(forward) - int(reverse)
            else:
                steer, drive = controls.steer, controls.drive

            while accumulator >= STEP:
                lot.step(steer, drive)
                accumulator -= STEP

            render(screen, fonts, lot, frame, controls, steer, drive, total_bumps, keys_active)
            pg.display.flip()

    finally:
        if camera is not None:
            camera.close()
        pg.quit()


if __name__ == "__main__":
    main()