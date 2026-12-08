from dataclasses import dataclass
import math
from pathlib import Path
import random
import threading
import time
from urllib.request import urlretrieve

import cv2
import mediapipe as mp

import pygame
import pymunk
from pymunk.vec2d import Vec2d


WIDTH, HEIGHT = 800, 800
GRAVITY = 9.81           # m/s², en el plano vertical del vuelo
# Cámara (los ojos del arquero) y perspectiva
FOCAL = 700              # px que mide 1 m visto a 1 m de distancia
HORIZON_Y = 235          # fila de la pantalla donde está el horizonte
EYE_HEIGHT = 1.6         # m
NEAR_Z = 0.3             # m: nada se dibuja más cerca
HUD_HEIGHT = 130         # px: franja del marcador, arriba

MODEL_PATH = Path(__file__).with_name("hand_landmarker.task")
MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/hand_landmarker/"
    "hand_landmarker/float16/1/hand_landmarker.task"
)
CAMERA_INDEX = 0
PINCH_CLOSE = 0.30
PINCH_OPEN = 0.48
RELEASE_DELTA = 0.18    # soltar = abrir la pinza esto por encima de su punto más cerrado
RELEASE_FLOOR = 0.40    # ...pero nunca por debajo de esto (con la mano lejos la medida es ruidosa)
RELEASE_SAMPLES = 2     # resultados seguidos con la pinza abierta para disparar
RELEASE_LOOKBACK = 0.4  # s: la flecha sale con la potencia máxima de este último tramo
MIN_SHOT_CHARGE = 0.10  # soltar con menos potencia no dispara: cancela
MAX_SAMPLE_AGE = 0.4    # s: si MediaPipe no da resultados en este tiempo, no hay mano
FULL_DRAW_SHRINK = 0.38  # la palma de la cuerda se ve un 38 % más pequeña = potencia máxima
AIM_SMOOTHING = 0.05    # s: la mira se desliza hacia la mano en cada fotograma (60 FPS)
LOSS_GRACE = 0.35       # s: una mano perdida menos que esto no cancela la tensión
AIM_GAIN = 2.6          # pantalla recorrida por la mira / imagen recorrida por la mano
ROLE_MEMORY = 1.5       # s: un rol visto hace menos conserva su mano por cercanía
ROLE_SWAP_TIME = 0.4    # s que la cuerda debe estar más adelantada para pasar a ser el arco
ROLE_DEPTH_MARGIN = 1.15  # el arco es la mano un 15 % más grande (más cerca de la cámara)

# Tipos de colisión de Pymunk
ARROW_COLLISION = 1
TARGET_COLLISION = 2
BALLOON_COLLISION = 3
GROUND_COLLISION = 4
ARROW_GROUP = 1  # Arrows never collide with each other
# Los objetivos y el suelo solo chocan con las flechas, nunca entre sí.
ARROW_CATEGORY = 0b01
OBJECT_CATEGORY = 0b10
ARROW_FILTER = pymunk.ShapeFilter(group=ARROW_GROUP, categories=ARROW_CATEGORY, mask=OBJECT_CATEGORY)
OBJECT_FILTER = pymunk.ShapeFilter(categories=OBJECT_CATEGORY, mask=ARROW_CATEGORY)
# Ganancia visual: con la masa real de la flecha el péndulo apenas se movería
# (valor de juego, no un impulso medido).
PENDULUM_IMPULSE_GAIN = 4

CREAM = (245, 239, 219)
GOLD = (255, 195, 76)
DARK = (26, 44, 48)

GRIP = (535, 699)
ARROW_START_Z = 0.8      # m: la flecha sale del arco, delante de los ojos
ARROW_LENGTH = 0.75      # m
ARROW_MASS = 0.03        # kg
MIN_SPEED, MAX_SPEED = 14.0, 38.0   # m/s según la potencia
FIXED_TARGET = (0.0, 1.3, 10.0)     # lateral, altura y distancia (m) del centro de la diana fija
TARGET_RADIUS = 0.6      # m
MAX_DISTANCE = 60.0      # m: más lejos, la flecha se da por perdida
CANT_SPEED = 2.5         # m/s laterales con el arco inclinado 90º
CANT_DEADZONE = math.radians(12)    # inclinaciones menores no cuentan
# Filtro One Euro (mira e inclinación): corte mínimo en Hz con la mano quieta
# y cuánto sube el corte con la velocidad (menos retraso al moverla rápido)
AIM_MIN_CUTOFF, AIM_BETA = 1.0, 0.015    # mira, en px de pantalla
ROLL_MIN_CUTOFF, ROLL_BETA = 0.6, 0.3    # inclinación, en radianes
SLIDER_SCORE = 20        # The sliding target joins the range at this score
MAX_STUCK_ARROWS = 10


def project(x, y, z):
    """Perspectiva: punto 3D (lateral, altura, distancia en m) -> pantalla (px)."""
    z = max(z, NEAR_Z)
    return pygame.Vector2(WIDTH / 2 + FOCAL * x / z, HORIZON_Y - FOCAL * (y - EYE_HEIGHT) / z)


def unproject(screen_point, z):
    """Punto 3D a la distancia z que se ve en screen_point."""
    return ((screen_point[0] - WIDTH / 2) * z / FOCAL,
            EYE_HEIGHT - (screen_point[1] - HORIZON_Y) * z / FOCAL,
            z)


# En reposo, la mira apunta al centro de la diana fija.
REST_AIM = tuple(project(*FIXED_TARGET))


# ---------------------------------------------------------------------------
# Mundo físico. El campo de tiro es 3D (en metros) y se dibuja en perspectiva
# desde los ojos del arquero. Pymunk simula el plano VERTICAL que contiene el
# vuelo: profundidad (eje x de Pymunk) y altura (eje y de Pymunk), con la
# gravedad real. Ahí están la flecha, las dianas, el péndulo, los globos y el
# suelo. El desplazamiento lateral (x del mundo) es una velocidad constante
# que se integra aparte y se comprueba al chocar.
# ---------------------------------------------------------------------------
@dataclass
class Target:
    """Diana: un segmento vertical en el plano de Pymunk (su cara, vista de
    perfil), situado lateralmente en x."""
    body: pymunk.Body
    shape: pymunk.Shape
    x: float            # posición lateral (m)
    radius: float       # radio de la cara (m)
    kind: str           # "fixed", "pendulum", "slider" o "ground"
    multiplier: int = 1
    anchor: Vec2d = None  # punto de cuelgue del péndulo (profundidad, altura)
    face_local: Vec2d = Vec2d(0, 0)  # centro de la cara en coordenadas del cuerpo

    @property
    def face(self):
        """Centro de la cara en el plano de Pymunk: (profundidad, altura)."""
        return self.body.local_to_world(self.face_local)

    @property
    def depth(self):
        return self.face.x

    def points_at(self, distance):
        """Puntos según la distancia del impacto al centro de la cara."""
        if distance <= self.radius / 4:
            return 10 * self.multiplier
        if distance <= self.radius / 2:
            return 5 * self.multiplier
        if distance <= self.radius:
            return 2 * self.multiplier
        return 0


class Balloon:
    """Globo: cuerpo dinámico que sube con su propio empuje y se mece a los
    lados."""

    def __init__(self, space):
        self.radius = 0.22
        depth = random.uniform(6, 14)
        # Lateralmente, dentro de lo que se ve a esa distancia
        self.base_x = (random.uniform(140, WIDTH - 140) - WIDTH / 2) * depth / FOCAL
        self.x = self.base_x
        self.sway = random.uniform(0, math.tau)
        self.body = pymunk.Body(0.2, pymunk.moment_for_circle(0.2, 0, self.radius))
        self.body.position = (depth, -self.radius)

        # Su "gravedad" es un empuje hacia arriba, con rozamiento del aire
        # (conserva el 50 % de la velocidad por segundo, sin depender de dt).
        def balloon_velocity(body, gravity, damping, dt):
            pymunk.Body.update_velocity(body, Vec2d(0, 1.4), 0.5 ** dt, dt)

        self.body.velocity_func = balloon_velocity
        self.shape = pymunk.Circle(self.body, self.radius)
        self.shape.collision_type = BALLOON_COLLISION
        self.shape.filter = OBJECT_FILTER
        self.color = random.choice([(215, 78, 68), (86, 170, 220), (240, 160, 60), (150, 110, 200)])
        space.add(self.body, self.shape)

    def update_sway(self, t):
        """Balanceo lateral (fuera del plano de Pymunk)."""
        self.x = self.base_x + 0.35 * math.sin(1.3 * t + self.sway)


class Bow:
    """The bow is a DYNAMIC Pymunk body.

    Its position is the point the arrow is aimed at (the crosshair on the
    screen) and its angle is the bow roll (cant). The hand moves a
    kinematic control body; the bow follows it through a PivotJoint
    (position) and a GearJoint (angle) with limited force, so it has mass and
    inertia instead of jumping straight to the hand.
    Vive en su propio espacio de Pymunk, el plano de la pantalla y sin
    gravedad, separado del espacio del vuelo.
    """

    def __init__(self, space):
        self.control = pymunk.Body(body_type=pymunk.Body.KINEMATIC)
        self.control.position = REST_AIM
        self.body = pymunk.Body(1.0, 2000.0)
        self.body.position = REST_AIM
        # The sight itself: a sensor shape that touches nothing. It makes the
        # controlled element explicit (drawn as the reticle on screen).
        self.sight = pymunk.Circle(self.body, 14)
        self.sight.sensor = True
        self.sight.filter = pymunk.ShapeFilter(categories=0, mask=0)
        self.pivot = pymunk.PivotJoint(self.control, self.body, (0, 0), (0, 0))
        self.pivot.max_bias = 900       # Max correction speed (px/s): feels heavy
        self.pivot.max_force = 50000
        self.gear = pymunk.GearJoint(self.control, self.body, 0.0, 1.0)
        self.gear.max_bias = 6          # rad/s
        self.gear.max_force = 5e6
        space.add(self.control, self.body, self.sight, self.pivot, self.gear)

    def follow(self, aim, roll, dt):
        # A kinematic body gets a VELOCITY: Pymunk moves it during step().
        target = Vec2d(*aim)
        self.control.velocity = (target - self.control.position) / dt
        self.control.angular_velocity = (roll - self.control.angle) / dt

    @property
    def aim(self):
        return pygame.Vector2(self.body.position.x, self.body.position.y)

    @property
    def roll(self):
        return self.body.angle


class Arrow:
    """Flecha: cuerpo dinámico de Pymunk en el plano vertical (profundidad,
    altura) con la gravedad real. Su forma es un segmento del largo de la
    flecha, con la punta en el origen del cuerpo, así que en cada subpaso
    barre su propio recorrido y no atraviesa una diana sin tocarla. Las
    plumas la mantienen alineada con su velocidad. El desplazamiento lateral
    es una velocidad constante."""

    def __init__(self, space, start, velocity):
        x, y, z = start
        vx, vy, vz = velocity
        self.x, self.vx = x, vx
        self.slope = vx / vz        # desvío lateral por metro de profundidad
        self.flying = True
        self.stuck_to = None
        self.x_offset = 0.0         # x respecto a la diana en la que se clava
        self.joints = []
        tail = (-ARROW_LENGTH, 0)
        self.body = pymunk.Body(ARROW_MASS, pymunk.moment_for_segment(ARROW_MASS, tail, (0, 0), 0.01))
        self.body.center_of_gravity = (-ARROW_LENGTH / 2, 0)
        self.body.position = (z, y)
        self.body.velocity = (vz, vy)
        self.body.angle = math.atan2(vy, vz)
        self.shape = pymunk.Segment(self.body, tail, (0, 0), 0.01)
        self.shape.collision_type = ARROW_COLLISION
        self.shape.filter = ARROW_FILTER
        space.add(self.body, self.shape)

    def align(self):
        """Las plumas orientan la flecha según su trayectoria."""
        if self.flying:
            velocity = self.body.velocity
            self.body.angle = math.atan2(velocity.y, velocity.x)
            self.body.angular_velocity = 0

    @property
    def depth(self):
        return self.body.position.x

    def tip3(self):
        """Punta en 3D: (lateral, altura, profundidad)."""
        return (self.x, self.body.position.y, self.body.position.x)

    def direction3(self):
        """Dirección de la flecha en 3D (unitaria)."""
        angle = self.body.angle
        forward, up = math.cos(angle), math.sin(angle)
        d = pygame.Vector3(self.slope * forward, up, forward)
        return d.normalize() if d.length_squared() > 1e-9 else pygame.Vector3(0, 0, 1)


class Range:
    """Espacios de Pymunk, objetivos y gestores de colisiones."""

    def __init__(self):
        self.space = pymunk.Space()                # plano vertical del vuelo
        self.space.gravity = (0, -GRAVITY)
        self.space.iterations = 20
        self.aim_space = pymunk.Space()            # plano de la pantalla: el arco
        self.bow = Bow(self.aim_space)
        self.ground = self._ground()
        self.targets = [self._fixed_target(), self._pendulum_target()]
        self.slider = None
        self.balloons = []
        self.arrow = None
        self.stuck = []          # flechas clavadas (en dianas o en el suelo)
        self.events = []         # (puntos, texto) que producen las colisiones
        self.pending_sticks = []
        self.pending_pops = []
        self.time = 0.0
        self.substep = 1 / 240
        self.next_balloon = 1.5

        self.space.on_collision(ARROW_COLLISION, TARGET_COLLISION, begin=self._hit_target)
        self.space.on_collision(ARROW_COLLISION, BALLOON_COLLISION, begin=self._hit_balloon)
        self.space.on_collision(ARROW_COLLISION, GROUND_COLLISION, begin=self._hit_ground)

    # --- Objetivos -----------------------------------------------------------
    def _face(self, body, radius, center=(0, 0)):
        """Cara de una diana vista de perfil: segmento vertical."""
        cx, cy = center
        shape = pymunk.Segment(body, (cx, cy - radius), (cx, cy + radius), 0.02)
        shape.collision_type = TARGET_COLLISION
        shape.filter = OBJECT_FILTER
        return shape

    def _ground(self):
        body = pymunk.Body(body_type=pymunk.Body.STATIC)
        shape = pymunk.Segment(body, (0, 0), (MAX_DISTANCE + 20, 0), 0.02)
        shape.collision_type = GROUND_COLLISION
        shape.filter = OBJECT_FILTER
        self.space.add(body, shape)
        return Target(body, shape, 0.0, 0.0, "ground")

    def _fixed_target(self):
        x, height, depth = FIXED_TARGET
        body = pymunk.Body(body_type=pymunk.Body.STATIC)
        body.position = (depth, height)
        shape = self._face(body, TARGET_RADIUS)
        self.space.add(body, shape)
        return Target(body, shape, x, TARGET_RADIUS, "fixed")

    def _pendulum_target(self):
        # Un péndulo de verdad en el plano vertical: al recibir la flecha se
        # balancea hacia el fondo. La cuerda y la diana forman un solo cuerpo
        # rígido que gira alrededor del punto de cuelgue (PivotJoint); si la
        # diana pudiera girar sobre la cuerda, sería un péndulo doble y daría
        # vueltas sobre sí misma.
        radius, rope = 0.5, 0.8
        anchor = Vec2d(16.0, 3.4)
        face_local = Vec2d(0, -(rope + radius))   # el origen del cuerpo es el cuelgue
        mass = 3.0
        # Pymunk toma el momento respecto al centro de gravedad (la cara): el
        # PivotJoint ya añade la distancia al cuelgue (teorema de Steiner).
        body = pymunk.Body(mass, mass * radius ** 2 / 3)
        body.center_of_gravity = face_local
        body.position = anchor

        # Rozamiento con el aire: conserva el 70 % de la velocidad por segundo
        def damped(body, gravity, damping, dt):
            pymunk.Body.update_velocity(body, gravity, 0.7 ** dt, dt)

        body.velocity_func = damped
        shape = self._face(body, radius, face_local)
        pivot = pymunk.PivotJoint(self.space.static_body, body, anchor)
        self.space.add(body, shape, pivot)
        return Target(body, shape, 3.0, radius, "pendulum", multiplier=2,
                      anchor=anchor, face_local=face_local)

    def _slider_target(self):
        # Cinemática: sube y baja en el plano de Pymunk y se mueve de lado.
        radius = 0.35
        body = pymunk.Body(body_type=pymunk.Body.KINEMATIC)
        body.position = (7.0, 1.0)
        shape = self._face(body, radius)
        self.space.add(body, shape)
        return Target(body, shape, 0.0, radius, "slider", multiplier=2)

    def target_of(self, shape):
        return next((t for t in self.targets if t.shape is shape), None)

    # --- Colisiones (las detecta Pymunk en el plano vertical) ------------------
    def _impact(self, arrow, shape):
        """Punto donde la flecha cruza la forma, y su x lateral en ese instante."""
        tip = arrow.body.position
        velocity = arrow.body.velocity
        tail = arrow.body.local_to_world((-ARROW_LENGTH, 0))
        info = shape.segment_query(tail, tip + velocity * self.substep, 0.01)
        point = info.point if info.shape is not None else tip
        speed = max(velocity.length, 1e-6)
        # Tiempo desde el cruce (negativo si aún no ha llegado)
        since = (tip - point).dot(velocity) / (speed * speed)
        return point, arrow.x - arrow.vx * since

    def _flying_arrow(self, arbiter):
        arrow = self.arrow
        if arrow is None or not arrow.flying or arrow.shape not in arbiter.shapes:
            return None
        return arrow

    def _hit_target(self, arbiter, space, data):
        # La colisión nunca empuja: se decide aquí si hay acierto. En el plano
        # vertical la flecha ha cruzado la cara; falta mirar el lateral.
        arbiter.process_collision = False
        arrow = self._flying_arrow(arbiter)
        target = self.target_of(arbiter.shapes[1])
        if arrow is None or target is None:
            return
        point, x = self._impact(arrow, target.shape)
        distance = math.hypot(x - target.x, (point - target.face).length)
        points = target.points_at(distance)
        if points:
            self.pending_sticks.append((target, point, x))
            name = {"fixed": "", "pendulum": " (pendulum x2)", "slider": " (moving x2)"}[target.kind]
            self.events.append((points, f"+{points} points{name}"))

    def _hit_balloon(self, arbiter, space, data):
        arbiter.process_collision = False   # la flecha sigue volando
        arrow = self._flying_arrow(arbiter)
        balloon = next((b for b in self.balloons if b.shape is arbiter.shapes[1]), None)
        if arrow is None or balloon is None or balloon in self.pending_pops:
            return
        _, x = self._impact(arrow, balloon.shape)
        if abs(x - balloon.x) <= balloon.radius:
            self.pending_pops.append(balloon)
            self.events.append((3, "+3 POP!"))

    def _hit_ground(self, arbiter, space, data):
        arbiter.process_collision = False
        arrow = self._flying_arrow(arbiter)
        if arrow is not None:
            point, x = self._impact(arrow, self.ground.shape)
            self.pending_sticks.append((self.ground, point, x))

    def _stick(self, target, point, x):
        """Los cambios en el espacio se hacen después de step(), nunca dentro
        de un callback. La flecha se une a la diana (o al suelo) con dos
        PivotJoint, que fijan su posición y su orientación."""
        arrow = self.arrow
        if arrow is None or not arrow.flying:
            return
        arrow.flying = False
        arrow.stuck_to = target
        arrow.x = x
        arrow.x_offset = x - target.x
        velocity = arrow.body.velocity
        direction = velocity.normalized()
        if target.body.body_type == pymunk.Body.DYNAMIC:
            # El péndulo recibe el impulso de la flecha y se balancea.
            target.body.apply_impulse_at_world_point(velocity * ARROW_MASS * PENDULUM_IMPULSE_GAIN, point)
        arrow.body.angle = direction.angle
        arrow.body.position = point + direction * 0.08     # la punta se hunde un poco
        arrow.body.velocity = target.body.velocity_at_world_point(point)
        arrow.body.angular_velocity = target.body.angular_velocity
        arrow.shape.filter = pymunk.ShapeFilter(categories=0)   # ya no toca nada
        arrow.joints = [pymunk.PivotJoint(arrow.body, target.body, point),
                        pymunk.PivotJoint(arrow.body, target.body, point - direction * 0.3)]
        self.space.add(*arrow.joints)
        self.stuck.append(arrow)
        if len(self.stuck) > MAX_STUCK_ARROWS:
            old = self.stuck.pop(0)
            self.space.remove(old.body, old.shape, *old.joints)

    # --- Disparo y simulación --------------------------------------------------
    def _launch(self, charge, nock_screen):
        """Punto de salida (3D) y velocidad de una flecha. Sale de la punta de
        la flecha dibujada en el arco hacia el punto de la mira situado a la
        distancia de la diana fija, como un visor calibrado a esa distancia."""
        start = pygame.Vector3(unproject(nock_screen, ARROW_START_Z))
        aim = pygame.Vector3(unproject(self.bow.aim, FIXED_TARGET[2]))
        speed = MIN_SPEED + (MAX_SPEED - MIN_SPEED) * charge
        velocity = (aim - start).normalize() * speed
        # Al inclinar el arco, la flecha se desvía hacia el lado de la pala de
        # arriba.
        velocity.x -= math.sin(self.bow.roll) * CANT_SPEED
        return start, velocity

    def shoot(self, charge, nock_screen):
        start, velocity = self._launch(charge, nock_screen)
        self.arrow = Arrow(self.space, start, velocity)

    def predict(self, charge, nock_screen):
        """Dónde llegaría la flecha a la distancia de la diana fija (para el
        marcador de caída mientras se tensa)."""
        start, velocity = self._launch(charge, nock_screen)
        t = (FIXED_TARGET[2] - start.z) / velocity.z
        return project(start.x + velocity.x * t,
                       start.y + velocity.y * t - 0.5 * GRAVITY * t * t,
                       FIXED_TARGET[2])

    def _move_slider(self):
        """La diana móvil va de lado a lado (x) y sube y baja (Pymunk)."""
        slider = self.slider
        slider.x = 2.2 * math.sin(0.9 * self.time)
        slider.body.velocity = (0, 0.5 * math.cos(1.7 * self.time))

    def step(self, dt, score):
        if score >= SLIDER_SCORE and self.slider is None:
            self.slider = self._slider_target()
            self.targets.append(self.slider)
        if self.time > self.next_balloon and len(self.balloons) < 4:
            self.balloons.append(Balloon(self.space))
            self.next_balloon = self.time + random.uniform(2.0, 4.0)

        substeps = max(4, math.ceil(dt * 240))   # subpasos de 1/240 s como máximo
        self.substep = dt / substeps
        for _ in range(substeps):
            self.time += self.substep
            if self.slider is not None:
                self._move_slider()
            if self.arrow is not None and self.arrow.flying:
                self.arrow.align()
                self.arrow.x += self.arrow.vx * self.substep
            self.space.step(self.substep)
            self.aim_space.step(self.substep)
            for target, point, x in self.pending_sticks:
                self._stick(target, point, x)
            self.pending_sticks.clear()
            for balloon in self.pending_pops:
                self.space.remove(balloon.body, balloon.shape)
                self.balloons.remove(balloon)
            self.pending_pops.clear()

        for balloon in self.balloons[:]:
            balloon.update_sway(self.time)
            position = balloon.body.position
            # Fuera de alcance: tapado por la franja del HUD (arriba)
            if project(balloon.x, position.y - balloon.radius, position.x).y < HUD_HEIGHT:
                self.space.remove(balloon.body, balloon.shape)
                self.balloons.remove(balloon)
        for arrow in self.stuck:
            arrow.x = arrow.stuck_to.x + arrow.x_offset   # sigue a la diana móvil

        # Devuelve "flying", "done" (clavada o perdida) o None (sin flecha)
        arrow = self.arrow
        if arrow is None:
            return None
        if not arrow.flying:
            return "done"
        if arrow.depth > MAX_DISTANCE or abs(arrow.x) > 40 or arrow.body.position.y < -2:
            self.space.remove(arrow.body, arrow.shape)
            arrow.flying = False
            return "done"
        return "flying"


def project_bow(aim, charge, roll):
    """Build the bow in 3D and project it onto the Pygame window."""
    focal_length = 520
    center_x, center_y = WIDTH / 2, HEIGHT / 2
    grip_depth = 270

    # Camera coordinates: x is right, y is down, z is away from you.
    grip = pygame.Vector3(
        (GRIP[0] - center_x) * grip_depth / focal_length,
        (GRIP[1] - center_y) * grip_depth / focal_length,
        grip_depth,
    )

    # Point the bow from the grip toward the crosshair on a distant plane.
    aim_x = max(85, min(WIDTH - 85, aim[0]))
    aim_y = max(136, min(580, aim[1]))
    aim_depth = 2400
    aim_point = pygame.Vector3(
        (aim_x - center_x) * aim_depth / focal_length,
        (aim_y - center_y) * aim_depth / focal_length,
        aim_depth,
    )
    forward = (aim_point - grip).normalize()
    right = pygame.Vector3(0, 1, 0).cross(forward).normalize()
    down = forward.cross(right)

    bow_down = down * math.cos(roll) + right * math.sin(roll)
    bow_right = right * math.cos(roll) - down * math.sin(roll)

    def project(side, height, depth):
        point = grip + bow_right * side + bow_down * height + forward * depth
        scale = focal_length / point.z
        return pygame.Vector2(
            center_x + point.x * scale,
            center_y + point.y * scale,
        )

    # The limbs curve back toward the player at the tips.
    limb_profile = [
        (0, -55, -30), (0, -47, -12), (0, -35, -4), (0, -22, 1),
        (0, 0, 0),
        (0, 22, 1), (0, 35, -4), (0, 47, -12), (0, 55, -30),
    ]
    limb = [project(*point) for point in limb_profile]

    # Keep the shaft on the aim axis, regardless of bow roll.
    rear = project(0, 0, -32 - 28 * charge)
    tip = project(0, 0, 165 - 28 * charge)
    return limb, rear, tip


def draw_arrow(screen, rear, tip, width):
    pygame.draw.line(screen, DARK, rear, tip, width + 2)
    pygame.draw.line(screen, CREAM, rear, tip, width)
    pygame.draw.circle(screen, GOLD, tip, width)


def draw_bow(screen, bow_pose, show_arrow):
    limb, rear, tip = bow_pose

    grip = limb[len(limb) // 2]
    # Only the player's forearm and glove enter the frame from below the camera.
    cuff = pygame.Vector2(610, HEIGHT + 12)
    forearm = pygame.Vector2(564, 754)
    pygame.draw.lines(screen, (24, 39, 43), False, [cuff, forearm, grip], 54)
    pygame.draw.lines(screen, (47, 78, 91), False, [cuff, forearm, grip], 44)
    pygame.draw.line(screen, (76, 111, 120), (601, HEIGHT + 6), (552, 749), 5)

    # Keep the string straight when there is no arrow on the bow.
    string_points = [limb[0], rear, limb[-1]] if show_arrow else [limb[0], limb[-1]]
    pygame.draw.lines(screen, CREAM, False, string_points, 2)

    # Layer the dark edge, wood, and highlight to give the limbs thickness.
    pygame.draw.lines(screen, (49, 32, 26), False, limb, 12)
    pygame.draw.lines(screen, (151, 83, 40), False, limb, 8)
    pygame.draw.lines(screen, GOLD, False, limb, 3)
    pygame.draw.line(screen, DARK, limb[3], limb[5], 18)
    pygame.draw.line(screen, (83, 57, 44), limb[3], limb[5], 12)
    pygame.draw.circle(screen, DARK, grip, 17)
    pygame.draw.circle(screen, (146, 104, 72), grip, 13)
    pygame.draw.line(screen, (192, 150, 107), grip + (-7, -5), grip + (5, -7), 3)

    if show_arrow:
        # The point is downrange, so the fletching belongs at the near end.
        draw_arrow(screen, rear, tip, 4)
        shaft = tip - rear
        if shaft.length_squared() > 9:
            side = pygame.Vector2(-shaft.y, shaft.x).normalize() * 6
            feather_end = rear.lerp(tip, 0.22)
            pygame.draw.polygon(screen, (216, 110, 75), [rear - side, rear + side, feather_end])


def draw_target(screen, target):
    """Diana en perspectiva: su tamaño en pantalla depende de su distancia."""
    face = target.face
    center = project(target.x, face.y, face.x)
    radius = max(2, round(target.radius * FOCAL / face.x))
    wood = (60, 48, 39)
    if target.kind == "pendulum":
        # Marco, a la profundidad del punto de cuelgue, y cuerda
        anchor = target.anchor
        top = project(target.x, anchor.y, anchor.x)
        half = 0.8 * FOCAL / anchor.x
        ground = project(target.x, 0, anchor.x).y
        pygame.draw.line(screen, wood, (top.x - half, top.y), (top.x + half, top.y), 6)
        for post_x in (top.x - half, top.x + half):
            pygame.draw.line(screen, wood, (post_x, top.y), (post_x, ground), 5)
        pygame.draw.line(screen, DARK, top, center, 2)
    else:
        ground = project(target.x, 0, face.x)
        pygame.draw.line(screen, wood, center, ground, max(2, round(0.08 * FOCAL / face.x)))

    for scale, color in ((1, CREAM), (0.5, (215, 78, 68)), (0.25, GOLD)):
        pygame.draw.circle(screen, color, center, max(1, round(radius * scale)))


def draw_sight(screen, bow):
    """Reticle at the bow body's position, rotated with its angle (cant).
    This is the dynamic Pymunk element the hand controls."""
    center = pygame.Vector2(bow.body.position.x, bow.body.position.y)
    radius = bow.sight.radius
    pygame.draw.circle(screen, DARK, center, radius + 1, 4)
    pygame.draw.circle(screen, CREAM, center, radius, 2)
    # project_bow tilts the top limb to the LEFT for a positive roll (that is
    # also where the arrow drifts), so the reticle uses the opposite sign to
    # stay visually consistent with the bow.
    for k in range(4):
        direction = pygame.Vector2(1, 0).rotate_rad(-bow.body.angle + k * math.pi / 2)
        width = 3 if k == 3 else 2      # thicker tick = "up" of the bow
        pygame.draw.line(screen, GOLD if k == 3 else CREAM,
                         center + direction * (radius - 5), center + direction * (radius + 8), width)


def draw_balloon(screen, balloon):
    """Globo en perspectiva, con su cuerda."""
    position = balloon.body.position
    center = project(balloon.x, position.y, position.x)
    r = max(2, round(balloon.radius * FOCAL / position.x))
    string_end = project(balloon.x + 0.05, position.y - 0.6, position.x)
    pygame.draw.line(screen, DARK, (center.x, center.y + r), string_end, 1)
    rect = pygame.Rect(0, 0, 2 * r, round(2.3 * r))
    rect.center = (round(center.x), round(center.y))
    pygame.draw.ellipse(screen, balloon.color, rect)
    pygame.draw.circle(screen, CREAM, (round(center.x - r * 0.35), round(center.y - r * 0.45)), max(2, r // 5))


def draw_flying_arrow(screen, arrow):
    """Flecha en perspectiva, de la cola a la punta."""
    tip = pygame.Vector3(arrow.tip3())
    tail = tip - arrow.direction3() * ARROW_LENGTH
    if tail.z < NEAR_Z:      # demasiado cerca de los ojos: se recorta
        tail = tip.lerp(tail, (tip.z - NEAR_Z) / max(tip.z - tail.z, 1e-6))
    width = max(2, min(4, round(0.02 * FOCAL / max(tip.z, NEAR_Z))))
    draw_arrow(screen, project(*tail), project(*tip), width)
    if arrow.stuck_to is not None and arrow.stuck_to.kind != "ground":
        # Marca del impacto: clavada en una diana, la flecha apunta casi hacia
        # el arquero y apenas se ve
        hole = project(*tip)
        pygame.draw.circle(screen, DARK, hole, 5)
        pygame.draw.circle(screen, GOLD, hole, 2)


def palm_sample(hand, world, aspect):
    """Return palm center, apparent size, roll, and normalized pinch gap.

    hand son los landmarks de la imagen y world los mismos puntos en 3D
    (metros, centrados en la mano), que se usan para que el tamaño y la
    pinza no cambien al girar la mano."""
    palm = [pygame.Vector2((1 - hand[i].x) * aspect, hand[i].y)
            for i in (0, 5, 9, 13, 17)]
    wrist, index, middle, _, little = palm
    # The center of the palm moves less than the fingers during pinch and roll.
    center = wrist.lerp(middle, 0.52)

    def dist3(i, j):
        a, b = world[i], world[j]
        return math.dist((a.x, a.y, a.z), (b.x, b.y, b.z))

    # Tamaño aparente robusto al giro: al girar la mano los segmentos de la
    # palma se ven acortados en la imagen; el menos acortado da la escala
    # (imagen / 3D), que solo cambia al acercar o alejar la mano.
    segments = ((wrist, index, 0, 5), (wrist, middle, 0, 9),
                (wrist, little, 0, 17), (index, little, 5, 17))
    palm_3d = sum(dist3(i, j) for _, _, i, j in segments) / len(segments)
    image_per_meter = max(a.distance_to(b) / max(dist3(i, j), 1e-6) for a, b, i, j in segments)
    scale = image_per_meter * palm_3d
    if scale < 0.008:
        return None
    axis = middle - wrist
    roll = math.atan2(-axis.x, -axis.y) if axis.length() > 0.018 else None
    # The limb outline looks the same after half a turn.
    if roll is not None:
        roll = (roll + math.pi / 2) % math.pi - math.pi / 2
    thumb, fingertip = hand[4], hand[8]
    gap = math.hypot((thumb.x - fingertip.x) * aspect, thumb.y - fingertip.y)
    # Pinza: en 3D no le afecta el giro, pero si la palma no mira a la cámara
    # MediaPipe estima mal la profundidad de los dedos y sale de más; en la
    # imagen una distancia nunca sale de más. Se toma la menor de las dos.
    gap_3d = dist3(4, 8) / max(palm_3d, 1e-6)
    return center, scale, roll, min(gap / scale, gap_3d)


class OneEuroFilter:
    """Filtro One Euro (Casiez et al., 2012): un paso bajo cuyo corte sube
    con la velocidad. Con la mano casi quieta suaviza mucho (quita el
    temblor de MediaPipe); al moverla rápido apenas añade retraso."""

    def __init__(self, min_cutoff, beta, derivative_cutoff=1.0):
        self.min_cutoff = min_cutoff
        self.beta = beta
        self.derivative_cutoff = derivative_cutoff
        self.value = None
        self.speed = 0.0
        self.time = None

    @staticmethod
    def _alpha(cutoff, dt):
        tau = 1 / (2 * math.pi * cutoff)
        return 1 / (1 + tau / dt)

    def reset(self):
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


class TwoHandBow:
    """Control a dos manos, como un arquero de frente a la cámara.

    La mano del arco (la más adelantada, la más cercana a la cámara) mueve la
    mira con su posición, siempre, y su inclinación inclina el arco. La mano de
    la cuerda (la otra) hace pinza para coger la cuerda, se lleva hacia atrás
    (lejos de la cámara: su palma se ve más pequeña) para tensar y, al abrir un
    poco los dedos, dispara. Si se pierde una de las dos mientras se tensa, la
    tensión se cancela sin disparar."""

    def __init__(self):
        self.aim = pygame.Vector2(REST_AIM)
        self.roll = 0.0
        self.bow_visible = False
        self.bow_index = None   # índice de cada rol en la lista de manos (vista previa)
        self.draw_index = None
        self.bow_pos = None     # última posición de cada rol (memoria de roles)
        self.draw_pos = None
        self.bow_seen = -1e9
        self.draw_seen = -1e9
        self.draw_ready = False  # se ha visto la mano de la cuerda abierta
        self.swap_since = None   # desde cuándo la cuerda está más adelantada que el arco
        self.roll_neutral = None  # inclinación natural de la mano del arco ("recto")
        self.aim_filter = OneEuroFilter(AIM_MIN_CUTOFF, AIM_BETA)
        self.roll_filter = OneEuroFilter(ROLL_MIN_CUTOFF, ROLL_BETA)
        self.cancel()

    def cancel(self):
        """Suelta la cuerda sin disparar."""
        self.drawing = False
        self.start_scale = 0.0
        self.filtered_scale = 0.0
        self.pinch_min = 1.0  # medida más cerrada de la pinza actual
        self.open_samples = 0  # resultados seguidos con la pinza abierta
        self.charge = 0.0
        self.charge_history = []  # (instante, potencia) para la suelta

    def _assign_roles(self, samples, now):
        """Devuelve (índice del arco, índice de la cuerda) en samples.

        Un rol visto hace menos de ROLE_MEMORY se queda con la mano más
        cercana a su última posición, aunque se pierda un momento o se cruce
        con la otra. Si no se recuerda ninguno, el arco es la mano más cercana
        a la cámara (la de palma más grande) y, si están igual de cerca, la de
        la izquierda del jugador, como en un arquero diestro."""
        bow_known = now - self.bow_seen < ROLE_MEMORY
        draw_known = now - self.draw_seen < ROLE_MEMORY

        def dist(i, pos):
            return samples[i][0].distance_to(pos)

        if len(samples) >= 2:
            a, b = 0, 1
            if bow_known and draw_known:
                same = dist(a, self.bow_pos) + dist(b, self.draw_pos)
                swap = dist(b, self.bow_pos) + dist(a, self.draw_pos)
                return (b, a) if swap < same else (a, b)
            if bow_known:
                return (a, b) if dist(a, self.bow_pos) <= dist(b, self.bow_pos) else (b, a)
            if draw_known:
                return (b, a) if dist(a, self.draw_pos) <= dist(b, self.draw_pos) else (a, b)
            if samples[a][1] > ROLE_DEPTH_MARGIN * samples[b][1]:
                return a, b
            if samples[b][1] > ROLE_DEPTH_MARGIN * samples[a][1]:
                return b, a
            # Misma distancia: el arco es la mano de la izquierda del jugador
            return (a, b) if samples[a][0].x <= samples[b][0].x else (b, a)
        if len(samples) == 1:
            if bow_known and draw_known and dist(0, self.draw_pos) < dist(0, self.bow_pos):
                return None, 0
            if not bow_known:
                # La mano que queda pasa a ser el arco: se olvida la memoria de
                # la cuerda (era esta misma mano), y la siguiente que aparezca
                # se asigna desde cero.
                self.draw_seen = -1e9
            return 0, None
        return None, None

    def update(self, hands, aspect, can_draw):
        """Procesa un resultado nuevo de MediaPipe. Devuelve la potencia del
        disparo solo en el momento de soltar la cuerda; si no, None."""
        now = time.monotonic()
        samples = [palm_sample(*hand, aspect) for hand in hands]
        valid = [i for i, sample in enumerate(samples) if sample is not None]
        bow_i, draw_i = self._assign_roles([samples[i] for i in valid], now)
        self.bow_index = valid[bow_i] if bow_i is not None else None
        self.draw_index = valid[draw_i] if draw_i is not None else None
        bow = samples[self.bow_index] if self.bow_index is not None else None
        draw = samples[self.draw_index] if self.draw_index is not None else None

        # Cambio de manos: sin tensar, si la cuerda queda claramente más
        # adelantada que el arco durante ROLE_SWAP_TIME, se intercambian.
        if bow is not None and draw is not None and not self.drawing \
                and draw[1] > ROLE_DEPTH_MARGIN * bow[1]:
            if self.swap_since is None:
                self.swap_since = now
            elif now - self.swap_since >= ROLE_SWAP_TIME:
                bow, draw = draw, bow
                self.bow_index, self.draw_index = self.draw_index, self.bow_index
                self.draw_ready = False
                self.swap_since = None
                self.roll_neutral = None
                self.roll_filter.reset()
        else:
            self.swap_since = None

        # Mano del arco: la mira sigue su posición directamente
        self.bow_visible = bow is not None
        if bow is not None:
            center, _, roll, _ = bow
            if now - self.bow_seen > ROLE_MEMORY:
                self.roll_neutral = None   # mano del arco nueva: nueva postura natural
                self.roll_filter.reset()
            self.bow_pos, self.bow_seen = center, now
            target = pygame.Vector2(
                max(85, min(WIDTH - 85, REST_AIM[0] + (center.x / aspect - 0.5) * WIDTH * AIM_GAIN)),
                max(136, min(580, REST_AIM[1] + (center.y - 0.5) * HEIGHT * AIM_GAIN)),
            )
            self.aim = pygame.Vector2(self.aim_filter(target, now))
            if roll is not None:
                # La inclinación cuenta desde la postura natural de la mano al
                # aparecer (la mano en reposo nunca está vertical), con una
                # pequeña zona muerta.
                if self.roll_neutral is None:
                    self.roll_neutral = roll
                relative = (roll - self.roll_neutral + math.pi / 2) % math.pi - math.pi / 2
                relative = math.copysign(max(0.0, abs(relative) - CANT_DEADZONE), relative)
                self.roll = self.roll_filter(relative, now)

        if draw is not None:
            self.draw_pos, self.draw_seen = draw[0], now

        if not self.drawing:
            if draw is None:
                # Un fallo breve de MediaPipe no obliga a volver a abrir la mano
                if now - self.draw_seen > LOSS_GRACE:
                    self.draw_ready = False
                return None
            _, scale, _, gap = draw
            if gap >= PINCH_OPEN:
                self.draw_ready = True
            elif gap <= PINCH_CLOSE and self.draw_ready and can_draw and bow is not None:
                # Coge la cuerda: el tamaño de la palma ahora es la referencia
                self.drawing = True
                self.draw_ready = False
                self.start_scale = self.filtered_scale = scale
                self.pinch_min = gap
            return None

        if not can_draw:
            self.cancel()
            return None
        if bow is None or draw is None:
            # Mano perdida: la tensión se congela; si no vuelve en LOSS_GRACE
            # segundos, se cancela. Nunca se dispara sin ver la mano abierta.
            if now - min(self.bow_seen, self.draw_seen) > LOSS_GRACE:
                self.cancel()
            return None
        _, scale, _, gap = draw
        # Soltar: basta con abrir un poco respecto a lo más cerrada que estuvo
        self.pinch_min = min(self.pinch_min, gap)
        release_at = min(PINCH_OPEN, max(RELEASE_FLOOR, self.pinch_min + RELEASE_DELTA))
        self.open_samples = self.open_samples + 1 if gap >= release_at else 0
        if self.open_samples >= RELEASE_SAMPLES:
            # Al abrir los dedos la mano se mueve y la potencia medida baja
            # justo antes del disparo: sale con la máxima del último tramo.
            charge = max([c for t, c in self.charge_history if now - t <= RELEASE_LOOKBACK]
                         + [self.charge])
            self.cancel()
            return charge if charge >= MIN_SHOT_CHARGE else None
        if self.open_samples:
            return None   # posible suelta: se confirma con el siguiente resultado
        # Tensión: cuánto más pequeña se ve la palma que al coger la cuerda
        self.filtered_scale += 0.5 * (scale - self.filtered_scale)
        shrink = 1 - self.filtered_scale / self.start_scale
        self.charge = max(0.0, min(1.0, (shrink - 0.02) / (FULL_DRAW_SHRINK - 0.02)))
        self.charge_history = [(t, c) for t, c in self.charge_history if now - t <= RELEASE_LOOKBACK]
        self.charge_history.append((now, self.charge))
        return None


def track_hands(frame, landmarker, previous_timestamp):
    """Detecta las manos en un fotograma BGR de la cámara."""
    height, width = frame.shape[:2]
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
    timestamp = max(previous_timestamp + 1, time.monotonic_ns() // 1_000_000)
    result = landmarker.detect_for_video(image, timestamp)

    # Los roles se deciden por posición y profundidad (TwoHandBow), no por la
    # etiqueta izquierda/derecha de MediaPipe, que a veces se equivoca.
    hands = list(zip(result.hand_landmarks, result.hand_world_landmarks))
    return hands, width / height, timestamp, rgb


class HandThread:
    """Cámara y MediaPipe en hilos aparte, para que el juego se dibuje a su
    ritmo sin esperar a la detección (~50-75 ms por imagen).

    Un hilo solo lee la cámara y guarda el último fotograma; otro pasa a
    MediaPipe siempre el más reciente. Si se leyera y detectara en el mismo
    hilo, la cámara (30 FPS) acumularía fotogramas en su cola mientras se
    detecta, y cada lectura devolvería uno viejo: el juego iría por detrás de
    la mano."""

    def __init__(self, camera, landmarker):
        self.camera = camera
        self.landmarker = landmarker
        self.lock = threading.Lock()
        self.frame = None            # último fotograma leído (o None si falla)
        self.frame_id = 0
        self.latest = ([], 4 / 3, None)  # manos, aspect, rgb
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
        if age > MAX_SAMPLE_AGE:
            hands = []
        return hands, aspect, rgb, sample_id, age > MAX_SAMPLE_AGE

    def stop(self):
        """Para los hilos antes de cerrar la cámara y MediaPipe. Devuelve
        False si alguno sigue vivo (p. ej. una lectura de cámara colgada): en
        ese caso no se debe liberar la cámara mientras el hilo la usa."""
        self.running = False
        for thread in self.threads:
            thread.join(timeout=3.0)
        return not any(thread.is_alive() for thread in self.threads)


def draw_camera_preview(screen, font, rgb, hands, controls):
    """Miniatura de la webcam con el esqueleto de cada mano y su rol."""
    width, height = 156, 117
    x, y = WIDTH - width - 16, HEIGHT - height - 16
    pygame.draw.rect(screen, DARK, (x - 4, y - 24, width + 8, height + 28), border_radius=6)
    screen.blit(font.render("WEBCAM", True, CREAM), (x + 4, y - 21))

    if rgb is None:
        screen.blit(font.render("No camera frame", True, CREAM), (x + 9, y + 49))
        return

    # Preserve the camera aspect ratio inside the preview frame.
    camera_height, camera_width = rgb.shape[:2]
    scale = min(width / camera_width, height / camera_height)
    image_width = max(1, round(camera_width * scale))
    image_height = max(1, round(camera_height * scale))
    image_x = x + (width - image_width) // 2
    image_y = y + (height - image_height) // 2

    thumbnail = cv2.resize(rgb, (image_width, image_height), interpolation=cv2.INTER_AREA)
    thumbnail = cv2.flip(thumbnail, 1)
    surface = pygame.image.frombuffer(thumbnail, (image_width, image_height), "RGB")
    screen.blit(surface, (image_x, image_y))

    connections = (
        (0, 1, 2, 3, 4), (0, 5, 6, 7, 8), (5, 9, 10, 11, 12),
        (9, 13, 14, 15, 16), (13, 17, 18, 19, 20), (17, 0),
    )
    roles = {controls.bow_index: ("BOW", GOLD), controls.draw_index: ("STRING", (86, 235, 220))}
    for index, (hand, _) in enumerate(hands):
        label, color = roles.get(index, ("?", CREAM))
        points = [
            (
                image_x + round(max(0, min(1, 1 - point.x)) * (image_width - 1)),
                image_y + round(max(0, min(1, point.y)) * (image_height - 1)),
            )
            for point in hand
        ]
        for chain in connections:
            pygame.draw.lines(screen, color, False, [points[index] for index in chain], 2)
        for point in points:
            pygame.draw.circle(screen, color, point, 2)

        wrist_x, wrist_y = points[0]
        active = label == "STRING" and controls.drawing
        text = font.render(label + (" *" if active else ""), True, color, DARK)
        label_x = max(image_x, min(wrist_x, image_x + image_width - text.get_width()))
        label_y = max(image_y, min(wrist_y + 5, image_y + image_height - text.get_height()))
        screen.blit(text, (label_x, label_y))


def main():
    import argparse
    parser = argparse.ArgumentParser(description="First-person archery with hand gestures")
    parser.add_argument("--camera", type=int, default=CAMERA_INDEX, help="webcam index")
    args = parser.parse_args()
    if not MODEL_PATH.exists():
        print("Downloading the MediaPipe Hand Landmarker model...")
        partial = MODEL_PATH.with_suffix(".download")
        try:
            urlretrieve(MODEL_URL, partial)
            partial.replace(MODEL_PATH)
        except OSError as error:
            partial.unlink(missing_ok=True)
            raise SystemExit(
                f"Model download failed: {error}\nDownload {MODEL_URL} "
                f"and save it as {MODEL_PATH}"
            ) from error

    options = mp.tasks.vision.HandLandmarkerOptions(
        base_options=mp.tasks.BaseOptions(model_asset_path=str(MODEL_PATH)),
        running_mode=mp.tasks.vision.RunningMode.VIDEO,
        num_hands=2,
    )
    camera = cv2.VideoCapture(args.camera)
    stopped = True
    try:
        if not camera.isOpened():
            raise SystemExit(f"Could not open webcam {args.camera}. Check permissions or use --camera N.")
        camera.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        camera.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
        with mp.tasks.vision.HandLandmarker.create_from_options(options) as landmarker:
            pygame.init()
            tracker = HandThread(camera, landmarker)
            try:
                run_game(tracker)
            finally:
                stopped = tracker.stop()
                pygame.quit()
    finally:
        # Con un hilo colgado en camera.read(), liberar la cámara puede colgar
        # el proceso: se deja al sistema al salir (los hilos son daemon).
        if stopped:
            camera.release()


def draw_scene(screen, world):
    """Draw everything far to near, so the arrow can pass behind or in front
    of targets and balloons depending on its depth."""
    screen.fill((130, 169, 173))
    pygame.draw.rect(screen, (61, 104, 90), (0, HORIZON_Y, WIDTH, HEIGHT - HORIZON_Y))
    pygame.draw.polygon(
        screen, (97, 124, 96), [(92, 800), (351, HORIZON_Y), (449, HORIZON_Y), (708, 800)]
    )

    drawables = [(t.depth, draw_target, t) for t in world.targets]
    drawables += [(b.body.position.x, draw_balloon, b) for b in world.balloons]
    # Las clavadas en una diana, justo delante de ella (la punta está hundida
    # en la diana, así que por su profundidad quedarían detrás y la diana las
    # taparía); las del suelo, a su propia profundidad.
    drawables += [(a.depth - 0.05 if a.stuck_to.kind == "ground"
                   else min(a.depth, a.stuck_to.depth) - 0.05, draw_flying_arrow, a)
                  for a in world.stuck]
    if world.arrow is not None and world.arrow.flying:
        drawables.append((world.arrow.depth, draw_flying_arrow, world.arrow))
    for _, draw, item in sorted(drawables, key=lambda d: -d[0]):
        draw(screen, item)

    pygame.draw.rect(screen, DARK, (0, 0, WIDTH, HUD_HEIGHT))


def run_game(tracker):
    # Pantalla completa escalada; F11 alterna con ventana
    screen = pygame.display.set_mode((WIDTH, HEIGHT), pygame.SCALED | pygame.FULLSCREEN)
    pygame.display.set_caption("First-Person Archery")
    pygame.mouse.set_visible(False)
    clock = pygame.time.Clock()
    font = pygame.font.Font(None, 29)
    preview_font = pygame.font.Font(None, 20)

    def label(text, position, color=CREAM):
        screen.blit(font.render(text, True, color), position)

    world = Range()
    controls = TwoHandBow()
    # Pose mostrada: MediaPipe da ~10-13 resultados por segundo, así que la
    # mira, la inclinación y la potencia se suavizan en cada fotograma para
    # moverse de forma continua en vez de a saltos.
    shown_aim = pygame.Vector2(REST_AIM)
    shown_roll = shown_charge = 0.0
    last_sample = -1
    ready_at = 0.0
    score = shots = 0
    feedback = ""
    feedback_until = 0.0
    running = True
    dt = 1 / 60

    while running:
        hands, aspect, rgb, sample_id, stale = tracker.snapshot()
        new_sample = sample_id != last_sample
        last_sample = sample_id
        now = pygame.time.get_ticks() / 1000

        for event in pygame.event.get():
            if event.type == pygame.QUIT or (
                event.type == pygame.KEYDOWN and event.key == pygame.K_ESCAPE
            ):
                running = False
            elif event.type == pygame.KEYDOWN and event.key == pygame.K_F11:
                pygame.display.toggle_fullscreen()
            elif event.type == pygame.KEYDOWN and event.key == pygame.K_r:
                controls = TwoHandBow()
                world = Range()
                score = shots = 0
                ready_at = 0.0
                feedback = ""

        flying = world.arrow is not None and world.arrow.flying
        ready = running and not flying and now >= ready_at
        # Los gestos se evalúan una vez por resultado nuevo de MediaPipe; entre
        # resultados se conserva el estado (salvo cancelar o perder la mano).
        charge_released = None
        if new_sample or stale:
            charge_released = controls.update(hands, aspect, ready)
        elif not ready and controls.drawing:
            controls.cancel()   # no se puede tensar con una flecha en vuelo

        # The hand drives the bow body; Pymunk moves it.
        # La mira sigue a la mano del arco siempre; si se pierde, se queda
        # donde estaba.
        follow = 1 - math.exp(-dt / AIM_SMOOTHING)
        shown_aim += (controls.aim - shown_aim) * follow
        shown_roll += (controls.roll - shown_roll) * follow
        shown_charge += (controls.charge - shown_charge) * follow
        world.bow.follow(shown_aim, shown_roll, dt)

        if charge_released is not None:
            # The shot uses the bow BODY's pose, not the raw hand values.
            _, rear, tip = project_bow(world.bow.aim, charge_released, world.bow.roll)
            world.shoot(charge_released, tip)
            shots += 1
            feedback = ""

        state = world.step(dt, score)
        for points, text in world.events:
            score += points
            feedback, feedback_until = text, now + 1.5
        world.events.clear()
        if state == "done":
            missed = world.arrow.stuck_to is None or world.arrow.stuck_to.kind == "ground"
            if missed and not feedback:
                feedback, feedback_until = "Miss", now + 1.0
            world.arrow = None
            ready_at = now + 1.0

        draw_scene(screen, world)
        draw_sight(screen, world.bow)
        label("FIRST-PERSON ARCHERY", (24, 15), GOLD)
        label(f"Score {score}   |   Shots {shots}   |   Cant {math.degrees(world.bow.roll):+.0f} deg", (24, 44))
        label("Front hand aims (tilt it to cant the bow). Back hand: pinch, pull it back toward you,", (24, 74))
        label("open the fingers a little to shoot. The red ring shows where gravity drops it.", (24, 101))
        if feedback and now < feedback_until:
            label(feedback, (24, 147), DARK)

        charge = shown_charge if controls.drawing else 0.0
        bow_pose = project_bow(world.bow.aim, charge, world.bow.roll)
        if controls.drawing:
            # Marcador de caída: dónde llegaría la flecha a la distancia de la
            # diana fija con la potencia actual (la gravedad la baja).
            landing = world.predict(charge, bow_pose[2])
            pygame.draw.circle(screen, DARK, landing, 7, 3)
            pygame.draw.circle(screen, (255, 140, 120), landing, 5, 2)
        draw_bow(screen, bow_pose, controls.drawing or ready)

        if controls.drawing:
            status = "DRAW POWER"
        elif flying:
            status = "ARROW IN FLIGHT"
        elif not ready:
            status = "RELOADING"
        elif rgb is None:
            status = "NO CAMERA FRAME"
        elif not hands:
            status = "NO HAND DETECTED"
        elif controls.draw_index is None:
            status = "SHOW YOUR OTHER HAND (STRING)"
        else:
            status = "STRING HAND: OPEN, THEN PINCH"
        label(status, (24, 716), (255, 140, 120) if status.startswith("NO ") else CREAM)
        pygame.draw.rect(screen, DARK, (24, 748, 210, 14), border_radius=5)
        if charge > 0:
            pygame.draw.rect(screen, GOLD, (24, 748, max(1, round(210 * charge)), 14), border_radius=5)

        draw_camera_preview(screen, preview_font, rgb, hands, controls)
        pygame.display.flip()
        # Real elapsed time, capped at 1/15 s to avoid huge jumps.
        dt = min(clock.tick(60) / 1000, 1 / 15) or 1 / 60


if __name__ == "__main__":
    main()
