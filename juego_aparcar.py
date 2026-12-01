"""Tilt Park — height for speed, hand rotation for steering.

Run:
    python tilt_park.py
    python tilt_park.py --no-camera
    python tilt_park.py --camera 1

Dependencies for Python 3.11 or 3.12:
    python -m pip install pygame==2.6.1 pymunk==6.11.1 mediapipe==0.10.21
"""

import argparse
import math
from dataclasses import dataclass
from threading import Event, Thread
from time import monotonic

import pygame as pg
import pymunk as pm


# ---------- Camera controls ----------

# Vertical distances are fractions of the camera image height.
# Raising the speed hand about 5% of the image height starts moving the car.
SPEED_DEAD = 0.05
SPEED_FULL = 0.22

# Steering angles are measured from your calibrated resting pose.
STEER_DEAD = 7.0
STEER_FULL = 35.0

CALIBRATION_TIME = 0.65
SMOOTH_TIME = 0.075
MAX_FRAME_AGE = 0.40


# ---------- Game settings ----------

WIDTH, HEIGHT = 1080, 700
LOT = pg.Rect(24, 108, 732, 554)
PREVIEW = pg.Rect(795, 153, 240, 180)
SWAP_BUTTON = pg.Rect(790, 558, 250, 36)
STEP = 1 / 120

CAR_LENGTH, CAR_WIDTH = 62, 30
BAY_LENGTH, BAY_WIDTH = 94, 48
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

LEVELS = (
    (
        "The Pull-In",
        (155, 525, -0.5),
        (600, 337, 0),
        ((600, 266, 0), (600, 407, 0), (259, 218, 0)),
    ),
    (
        "Parallel Lines",
        (150, 360, 0),
        (480, 208, 0),
        ((369, 208, 0), (591, 208, 0), (382, 517, 0), (571, 517, 0)),
    ),
    (
        "Back It In",
        (151, 406, 0),
        (555, 528, -math.pi / 2),
        (
            (473, 528, -math.pi / 2),
            (637, 528, -math.pi / 2),
            (426, 229, 0),
            (609, 229, 0),
        ),
    ),
)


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


@dataclass(frozen=True)
class Frame:
    status: str
    palms: tuple = ()
    image: bytes | None = None
    stamp: float = 0.0


def read_palm(hand, width, height):
    points = hand.landmark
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
    )


class HandCamera:
    def __init__(self, index):
        self.stop = Event()
        self.frame = Frame("Opening camera...")
        self.worker = Thread(target=self.track, args=(index,), daemon=True)
        self.worker.start()

    def track(self, index):
        camera = None
        try:
            import cv2
            import mediapipe as mp

            camera = cv2.VideoCapture(index)
            if not camera.isOpened():
                self.frame = Frame("Camera unavailable / use keys")
                return

            camera.set(cv2.CAP_PROP_FRAME_WIDTH, 480)
            camera.set(cv2.CAP_PROP_FRAME_HEIGHT, 360)

            with mp.solutions.hands.Hands(
                max_num_hands=2,
                model_complexity=0,
                min_detection_confidence=0.6,
                min_tracking_confidence=0.6,
            ) as hands:
                while not self.stop.is_set():
                    ok, raw = camera.read()
                    if not ok:
                        self.frame = Frame("Camera disconnected / use keys")
                        return

                    stamp = monotonic()
                    rgb = cv2.cvtColor(cv2.flip(raw, 1), cv2.COLOR_BGR2RGB)
                    height, width = rgb.shape[:2]
                    result = hands.process(rgb)

                    palms = []
                    for hand in result.multi_hand_landmarks or ():
                        palm = read_palm(hand, width, height)
                        if palm is not None:
                            palms.append(palm)

                    # Roles follow the sides of the mirrored preview. Detection
                    # order can change between frames without swapping roles.
                    palms.sort(key=lambda palm: palm.x)
                    image = cv2.resize(rgb, PREVIEW.size).tobytes()
                    self.frame = Frame("Tracking", tuple(palms), image, stamp)

        except Exception as error:
            print(f"Camera error: {error}")
            self.frame = Frame("Tracking unavailable / use keys")
        finally:
            if camera is not None:
                camera.release()

    def close(self):
        self.stop.set()
        self.worker.join(timeout=0.6)


class Controls:
    def __init__(self):
        self.speed_left = True
        self.reset()

    def reset(self):
        self.neutral_y = None
        self.neutral_angle = None
        self.last_frame = None
        self.lose_tracking()
        self.status = "Hold both palms still"

    def lose_tracking(self):
        self.steer = 0.0
        self.drive = 0.0
        self.filtered_y = None
        self.filtered_angle = None
        self.armed = False
        self.samples = []

    def swap(self):
        self.speed_left = not self.speed_left
        self.reset()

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
        if previous is not None and frame.stamp - previous > MAX_FRAME_AGE:
            self.lose_tracking()

        palms = frame.palms
        if len(palms) != 2 or palms[0].x >= 0.49 or palms[1].x <= 0.51:
            self.lose_tracking()
            self.status = "One palm on each side"
            return

        speed_hand, steer_hand = palms if self.speed_left else palms[::-1]
        height = speed_hand.y
        angle = steer_hand.angle

        if self.neutral_y is None:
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

            self.samples.append((frame.stamp, height, angle))
            self.status = "Hold both palms still..."
            if frame.stamp - self.samples[0][0] < CALIBRATION_TIME:
                return

            count = len(self.samples)
            self.neutral_y = sum(s[1] for s in self.samples) / count
            self.neutral_angle = sum(s[2] for s in self.samples) / count
            self.samples.clear()

        # Screen y decreases as the speed hand rises.
        signed_height = self.neutral_y - height
        signed_angle = wrap_degrees(angle - self.neutral_angle)

        if self.filtered_y is None or previous is None:
            self.filtered_y = signed_height
            self.filtered_angle = signed_angle
        else:
            alpha = 1 - math.exp(-(frame.stamp - previous) / SMOOTH_TIME)
            self.filtered_y += alpha * (signed_height - self.filtered_y)
            difference = wrap_degrees(signed_angle - self.filtered_angle)
            self.filtered_angle = wrap_degrees(self.filtered_angle + alpha * difference)

        # After either hand disappears, both controls must return to neutral.
        if not self.armed:
            if abs(self.filtered_y) <= SPEED_DEAD and abs(self.filtered_angle) <= STEER_DEAD:
                self.armed = True
            else:
                self.status = "Return both hands to neutral"
                return

        self.drive = proportional(self.filtered_y, SPEED_DEAD, SPEED_FULL)
        self.steer = proportional(self.filtered_angle, STEER_DEAD, STEER_FULL)
        self.status = "Forward" if self.drive > 0 else "Reverse" if self.drive < 0 else "Brake"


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
        self.name, spawn, self.bay, self.obstacles = LEVELS[index]
        self.space = pm.Space()
        self.car = pm.Body(1, pm.moment_for_box(1, (CAR_LENGTH, CAR_WIDTH)))
        self.car.position = spawn[:2]
        self.car.angle = spawn[2]

        shape = pm.Poly.create_box(self.car, (CAR_LENGTH, CAR_WIDTH), radius=1)
        shape.collision_type = 1
        shape.friction = 0.55
        self.space.add(self.car, shape)

        corners = (LOT.topleft, LOT.topright, LOT.bottomright, LOT.bottomleft)
        for a, b in zip(corners, corners[1:] + corners[:1]):
            wall = pm.Segment(self.space.static_body, a, b, 4)
            wall.collision_type = 2
            wall.friction = 0.65
            self.space.add(wall)

        for x, y, angle in self.obstacles:
            parked = pm.Poly(
                self.space.static_body,
                box_points(x, y, CAR_LENGTH, CAR_WIDTH, angle),
                radius=1,
            )
            parked.collision_type = 2
            parked.friction = 0.65
            self.space.add(parked)

        self.elapsed = 0.0
        self.bumps = 0
        self.last_bump = -1.0
        self.hold = 0.0
        self.done = False
        self.feedback = "Park in the green bay facing the arrow."
        self.space.add_collision_handler(1, 2).post_solve = self.impact

    def impact(self, arbiter, _space, _data):
        if arbiter.total_impulse.length > 7 and self.elapsed - self.last_bump > 0.5:
            self.bumps += 1
            self.last_bump = self.elapsed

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
        car.angular_velocity = steer * speed / 68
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
    pg.draw.line(
        screen, WHITE,
        (PREVIEW.centerx, PREVIEW.top), (PREVIEW.centerx, PREVIEW.bottom - 1),
    )

    def project(x, y):
        return (
            PREVIEW.left + round(x * (PREVIEW.width - 1)),
            PREVIEW.top + round(y * (PREVIEW.height - 1)),
        )

    if controls.neutral_y is not None:
        x1, x2 = (0.0, 0.49) if controls.speed_left else (0.51, 1.0)
        for offset in (-SPEED_DEAD, SPEED_DEAD):
            y = controls.neutral_y + offset
            pg.draw.line(screen, GOLD, project(x1, y), project(x2, y), 2)

    for palm in frame.palms:
        speed_hand = (palm.x < 0.5) == controls.speed_left
        if speed_hand:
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
    text(f"{lot.elapsed:05.1f}s     {lot.bumps} bumps", 540, 77, MUTED)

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

    draw_car(screen, *lot.car.position, lot.car.angle, MINT, player=True)
    text(lot.feedback, 28, 670, MINT if lot.done else MUTED)

    pg.draw.rect(screen, PANEL, (775, 108, 280, 554), border_radius=8)
    text("HAND CONTROLS", 790, 119, MINT, medium)
    draw_preview(screen, frame, controls)
    text("Keyboard driving" if keys_active else controls.status, 792, 343, WHITE)

    speed_side = "LEFT" if controls.speed_left else "RIGHT"
    steer_side = "RIGHT" if controls.speed_left else "LEFT"
    text(f"{speed_side} HAND  /  SPEED", 792, 384, GOLD)
    text("Up to drive, down to reverse", 792, 408)
    text("Rest in the gold band to brake", 792, 428, MUTED)
    draw_meter(screen, 793, 452, 238, drive, GOLD)

    text(f"{steer_side} HAND  /  STEERING", 792, 479, MINT)
    text("Tilt fingertips left or right", 792, 503)
    draw_meter(screen, 793, 530, 238, steer, MINT)

    hover = SWAP_BUTTON.collidepoint(pg.mouse.get_pos())
    pg.draw.rect(screen, "#385449" if hover else "#2b4039", SWAP_BUTTON, border_radius=6)
    pg.draw.rect(screen, MINT, SWAP_BUTTON, width=1, border_radius=6)
    button_label = small.render("Swap hands   [Tab]", True, WHITE)
    screen.blit(button_label, button_label.get_rect(center=SWAP_BUTTON.center))

    text("C recalibrate    R retry    Esc quit", 792, 610, MUTED)
    text("Arrows / WASD     Space brake", 792, 635, MUTED)

    if lot.done:
        shade = pg.Surface(LOT.size, pg.SRCALPHA)
        shade.fill((12, 21, 25, 205))
        screen.blit(shade, LOT.topleft)
        last = lot.index == len(LEVELS) - 1
        text("ALL LOTS CLEARED" if last else "PARKED!", 132, 278, MINT, title)
        text(f"{lot.elapsed:.1f} seconds    {lot.bumps} bumps", 137, 348, WHITE, medium)
        if last:
            text(f"{total_bumps + lot.bumps} bumps across all lots", 137, 389, MUTED)
        text("Enter to play again" if last else "Enter for the next lot", 137, 434, GOLD)


def main():
    parser = argparse.ArgumentParser(description="Hand-controlled parking game")
    parser.add_argument("--camera", type=int, default=0, help="webcam index")
    parser.add_argument("--no-camera", action="store_true", help="keyboard controls only")
    args = parser.parse_args()

    pg.display.init()
    pg.font.init()
    screen = pg.display.set_mode((WIDTH, HEIGHT))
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
                    if event.key == pg.K_TAB:
                        controls.swap()
                    if event.key == pg.K_c:
                        controls.reset()
                    if event.key == pg.K_r:
                        lot = ParkingLot(lot.index)
                    if event.key == pg.K_RETURN and lot.done:
                        next_index = (lot.index + 1) % len(LEVELS)
                        total_bumps = total_bumps + lot.bumps if next_index else 0
                        lot = ParkingLot(next_index)

            frame = camera.frame if camera is not None else keyboard_frame
            controls.update(frame, monotonic())

            keys = pg.key.get_pressed()
            left = keys[pg.K_LEFT] or keys[pg.K_a]
            right = keys[pg.K_RIGHT] or keys[pg.K_d]
            forward = keys[pg.K_UP] or keys[pg.K_w]
            reverse = keys[pg.K_DOWN] or keys[pg.K_s]
            brake = keys[pg.K_SPACE]
            keys_active = any((left, right, forward, reverse, brake))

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