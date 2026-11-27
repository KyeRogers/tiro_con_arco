from dataclasses import dataclass
import math
from pathlib import Path
import random
import time
from urllib.request import urlretrieve

import cv2
import mediapipe as mp

import pygame
import pymunk


WIDTH, HEIGHT = 800, 800
GRAVITY = 240.0  # Screen pixels per second squared
IMPACT_SECONDS = 1.0

MODEL_PATH = Path(__file__).with_name("hand_landmarker.task")
MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/hand_landmarker/"
    "hand_landmarker/float16/1/hand_landmarker.task"
)
CAMERA_INDEX = 0
PINCH_CLOSE = 0.30
PINCH_OPEN = 0.48
FULL_DRAW_SHRINK = 0.32
ARROW_COLLISION = 1
TARGET_COLLISION = 2

CREAM = (245, 239, 219)
GOLD = (255, 195, 76)
DARK = (26, 44, 48)

GRIP = (535, 699)
TARGET_CENTER = (400, 352)
TARGET_DEPTH = 25
# At full draw, a level, centered pose lands at the bullseye.
REST_AIM = (TARGET_CENTER[0], TARGET_CENTER[1] - 0.5 * GRAVITY * (TARGET_DEPTH / 60) ** 2)
AIM_PIXELS_PER_PALM = 240



@dataclass
class Target:
    center: tuple[int, int]
    depth: int
    radius: int

    def points_at(self, position):
        distance = math.dist(self.center, position)
        if distance <= self.radius / 4:
            return 10
        if distance <= self.radius / 2:
            return 5
        if distance <= self.radius:
            return 2
        return 0


@dataclass
class Shot:
    start: pygame.Vector2
    arrow_length: float
    aim: pygame.Vector2
    released_at: float
    speed: float
    depth: int

    @property
    def flight_time(self):
        return self.depth / self.speed

    def position_at(self, elapsed):
        progress = elapsed / self.flight_time
        position = self.start.lerp(self.aim, progress)
        position.y += 0.5 * GRAVITY * elapsed ** 2
        return position

    def direction_at(self, elapsed):
        velocity = (self.aim - self.start) / self.flight_time
        velocity.y += GRAVITY * elapsed
        if velocity.length_squared() == 0:
            return pygame.Vector2(0, -1)
        return velocity.normalize()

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
    x, y = target.center
    ground_y = max(624 - target.depth * 3, y + target.radius + 22)
    pygame.draw.line(screen, (60, 48, 39), (x, y), (x, ground_y), 7)

    for scale, color in ((1, CREAM), (0.5, (215, 78, 68)), (0.25, GOLD)):
        pygame.draw.circle(screen, color, target.center, round(target.radius * scale))


def palm_sample(hand, aspect):
    """Return palm center, apparent size, roll, and normalized pinch gap."""
    palm = [pygame.Vector2((1 - hand[i].x) * aspect, hand[i].y)
            for i in (0, 5, 9, 13, 17)]
    wrist, index, middle, _, little = palm
    # The center of the palm moves less than the fingers during pinch and roll.
    center = wrist.lerp(middle, 0.52)
    scale = (
        wrist.distance_to(index) + wrist.distance_to(middle)
        + wrist.distance_to(little) + index.distance_to(little)
    ) / 4
    if scale < 0.008:
        return None
    axis = middle - wrist
    roll = math.atan2(-axis.x, -axis.y) if axis.length() > 0.018 else None
    # The limb outline looks the same after half a turn.
    if roll is not None:
        roll = (roll + math.pi / 2) % math.pi - math.pi / 2
    thumb, fingertip = hand[4], hand[8]
    gap = math.hypot((thumb.x - fingertip.x) * aspect, thumb.y - fingertip.y)
    return center, scale, roll, gap / scale


class OneHandDraw:
    def __init__(self):
        self.aim = pygame.Vector2(REST_AIM)
        self.roll = 0.0
        self.cancel()

    def cancel(self):
        self.side = None
        self.ready_sides = set()
        self.anchor = None
        self.start_scale = 0.0
        self.filtered_scale = 0.0
        self.open_frames = 0
        self.charge = 0.0

    def update(self, left, right, aspect, can_draw):
        """Return a frozen (aim, charge, roll) only when a pinch opens."""
        if not can_draw:
            self.cancel()
            return None

        visible = {"Right": right, "Left": left}
        if self.side is None:
            for side, hand in visible.items():
                sample = palm_sample(hand, aspect) if hand is not None else None
                if sample is None:
                    self.ready_sides.discard(side)
                    continue
                center, scale, roll, gap = sample
                if gap >= PINCH_OPEN:
                    self.ready_sides.add(side)
                elif gap <= PINCH_CLOSE and side in self.ready_sides:
                    self.side = side
                    self.anchor = center
                    self.start_scale = self.filtered_scale = scale
                    self.aim = pygame.Vector2(REST_AIM)
                    self.roll = 0.0 if roll is None else roll
                    break
            return None

        hand = visible[self.side]
        sample = palm_sample(hand, aspect) if hand is not None else None
        if sample is None:
            self.cancel()
            return None
        center, scale, roll, gap = sample

        # Keep the last drawn pose as the fingers open.
        if gap >= PINCH_OPEN:
            self.open_frames += 1
            if self.open_frames >= 2:
                shot_pose = self.aim.copy(), self.charge, self.roll
                self.cancel()
                return shot_pose
            return None

        self.open_frames = 0
        # Normalize to the hand's size at grab. Farther hands need less travel.
        shift = (center - self.anchor) * (AIM_PIXELS_PER_PALM / max(self.start_scale, 0.045))
        # The hand steers the nock, so the arrow tip moves the other way.
        aim = pygame.Vector2(
            max(85, min(WIDTH - 85, REST_AIM[0] - shift.x)),
            max(136, min(580, REST_AIM[1] - shift.y)),
        )
        self.aim = self.aim.lerp(aim, 0.56)

        if roll is not None:
            tilt_delta = (roll - self.roll + math.pi / 2) % math.pi - math.pi / 2
            self.roll += 0.30 * tilt_delta
        self.filtered_scale += 0.33 * (scale - self.filtered_scale)
        shrink = 1 - self.filtered_scale / self.start_scale
        self.charge = max(0.0, min(1.0, (shrink - 0.025) / (FULL_DRAW_SHRINK - 0.025)))
        return None


def track_hands(camera, landmarker, previous_timestamp):
    ok, frame = camera.read()
    if not ok:
        return None, None, 1.0, previous_timestamp, None

    height, width = frame.shape[:2]
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
    timestamp = max(previous_timestamp + 1, time.monotonic_ns() // 1_000_000)
    result = landmarker.detect_for_video(image, timestamp)

    hands = {}
    scores = {}
    for categories, landmarks in zip(result.handedness, result.hand_landmarks):
        if categories:
            label = categories[0].category_name
            score = categories[0].score
            if score >= 0.60 and score > scores.get(label, 0):
                hands[label] = landmarks
                scores[label] = score

    return hands.get("Left"), hands.get("Right"), width / height, timestamp, rgb


def draw_camera_preview(screen, font, rgb, left, right, active_side):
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
    for hand, label, color in (
        (left, "Left", (86, 235, 220)), (right, "Right", GOLD),
    ):
        if hand is None:
            continue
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
        text = font.render(label + (" *" if label == active_side else ""), True, color, DARK)
        label_x = max(image_x, min(wrist_x, image_x + image_width - text.get_width()))
        label_y = max(image_y, min(wrist_y + 5, image_y + image_height - text.get_height()))
        screen.blit(text, (label_x, label_y))


def main():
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
    camera = cv2.VideoCapture(CAMERA_INDEX)
    try:
        if not camera.isOpened():
            raise SystemExit("Could not open the webcam. Check permissions and CAMERA_INDEX.")
        camera.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        camera.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
        with mp.tasks.vision.HandLandmarker.create_from_options(options) as landmarker:
            pygame.init()
            try:
                run_game(camera, landmarker)
            finally:
                pygame.quit()
    finally:
        camera.release()


def run_game(camera, landmarker):
    screen = pygame.display.set_mode((WIDTH, HEIGHT))
    pygame.display.set_caption("First-Person Archery")
    pygame.mouse.set_visible(False)
    clock = pygame.time.Clock()
    font = pygame.font.Font(None, 29)
    preview_font = pygame.font.Font(None, 20)

    def label(text, position, color=CREAM):
        screen.blit(font.render(text, True, color), position)

    # Check contact in the screen plane only once the arrow reaches target depth.
    space = pymunk.Space()
    target_contact = False

    def on_target_hit(arbiter, collision_space, data):
        nonlocal target_contact
        target_contact = True

    space.on_collision(ARROW_COLLISION, TARGET_COLLISION, begin=on_target_hit)

    def points_for_impact(target, impact):
        nonlocal target_contact
        target_contact = False

        target_shape = pymunk.Circle(space.static_body, target.radius, target.center)
        target_shape.collision_type = TARGET_COLLISION
        target_shape.sensor = True

        arrow_body = pymunk.Body(1, 1)
        arrow_body.position = (impact.x, impact.y)
        arrow_shape = pymunk.Circle(arrow_body, 1)
        arrow_shape.collision_type = ARROW_COLLISION

        space.add(target_shape, arrow_body, arrow_shape)
        space.step(1 / 60)
        space.remove(arrow_shape, arrow_body, target_shape)

        # Use the tip position to choose the scoring ring.
        return target.points_at(impact) if target_contact else 0

    target = Target(TARGET_CENTER, TARGET_DEPTH, 46)
    controls = OneHandDraw()
    timestamp = -1
    shot = impact = stuck_rear = None
    ready_at = 0.0
    score = shots = 0
    feedback = ""
    running = True

    while running:
        left, right, aspect, timestamp, rgb = track_hands(camera, landmarker, timestamp)
        now = pygame.time.get_ticks() / 1000

        for event in pygame.event.get():
            if event.type == pygame.QUIT or (
                event.type == pygame.KEYDOWN and event.key == pygame.K_ESCAPE
            ):
                running = False
            elif event.type == pygame.KEYDOWN and event.key == pygame.K_r:
                controls = OneHandDraw()
                shot = impact = stuck_rear = None
                score = shots = 0
                ready_at = 0.0
                feedback = ""

        if shot is not None and now - shot.released_at >= shot.flight_time:
            impact = shot.position_at(shot.flight_time)
            points = points_for_impact(target, impact)
            score += points
            feedback = f"+{points} points" if points else "Miss"
            if points:
                stuck_rear = impact - shot.direction_at(shot.flight_time) * 24
            shot = None
            ready_at = now + 1.0

        ready = running and shot is None and now >= ready_at
        released = controls.update(left, right, aspect, ready)
        if released is not None:
            aim, charge, roll = released
            _, rear, tip = project_bow(aim, charge, roll)
            shot = Shot(tip, tip.distance_to(rear), aim, now, 30 + 30 * charge, target.depth)
            shots += 1
            impact = stuck_rear = None
            feedback = ""

        screen.fill((130, 169, 173))
        pygame.draw.rect(screen, (61, 104, 90), (0, 235, WIDTH, HEIGHT - 235))
        pygame.draw.polygon(
            screen, (97, 124, 96), [(92, 800), (351, 235), (449, 235), (708, 800)]
        )
        pygame.draw.rect(screen, DARK, (0, 0, WIDTH, 130))
        label("FIRST-PERSON ARCHERY", (24, 15), GOLD)
        label(f"Score {score}   |   Shots {shots}   |   Target {target.depth} units", (24, 44))
        label("Pinch to grab. Pull away to draw. Move to aim. Open to shoot.", (24, 74))
        label("Tilt your palm to roll the bow.   R resets.   Esc quits.", (24, 101))

        draw_target(screen, target)
        if shot is not None:
            elapsed = min(now - shot.released_at, shot.flight_time)
            progress = elapsed / shot.flight_time
            tip = shot.position_at(elapsed)
            length = shot.arrow_length * (1 - progress) + 24 * progress
            draw_arrow(screen, tip - shot.direction_at(elapsed) * length, tip, 3)
        elif impact is not None:
            if stuck_rear is not None:
                draw_arrow(screen, stuck_rear, impact, 2)
            else:
                pygame.draw.circle(screen, DARK, impact, 5, 2)
            label(feedback, (24, 147), DARK)

        aiming = controls.side is not None
        aim = controls.aim if aiming or not ready else REST_AIM
        roll = controls.roll if aiming or not ready else 0.0
        charge = controls.charge
        draw_bow(screen, project_bow(aim, charge, roll), aiming)

        status = "DRAW POWER"
        if not aiming:
            status = "ARROW IN FLIGHT" if shot is not None else (
                "OPEN HAND, THEN PINCH" if ready else "RELOADING"
            )
        label(status, (24, 716))
        pygame.draw.rect(screen, DARK, (24, 748, 210, 14), border_radius=5)
        if charge > 0:
            pygame.draw.rect(screen, GOLD, (24, 748, max(1, round(210 * charge)), 14), border_radius=5)

        draw_camera_preview(screen, preview_font, rgb, left, right, controls.side)
        pygame.display.flip()
        clock.tick(60)


if __name__ == "__main__":
    main()
