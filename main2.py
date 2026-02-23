#WELCOME TO OPEN CV !!!!! THIS IS MY FIRST BRANCH

import cv2
import mediapipe as mp
import numpy as np
import moderngl
import glfw

# -------- MediaPipe --------
mp_hands = mp.solutions.hands
hands = mp_hands.Hands(
    max_num_hands=1,
    min_detection_confidence=0.7,
    min_tracking_confidence=0.7
)

# -------- GLFW + OpenGL --------
if not glfw.init():
    raise Exception("GLFW init failed")

WIDTH, HEIGHT = 900, 700
window = glfw.create_window(WIDTH, HEIGHT, "Finger Reactive Particles", None, None)
glfw.make_context_current(window)
ctx = moderngl.create_context()

NUM_PARTICLES = 5000

# Particles scattered across screen at start
positions  = np.random.uniform(-0.7, 0.7, (NUM_PARTICLES, 2)).astype("f4")
velocities = (np.random.rand(NUM_PARTICLES, 2) - 0.5).astype("f4") * 0.001

# Each particle has a home it slowly drifts back to
rest_positions = positions.copy()

# ---- Use EXACT same VAO pattern as the working ChatGPT code ----
vbo = ctx.buffer(positions.tobytes())

prog = ctx.program(
    vertex_shader="""
        #version 330
        in vec2 in_pos;
        void main() {
            gl_Position = vec4(in_pos, 0.0, 1.0);
            gl_PointSize = 3.0;
        }
    """,
    fragment_shader="""
        #version 330
        out vec4 fragColor;
        void main() {
            fragColor = vec4(0.5, 0.8, 1.0, 1.0);
        }
    """
)

# Keep exact same vao creation as ChatGPT (it worked)
vao = ctx.simple_vertex_array(prog, vbo, "in_pos")

cap = cv2.VideoCapture(0)

finger_pos = None
z_depth    = 0.0

# ---- Tuning knobs ----
DAMPING           = 0.92    # increased — particles feel more alive/dynamic
REST_PULL         = 0.0002  # how strongly particles drift back to rest
EXPAND_STRENGTH   = 0.055   # increased — snappier expand
COLLAPSE_STRENGTH = 0.040   # increased — snappier collapse
INFLUENCE_RADIUS  = 0.8     # larger — whole screen reacts
MAX_VELOCITY      = 0.022   # raised — allows faster movement but still capped
BOUNDARY          = 0.92
MIN_COLLAPSE_RADIUS = 0.18   # particles never cluster tighter than this radius around finger
Z_FLIP            = 1       # set to -1 if expand/collapse feels backward

while not glfw.window_should_close(window):

    glfw.poll_events()

    if glfw.get_key(window, glfw.KEY_ESCAPE) == glfw.PRESS:
        glfw.set_window_should_close(window, True)

    # ---- Camera + MediaPipe ----
    ret, frame = cap.read()
    if ret:
        frame   = cv2.flip(frame, 1)
        rgb     = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = hands.process(rgb)

        if results.multi_hand_landmarks:
            hand = results.multi_hand_landmarks[0]
            tip  = hand.landmark[8]  # index finger tip

            fx = (tip.x - 0.5) * 2.0
            fy = (0.5 - tip.y) * 2.0
            finger_pos = np.array([fx, fy], dtype="f4")

            # Z_FLIP=1 normal, change to -1 above if behavior still feels inverted
            z_depth = float(tip.z) * Z_FLIP
        else:
            finger_pos = None

    # ---- Physics ----

    # 1. Gentle drift back to rest position
    velocities += (rest_positions - positions) * REST_PULL

    # 2. Finger interaction
    if finger_pos is not None:
        diff     = positions - finger_pos   # vector FROM finger TO particle
        distance = np.linalg.norm(diff, axis=1, keepdims=True) + 1e-6
        unit_dir = diff / distance

        # Falloff: particles closer to finger feel more force
        falloff = np.clip(1.0 - distance / INFLUENCE_RADIUS, 0.0, 1.0)

        # proximity: +1 = close to camera (expand), -1 = far (collapse)
        proximity = float(np.clip(z_depth * 8.0, -1.0, 1.0))

        if proximity >= 0:
            # EXPAND MODE: push particles AWAY from finger XY
            force = unit_dir * EXPAND_STRENGTH * proximity * falloff
        else:
            # COLLAPSE MODE: pull toward finger XY so left/right movement works
            to_finger = finger_pos - positions
            to_finger_dist = np.linalg.norm(to_finger, axis=1, keepdims=True) + 1e-6

            # --- Minimum spread guard ---
            # Particles already within MIN_COLLAPSE_RADIUS of finger get zero pull
            # This keeps them visible as a cluster, never a single pixel
            too_close = (to_finger_dist < MIN_COLLAPSE_RADIUS).squeeze()

            force = np.zeros_like(positions)

            # Base collapse + tracking for particles OUTSIDE min radius
            outside = ~too_close
            if outside.any():
                force[outside] = (
                    -unit_dir[outside] * COLLAPSE_STRENGTH * abs(proximity) * falloff[outside]
                    + (to_finger[outside] / to_finger_dist[outside]) * COLLAPSE_STRENGTH * 0.6 * abs(proximity)
                )

            # Particles inside min radius: gently push them back OUT to MIN_COLLAPSE_RADIUS
            if too_close.any():
                # Push outward from finger so they orbit/hover at min radius
                force[too_close] = unit_dir[too_close] * COLLAPSE_STRENGTH * 0.4
        velocities += force

    # 3. Damping every frame — kills residual collision energy
    velocities *= DAMPING

    # 4. Hard velocity cap — absolutely prevents explosive blowup
    speed    = np.linalg.norm(velocities, axis=1, keepdims=True)
    too_fast = (speed > MAX_VELOCITY).squeeze()
    if too_fast.any():
        velocities[too_fast] = (
            velocities[too_fast] / speed[too_fast] * MAX_VELOCITY
        )

    # 5. Move particles
    positions += velocities

    # 6. Soft bounce at boundary (lose 70% energy on wall hit)
    for axis in range(2):
        over  = positions[:, axis] >  BOUNDARY
        under = positions[:, axis] < -BOUNDARY
        velocities[over,  axis] *= -0.3
        velocities[under, axis] *= -0.3
        positions[:, axis] = np.clip(positions[:, axis], -BOUNDARY, BOUNDARY)

    # ---- Render (same pattern as working ChatGPT code) ----
    ctx.clear(0.0, 0.0, 0.0)
    vbo.write(positions.astype("f4").tobytes())
    vao.render(moderngl.POINTS)
    glfw.swap_buffers(window)

cap.release()
hands.close()
glfw.terminate()