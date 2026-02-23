import cv2
import mediapipe as mp
import numpy as np
import moderngl
import glfw

# -------- MediaPipe --------
mp_hands = mp.solutions.hands
hands = mp_hands.Hands(max_num_hands=1)

# -------- OpenGL --------
if not glfw.init():
    raise Exception("GLFW init failed")

window = glfw.create_window(900, 700, "Finger Reactive Particles", None, None)
glfw.make_context_current(window)
ctx = moderngl.create_context()

NUM_PARTICLES = 3000

positions = np.random.uniform(-0.8, 0.8, (NUM_PARTICLES, 2)).astype("f4")
velocities = (np.random.rand(NUM_PARTICLES, 2) - 0.5).astype("f4") * 0.001
rest_positions = positions.copy()

vbo = ctx.buffer(positions.tobytes())

# ── ONLY change from ChatGPT: added color_mode uniform for glow color ──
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
        uniform float color_mode;
        out vec4 fragColor;
        void main() {
            vec3 cold = vec3(0.3, 0.5, 1.0);
            vec3 hot  = vec3(1.0, 0.6, 0.2);
            vec3 col  = mix(cold, hot, color_mode);
            fragColor = vec4(col, 1.0);
        }
    """
)

vao = ctx.simple_vertex_array(prog, vbo, "in_pos")

cap = cv2.VideoCapture(0)

finger_pos = None
z_depth = 0.0
color_mode = 0.5
frames_since_hand = 0
HAND_LEAVE_FRAMES = 40
FINGERTIP_IDS = [4, 8, 12, 16, 20]

while not glfw.window_should_close(window):

    glfw.poll_events()

    if glfw.get_key(window, glfw.KEY_ESCAPE) == glfw.PRESS:
        glfw.set_window_should_close(window, True)

    # ---- Camera ----
    ret, frame = cap.read()
    if ret:
        frame = cv2.flip(frame, 1)
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = hands.process(rgb)

        if results.multi_hand_landmarks:
            frames_since_hand = 0
            hand = results.multi_hand_landmarks[0]

            # all 5 fingertips
            fingertips = []
            for fid in FINGERTIP_IDS:
                lm = hand.landmark[fid]
                fingertips.append(np.array([
                    (lm.x - 0.5) * 2.0,
                    (0.5 - lm.y) * 2.0
                ], dtype="f4"))

            index_tip = hand.landmark[8]
            z_depth = float(index_tip.z)
            finger_pos = fingertips[1]  # index tip as primary
        else:
            frames_since_hand += 1
            finger_pos = None
            fingertips = []

    # ---- Rest pull (smooth idle return) ----
    t = min(frames_since_hand / HAND_LEAVE_FRAMES, 1.0)
    rest_strength = 0.00015 + t * 0.002
    velocities += (rest_positions - positions) * rest_strength

    # ---- Particle Motion ----
    velocities *= 0.999
    positions += velocities

    # ---- Finger Interaction ----
    if finger_pos is not None:
        collapse_strength = np.clip(-z_depth * 5.0, 0.0, 3.0)

        # color shift
        target_color = 0.0 if collapse_strength > 0.1 else 1.0
        color_mode += (target_color - color_mode) * 0.05

        if fingertips:
            total_force = np.zeros_like(positions)
            for fpos in fingertips:
                direction = fpos - positions
                distance = np.linalg.norm(direction, axis=1, keepdims=True) + 0.001

                # min collapse radius guard
                too_close = (distance < 0.18).squeeze()
                outside = ~too_close

                f = np.zeros_like(positions)
                if outside.any():
                    f[outside] = direction[outside] / distance[outside] * collapse_strength * 0.002
                if too_close.any():
                    # push back out
                    f[too_close] = -(direction[too_close] / distance[too_close]) * 0.002

                total_force += f

            velocities += total_force / len(fingertips)

    # velocity cap
    speed = np.linalg.norm(velocities, axis=1, keepdims=True)
    too_fast = (speed > 0.015).squeeze()
    if too_fast.any():
        velocities[too_fast] = velocities[too_fast] / speed[too_fast] * 0.015

    # soft boundary
    for axis in range(2):
        over  = positions[:, axis] >  0.95
        under = positions[:, axis] < -0.95
        velocities[over,  axis] *= -0.3
        velocities[under, axis] *= -0.3
    positions = np.clip(positions, -0.95, 0.95)

    # ---- Render — EXACT ChatGPT pattern ----
    ctx.clear(0, 0, 0)
    prog["color_mode"] = float(color_mode)
    vbo.write(positions.astype("f4").tobytes())
    vao.render(moderngl.POINTS)
    glfw.swap_buffers(window)

cap.release()
glfw.terminate()