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
            fragColor = vec4(1.0);
        }
    """
)

vao = ctx.simple_vertex_array(prog, vbo, "in_pos")

cap = cv2.VideoCapture(0)

finger_pos = None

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
            hand = results.multi_hand_landmarks[0]
            index_tip = hand.landmark[8]
            current_z = index_tip.z

            x = (index_tip.x - 0.5) * 2
            y = (0.5 - index_tip.y) * 2
            finger_pos = np.array([x, y], dtype="f4")
        else:
            finger_pos = None

    # ---- Particle Motion (natural floating) ----
    velocities *= 0.999
    positions += velocities

    # ---- Finger Interaction (only when close) ----
    if finger_pos is not None:

    # use z-depth for collapse strength
        z_value = index_tip.z   # MediaPipe depth
        collapse_strength = np.clip(-z_value * 5.0, 0.0, 3.0)

        direction = finger_pos - positions
        distance = np.linalg.norm(direction, axis=1, keepdims=True) + 0.001

    # attraction increases when hand comes closer
        force = direction * collapse_strength * 0.002

        velocities += force

    # keep particles inside screen
    positions = np.clip(positions, -1, 1)

    # ---- Render ----
    ctx.clear(0, 0, 0)
    vbo.write(positions.astype("f4").tobytes())
    vao.render(moderngl.POINTS)
    glfw.swap_buffers(window)

cap.release()
glfw.terminate()