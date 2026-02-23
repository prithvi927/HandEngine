import moderngl, glfw, numpy as np

glfw.init()
win = glfw.create_window(400, 400, "test", None, None)
glfw.make_context_current(win)
ctx = moderngl.create_context()

vbo = ctx.buffer(np.array([0.0, 0.0], dtype="f4").tobytes())
prog = ctx.program(
    vertex_shader="""
        #version 330
        in vec2 in_pos;
        void main() { gl_Position = vec4(in_pos, 0.0, 1.0); gl_PointSize = 20.0; }
    """,
    fragment_shader="""
        #version 330
        out vec4 f; void main() { f = vec4(1.0); }
    """
)
vao = ctx.simple_vertex_array(prog, vbo, "in_pos")

import time
t = time.time()
while time.time() - t < 3:
    glfw.poll_events()
    ctx.clear(0,0,0)
    vao.render(moderngl.POINTS)
    glfw.swap_buffers(win)

glfw.terminate()