import pygame
import numpy as np
import time


type Coord = tuple[int, int]


# Configuration
WINDOW_SIZE = 1000
FPS = 15
DENSITY_RENDER_SCALE = 1.0

N = 48
GAUSS_SEIDEL_ITER = 10
VISC = 0.01
DIFF = 0.0001
DENSITY_INJECT = 100
VELOCITY_INJECT = 100
RADIUS = 5

# Execution times for performance benchmarking
t_diffuse: list[float] = []
t_advect:  list[float] = []
t_project: list[float] = []


def screen_to_grid(x: Coord) -> Coord:
    cell_w = WINDOW_SIZE / N
    return int(x[0] / cell_w), int(x[1] / cell_w)


def render_density(d: np.ndarray) -> pygame.Surface:
    dens = d[1:N+1, 1:N+1]  # (N, N)

    # Ensure [0, 1]
    norm_dens = np.clip(dens * DENSITY_RENDER_SCALE, 0.0, 1.0)

    # [0, 1] -> [0, 255]
    rgb = np.stack([norm_dens, norm_dens, norm_dens], axis=2)
    rgb = (rgb * 255).astype(np.uint8)

    return pygame.surfarray.make_surface(rgb)


def gauss_seidel(b: int, x: np.ndarray, x0: np.ndarray, a: float, c: float, iter: int = GAUSS_SEIDEL_ITER) -> None:
    for _ in range(iter):
        for i in range(1, N + 1):
            for j in range(1, N + 1):
                x[i, j] = (x0[i, j] + a * (x[i-1, j] + x[i+1, j] + x[i, j-1] + x[i, j+1])) / c
        set_bnd(b, x)


def set_bnd(b: int, x: np.ndarray) -> None:
    if b == 1:
        x[0, 1:N+1]   = -x[1, 1:N+1]
        x[N+1, 1:N+1] = -x[N, 1:N+1]
        x[1:N+1, 0]   = x[1:N+1, 1]
        x[1:N+1, N+1] = x[1:N+1, N]
    elif b == 2:
        x[0, 1:N+1]   = x[1, 1:N+1]
        x[N+1, 1:N+1] = x[N, 1:N+1]
        x[1:N+1, 0]   = -x[1:N+1, 1]
        x[1:N+1, N+1] = -x[1:N+1, N]
    else:
        x[0, 1:N+1]   = x[1, 1:N+1]
        x[N+1, 1:N+1] = x[N, 1:N+1]
        x[1:N+1, 0]   = x[1:N+1, 1]
        x[1:N+1, N+1] = x[1:N+1, N]

    # Corners
    x[0, 0]     = 0.5 * (x[1, 0] + x[0, 1])
    x[0, N+1]   = 0.5 * (x[1, N+1] + x[0, N])
    x[N+1, 0]   = 0.5 * (x[N, 0] + x[N+1, 1])
    x[N+1, N+1] = 0.5 * (x[N, N+1] + x[N+1, N])


def add_source(x: np.ndarray, s: np.ndarray, dt: float) -> None:
    x += dt * s


def diffuse(b: int, x: np.ndarray, x0: np.ndarray, diff: float, dt: float) -> None:
    s_time = time.perf_counter()

    a = dt * diff * N * N
    gauss_seidel(b, x, x0, a, 1 + 4 * a)

    t_diffuse.append(time.perf_counter() - s_time)


def project(u: np.ndarray, v: np.ndarray, p: np.ndarray, div: np.ndarray) -> None:
    s_time = time.perf_counter()

    # Compute divergence
    h = 1.0 / N
    div[1:N+1, 1:N+1] = -0.5 * h * (
        (u[2:N+2, 1:N+1] - u[0:N, 1:N+1]) +
        (v[1:N+1, 2:N+2] - v[1:N+1, 0:N])
    )

    # Initialize pressure field
    p[1:N+1, 1:N+1] = 0

    set_bnd(0, div)
    set_bnd(0, p)

    # Solve Poisson equation to get the pressure
    gauss_seidel(0, p, div, 1.0, 4.0)

    # Subtract pressure gradient
    u[1:N+1, 1:N+1] -= 0.5 * (p[2:N+2, 1:N+1] - p[0:N, 1:N+1]) / h
    v[1:N+1, 1:N+1] -= 0.5 * (p[1:N+1, 2:N+2] - p[1:N+1, 0:N]) / h

    set_bnd(1, u)
    set_bnd(2, v)

    t_project.append(time.perf_counter() - s_time)


def advect(b: int, d: np.ndarray, d0: np.ndarray, u: np.ndarray, v: np.ndarray, dt: float) -> None:
    s_time = time.perf_counter()

    dt0 = dt * N

    # Indices
    I, J = np.meshgrid(
        np.arange(1, N+1),
        np.arange(1, N+1),
        indexing='ij'
    )

    # Backtrace
    X = I - dt0 * u[1:N+1, 1:N+1]
    Y = J - dt0 * v[1:N+1, 1:N+1]

    # Clip to stay in bounds
    X = np.clip(X, 0.5, N + 0.5)
    Y = np.clip(Y, 0.5, N + 0.5)

    # Neighbors
    I0 = X.astype(np.int32)
    J0 = Y.astype(np.int32)
    I1 = I0 + 1
    J1 = J0 + 1

    # Interpolation weights
    S1 = X - I0
    S0 = 1.0 - S1
    T1 = Y - J0
    T0 = 1.0 - T1

    # The actual interpolation
    d[1:N+1, 1:N+1] = (
        S0 * (T0 * d0[I0, J0] + T1 * d0[I0, J1]) +
        S1 * (T0 * d0[I1, J0] + T1 * d0[I1, J1])
    )

    set_bnd(b, d)

    t_advect.append(time.perf_counter() - s_time)


def density_step(x: np.ndarray, x0: np.ndarray, u: np.ndarray, v: np.ndarray, diff: float, dt: float) -> None:
    add_source(x, x0, dt)
    diffuse(0, x0, x, diff, dt)
    advect(0, x, x0, u, v, dt)


def velocity_step(u: np.ndarray, v: np.ndarray, u0: np.ndarray, v0: np.ndarray, visc: float, dt: float) -> None:
    add_source(u, u0, dt)
    add_source(v, v0, dt)

    diffuse(1, u0, u, visc, dt)
    diffuse(2, v0, v, visc, dt)
    # project(u0, v0, u, v)  # Is this needed?

    advect(1, u, u0, u0, v0, dt)
    advect(2, v, v0, u0, v0, dt)
    project(u, v, u0, v0)


def main() -> None:
    pygame.init()

    screen = pygame.display.set_mode(size=(WINDOW_SIZE, WINDOW_SIZE))
    pygame.display.set_caption("Fluid Simulator")
    clock = pygame.time.Clock()

    running = True
    mouse_down = False

    shape = (N + 2, N + 2)
    u = np.zeros(shape, dtype=np.float32)
    u_prev = np.zeros(shape, dtype=np.float32)

    v = np.zeros(shape, dtype=np.float32)
    v_prev = np.zeros(shape, dtype=np.float32)

    density = np.zeros(shape, dtype=np.float32)
    density_prev = np.zeros(shape, dtype=np.float32)

    while running:
        dt = clock.tick(FPS) / 1000.0

        u_prev.fill(0.0)
        v_prev.fill(0.0)
        density_prev.fill(0.0)

        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                running = False

            elif event.type == pygame.MOUSEBUTTONDOWN:
                if event.button == 1:
                    mouse_down = True

            elif event.type == pygame.MOUSEBUTTONUP:
                if event.button == 1:
                    mouse_down = False

            elif event.type == pygame.MOUSEMOTION and mouse_down:
                dx, dy = event.rel
                x, y = screen_to_grid(event.pos)

                # Inject density and force over an area around the mouse
                area = (RADIUS * 2 + 1)**2
                for i in range(max(1, x - RADIUS), min(N + 1, x + RADIUS + 1)):
                    for j in range(max(1, y - RADIUS), min(N + 1, y + RADIUS + 1)):
                        dx_ = i - x
                        dy_ = j - y

                        if dx_ * dx_ + dy_ * dy_ <= RADIUS * RADIUS:
                            density_prev[i, j] += DENSITY_INJECT / area
                            u_prev[i, j] += VELOCITY_INJECT * dx * (N / WINDOW_SIZE)
                            v_prev[i, j] += VELOCITY_INJECT * dy * (N / WINDOW_SIZE)

        # Field update steps
        velocity_step(u, v, u_prev, v_prev, VISC, dt)
        density_step(density, density_prev, u, v, DIFF, dt)

        surface = render_density(density)
        surface = pygame.transform.scale(surface, (WINDOW_SIZE, WINDOW_SIZE))

        screen.fill((0, 0, 0))
        screen.blit(surface, (0, 0))
        pygame.display.flip()

    print(
        f"Statistics: Function Times\n" +
        f"    diffuse:    {np.mean(t_diffuse)}\n" +
        f"    advect:     {np.mean(t_advect)}\n" +
        f"    project:    {np.mean(t_project)}\n"
    )

    pygame.quit()


if __name__ == "__main__":
    main()
