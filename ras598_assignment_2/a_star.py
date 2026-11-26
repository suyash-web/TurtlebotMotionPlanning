import heapq
import math

neighbors = [
    ( 1,  0, 1.0   ),# r
    (-1,  0, 1.0   ),# l
    ( 0,  1, 1.0   ),# d
    ( 0, -1, 1.0   ),# up
    ( 1,  1, 1.4142),# diag
    ( 1, -1, 1.4142),
    (-1,  1, 1.4142),
    (-1, -1, 1.4142),
]

# euclidean
def heuristic(a, b):
    return math.hypot(b[0] - a[0], b[1] - a[1])

def astar(grid, start, goal):
    rows, cols = grid.shape

    if start == goal:
        return [start]

    g_score = {start: 0.0}
    came_from = {start: None}
    h_start = heuristic(start, goal)
    open_heap = [(h_start, h_start, start)]

    while open_heap:
        f_cur, _, current = heapq.heappop(open_heap)

        if current == goal:
            return reconstruct(came_from, goal)

        if f_cur > g_score.get(current, float("inf")) + heuristic(current, goal):
            continue

        cx, cy = current
        for dx, dy, move_cost in neighbors:
            nx, ny = cx + dx, cy + dy
            neighbor = (nx, ny)

            if not in_bounds(neighbor, rows, cols):
                continue
            if grid[ny, nx] == 1:
                continue

            tentative_g = g_score[current] + move_cost
            if tentative_g < g_score.get(neighbor, float("inf")):
                g_score[neighbor]   = tentative_g
                came_from[neighbor] = current
                h = heuristic(neighbor, goal)
                f = tentative_g + h
                heapq.heappush(open_heap, (f, h, neighbor))

    return []

def in_bounds(node, rows, cols) -> bool:
    x, y = node
    return 0 <= x < cols and 0 <= y < rows

def reconstruct(came_from, goal):
    path = []
    current = goal
    while current is not None:
        path.append(current)
        current = came_from[current]
    path.reverse()
    return path
