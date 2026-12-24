"""Points to a smooth line, for a page's mark (SKILL.md, "A page's mark"): line(points) is the path data mark.js holds."""


def line(points, closed=False):
    """A smooth curve through the points, in order, as path data. closed: it runs on from the last to the first.
    A cubic spline: how sharply it bends never jumps, which is what makes a line look drawn in one go."""
    n = len(points)
    ends = range(n if closed else n - 1)                    # the stretches, each from point i to the next
    gap = [((points[i][0] - points[(i + 1) % n][0]) ** 2 + (points[i][1] - points[(i + 1) % n][1]) ** 2) ** 0.3 or 1.0 for i in ends]
    way = [[0.0, 0.0] for _ in points]                      # the direction at each point: settled by going round until it holds
    for _ in range(100):
        for i in range(n):
            for k in (0, 1):
                a, p, b = points[i - 1][k], points[i][k], points[(i + 1) % n][k]
                if closed or 0 < i < n - 1:
                    u, v = gap[i - 1], gap[i]
                    way[i][k] = (3 * (v * (p - a) / u + u * (b - p) / v) - v * way[i - 1][k] - u * way[(i + 1) % n][k]) / (2 * (u + v))
                elif i == 0:
                    way[i][k] = (3 * (b - p) / gap[0] - way[1][k]) / 2
                else:
                    way[i][k] = (3 * (p - a) / gap[-1] - way[-2][k]) / 2
    out = "M%.1f %.1f" % tuple(points[0])
    for i in ends:
        j, h = (i + 1) % n, gap[i] / 3
        out += "C%.1f %.1f %.1f %.1f %.1f %.1f" % (*(points[i][k] + way[i][k] * h for k in (0, 1)),
                                                   *(points[j][k] - way[j][k] * h for k in (0, 1)), *points[j])
    return out + ("Z" if closed else "")


if __name__ == "__main__":                                  # an example: a sprout, for a page about plants
    print(line([(50, 95), (49, 75), (52, 55), (66, 34), (88, 20), (92, 36), (76, 52), (52, 55), (30, 50), (10, 34), (12, 18), (32, 24), (47, 42), (52, 55)]))
