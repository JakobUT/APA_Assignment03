"""Faster drop-in for ForkliftEnv._lidar (same geometry, same readings up to float rounding).

The course implementation rebuilds the fork/obstacle geometry inside the per-ray loop and
does each slab test with small NumPy arrays; ~88% of a step is spent there. This version
computes the geometry once per scan and uses plain floats. Only observations are affected
(dynamics, rewards and collisions use other code), and `python forklift/fast_lidar.py`
checks that readings match the original within 1e-4 m on random rollouts.
"""
import math

import numpy as np
from forklift_gym import forklift_env as fe

_ORIGINAL = fe.ForkliftEnv._lidar


def _slab(ox, oy, dx, dy, cx, cy, c, s, hw, hd, max_range):
    """Ray vs oriented box (centre cx,cy; axes (c,s),(-s,c); half extents hw,hd)."""
    rx, ry = ox - cx, oy - cy
    t_min, t_max = 0.0, max_range
    for value, velocity, extent in ((rx * c + ry * s, dx * c + dy * s, hw),
                                    (-rx * s + ry * c, -dx * s + dy * c, hd)):
        if abs(velocity) < 1e-9:
            if abs(value) > extent:
                return max_range
            continue
        t1 = (-extent - value) / velocity
        t2 = (extent - value) / velocity
        if t1 > t2:
            t1, t2 = t2, t1
        t_min, t_max = max(t_min, t1), min(t_max, t2)
        if t_min > t_max:
            return max_range
    return min(max(t_min, 0.0), max_range)


def fast_lidar(self):
    rng_max = float(self.lidar_range)
    r = float(self.robot_radius)
    px, py = float(self.pos[0]), float(self.pos[1])
    walls = [fe.Wall(w.x_lo - r, w.y_lo - r, w.x_hi + r, w.y_hi + r) for w in self._obstacle_walls()]
    obbs = []  # (cx, cy, cos, sin, half_w, half_d)
    for fork_pos, fork_length, fork_width, fork_theta in self._fork_obbs():
        obbs.append((float(fork_pos[0]), float(fork_pos[1]), math.cos(fork_theta), math.sin(fork_theta),
                     fork_length / 2.0 + 0.02, fork_width / 2.0 + 0.02))
    for box in self._obstacle_boxes():
        obbs.append((float(box.pos[0]), float(box.pos[1]), math.cos(float(box.theta)), math.sin(float(box.theta)),
                     float(box.width) / 2.0 + r, float(box.depth) / 2.0 + r))
    circles = [(rec.pos, (rec.radius or r) + r) for rec in self.extras.values()]

    out = np.full(self.lidar_num_rays, rng_max, dtype=np.float32)
    for i in range(self.lidar_num_rays):
        angle = self.theta + 2.0 * math.pi * i / self.lidar_num_rays
        dx, dy = math.cos(angle), math.sin(angle)
        best = min(rng_max, self._boundary_ray_distance(px, py, dx, dy))
        for wall in walls:
            best = min(best, fe._ray_aabb_t(px, py, dx, dy, wall, rng_max))
        for obb in obbs:
            best = min(best, _slab(px, py, dx, dy, *obb, rng_max))
        for pos, radius in circles:
            best = min(best, self._ray_circle_t(px, py, dx, dy, pos, radius, rng_max))
        out[i] = min(max(best, 0.0), rng_max)
    return out


def install():
    fe.ForkliftEnv._lidar = fast_lidar


if __name__ == "__main__":  # equivalence + speed check
    import time
    from forklift_gym import SB3ForkliftEnv
    worst = 0.0
    for traffic in (0, 1, 2):
        env = SB3ForkliftEnv(num_dynamic_agents=traffic, obstacle_count=2, num_boxes=4)
        env.reset(seed=traffic)
        env.action_space.seed(traffic)
        fl = env.forklift if not callable(env.forklift) else env.forklift()
        for _ in range(3000):
            _, _, te, tr, _ = env.step(env.action_space.sample())
            worst = max(worst, float(np.abs(_ORIGINAL(fl) - fast_lidar(fl)).max()))
            if te or tr:
                env.reset()
    print(f"max |original - fast| over 9000 scans: {worst:.2e} m")
    assert worst < 1e-4
    for name, fn in (("original", _ORIGINAL), ("fast", fast_lidar)):
        t = time.time()
        for _ in range(500):
            fn(fl)
        print(f"{name}: {(time.time() - t) / 500 * 1e3:.2f} ms/scan")
