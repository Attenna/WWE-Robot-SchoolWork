"""Presentation-only camera framing; never changes simulation or perception."""
import math


def shot(mode, position, quaternion, *, high_five=False, arrived=False, time=0., hand=None):
    x, y, z = map(float, position)
    w, qx, qy, qz = map(float, quaternion)
    yaw = math.degrees(math.atan2(2*(w*qz+qx*qy), 1-2*(qy*qy+qz*qz)))
    if mode == 'director':
        mode = 'highfive' if high_five else 'wide' if arrived else 'rear' if time < 0.8 else 'front'
    if mode == 'rear':
        return (x+0.35, y, z+0.20), 3.6, yaw, -18.
    if mode == 'front':
        return (x, y, z+0.36), 2.0, yaw+180., -5.
    if mode == 'highfive':
        target = (x, y+0.28, z+0.35) if hand is None else tuple((a+b)/2 for a,b in zip((x,y,z+0.35),hand))
        return target, 2.15, yaw+115., -10.
    if mode == 'wide':
        return (x+0.6,y,z+0.3), 6.0, yaw+135., -25.
    raise ValueError(mode)


class Director:
    def __init__(self, mode):
        self.mode = mode

    def update(self, sim, camera):
        ctrl = sim.controller
        route = ctrl.route
        gate = route.gate if route else None
        active = ctrl.high_five_reserved
        hand = sim.data.geom_xpos[gate.hand] if active and gate is not None else None
        target, distance, azimuth, elevation = shot(
            self.mode, sim.data.qpos[:3], sim.data.qpos[3:7],
            high_five=active, arrived=bool(route and ctrl.route_time >= route.arrival),
            time=sim.data.time, hand=hand)
        camera.lookat[:] = target
        camera.distance = distance
        camera.azimuth = azimuth
        camera.elevation = elevation
