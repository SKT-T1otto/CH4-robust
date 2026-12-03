"""Check continuous capture on the reflected target path of a Chapter 4 physical step."""
from contextlib import contextmanager
from itertools import chain

import numpy as np

from core.env.target_motion import EPS, _boundary_first_hit, _expanded_boxes, segment_aabb_first_hit
from core.env.target_motion import swept_relative_min_distance
from .search_arrival import installed_hooks


CAPTURE_HOLD = "whole_step_in_capture_radius_including_reflections_v1"


def _reflection_vertices(before, after, dt, bounds, obstacles, clearance):
    """Recover only the turns already taken by the native integrator, using its collision geometry."""
    boxes = _expanded_boxes(obstacles, clearance)
    position = before.position
    velocity = before.velocity.copy()
    remaining = dt
    for _ in range(after.reflection_count - before.reflection_count):
        end = position + velocity * remaining
        hits = [_boundary_first_hit(position, end, bounds)]
        hits.extend(segment_aabb_first_hit(position, end, low, high) for low, high in boxes)
        hits = [hit for hit in hits if hit is not None]
        if not hits:
            raise RuntimeError("Native target reflection has no matching contact.")
        tau = min(t for t, _ in hits)
        normal = np.sum([n for t, n in hits if abs(t - tau) <= EPS], axis=0)
        position = position + velocity * remaining * max(0., tau)
        remaining *= max(0., 1. - tau)
        yield 1. - remaining / dt, position
        # The native integrator consumes this time moving away from the contact face.
        velocity[np.abs(normal) > EPS] *= -1.
        departure = min(remaining, 1e-8)
        position = position + velocity * departure
        remaining -= departure


def reflected_separation(before, after, executor_start, executor_end, dt, bounds, obstacles, clearance):
    """Return the minimum and maximum simultaneous separation over the entire step."""
    executor_start = np.asarray(executor_start, dtype=np.float64)
    executor_end = np.asarray(executor_end, dtype=np.float64)
    turns = _reflection_vertices(before, after, dt, bounds, obstacles, clearance)
    last_boat, last_target = executor_start, before.position
    displacement = executor_end - executor_start
    maximum = float(np.linalg.norm(last_boat - last_target))
    minimum = maximum
    for fraction, target in chain(turns, [(1., after.position)]):
        boat = executor_start + fraction * displacement if fraction < 1. else executor_end
        closest, _ = swept_relative_min_distance(last_boat, boat, last_target, target)
        minimum = min(minimum, closest)
        # Relative motion is a straight segment between two consecutive vertices.
        maximum = max(maximum, float(np.linalg.norm(boat - target)))
        last_boat, last_target = boat, target
    return minimum, maximum


@contextmanager
def continuous_capture(core):
    native_motion = core._apply_agent_dynamics
    native_capture = core._update_capture
    before = None

    def motion(actions):
        nonlocal before
        # advance_target_state returns a new state. Keep the actual start, including its velocity.
        before = core.target_state
        return native_motion(actions)

    def capture(agent_start, target_start):
        nonlocal before
        start, before = before, None
        end = core.target_state
        if (start is None or end.reflection_count == start.reflection_count
                or not (core.task_found and core.executor_target_assigned)):
            return native_capture(agent_start, target_start)

        i = core.executor_idx
        closest, farthest = reflected_separation(
            start, end, agent_start[i], core._agent_pos[i].detach().cpu().numpy(), core.dt,
            core.space_size.detach().cpu().numpy(), core.ground_truth_obstacles, core.target_obstacle_clearance)
        if farthest <= core.target_capture_radius:
            native_capture(agent_start, target_start)
        else:
            core._capture_hold_counter = 0
            core.hold_counters[i] = 0
            core.capture_contact_step_count += int(closest <= core.target_capture_radius)
        core.capture_swept_min_distance = closest

    with installed_hooks(core, _apply_agent_dynamics=motion, _update_capture=capture):
        yield
