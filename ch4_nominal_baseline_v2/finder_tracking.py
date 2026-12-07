"""Chapter 4 finder escort using local observations and delayed nominal updates."""
from contextlib import contextmanager
from dataclasses import replace

import numpy as np

from core.env.target_motion import predict_target_state
from .mission_feedback import mission_feedback
from .search_arrival import installed_hooks


FINDER_TRACKING = "local_finder_escort_one_step_updates_until_executor_hold_v1"


class FinderTrack:
    def __init__(self, core):
        self.core = core
        self.last_seen = None
        self.offset = None
        self.latest_delivery_step = None
        self.observed_steps = 0
        self.missed_steps = 0
        self.delivered_updates = 0

    def discover(self):
        core = self.core
        i = core.finder_idx
        core.agent_finished[i] = False
        # The native detector owns the first sample and the unique handoff event.
        self.last_seen = core.fixed_reliable_handoff.state_dict()["target"]
        direction = core._agent_pos[i].detach().cpu().numpy() - self.last_seen.position
        length = np.linalg.norm(direction)
        if length <= core.eps:
            direction = -self.last_seen.velocity
            length = np.linalg.norm(direction)
        if length <= core.eps:
            direction, length = np.array([1., 0., 0.]), 1.
        self.offset = direction / length * (.5 * float(core._sensor_range[i]))

    def observe(self):
        core = self.core
        finder = core.finder_idx
        # Only the simulated local range sensor compares with the physical target.
        separation = np.linalg.norm(core._agent_pos[finder].detach().cpu().numpy() - core.target_state.position)
        if separation <= float(core._sensor_range[finder]) + core.detect_eps_bias:
            # Only position and velocity are sensed. Never transmit the world's unseen reflection history.
            self.last_seen = self.last_seen.copy()
            self.last_seen.position = core.target_state.position.copy()
            self.last_seen.velocity = core.target_state.velocity.copy()
            self.last_seen.sample_step = int(core.step_count)
            self.observed_steps += 1
            estimate = self.last_seen.position
        else:
            self.missed_steps += 1
            args = (self.last_seen, core.step_count - self.last_seen.sample_step, core.dt,
                    core.space_size.tolist())
            options = dict(max_reflections=core.target_max_reflections_per_step,
                           max_prediction_steps=core.max_steps + core.failure_penalty_steps)
            try:
                estimate = predict_target_state(*args, core.map_module.known_obstacle_aabbs(),
                                                clearance=core.target_obstacle_clearance, **options).position
            except (RuntimeError, ValueError):
                # A coarse occupied voxel can overlap a real observation. Use the known world bounds.
                estimate = predict_target_state(*args, (), **options).position
        core._agent_task_est[finder].copy_(core._vec(estimate))

    def deliver_update(self):
        core = self.core
        delivered = core.executor_delivered_target_state
        if (delivered is None or self.last_seen is None
                or self.last_seen.sample_step <= delivered.sample_step):
            return
        entering = int(core.step_count) + 1
        due = self.last_seen.sample_step + core.fixed_reliable_handoff.delay_steps
        if entering >= due:
            core.executor_delivered_target_state = self.last_seen.copy()
            self.latest_delivery_step = entering
            self.delivered_updates += 1
            # The native step refreshes the intercept immediately after this hook.
            # Keep the first handoff timestamp, reward and capture bookkeeping intact.

    @staticmethod
    def _route(mapper, start, goal):
        if mapper.segment_is_free(start, goal):
            return (start, goal), goal
        route = mapper.grid_astar_path(start, goal, role="searcher")
        if not route["reachable"]:
            return (), start
        path = tuple(tuple(p) for p in route["points"])
        # Skip a connector only when the live map also clears the new segment.
        waypoint = next((p for p in reversed(path) if mapper.segment_is_free(start, p)), start)
        return path, waypoint

    def assignment(self, item):
        core = self.core
        finder = core.finder_idx
        start = tuple(core._agent_pos[finder].tolist())
        estimate = core._agent_task_est[finder].detach().cpu().numpy()
        bounds = core.space_size.tolist()
        goal = tuple(np.clip(estimate + self.offset, 0., bounds).tolist())
        path, waypoint = self._route(core.map_module, start, goal)
        if not path:
            # The preferred observation point itself may lie in an occupied voxel.
            other_side = tuple(np.clip(estimate - self.offset, 0., bounds).tolist())
            if other_side != goal:
                alternative, waypoint = self._route(core.map_module, start, other_side)
                if alternative:
                    goal, path = other_side, alternative
        return replace(item, assignment_kind="finder_tracking", assignment_id=f"finder_{finder}",
                       final_waypoint=goal, planned_path=path, tracking_waypoint=waypoint,
                       hold_position=start, hold_state=not path, reachable=bool(path))

    def summary(self):
        return dict(finder=int(self.core.finder_idx) if self.last_seen is not None else None,
                    post_discovery_observations=self.observed_steps, out_of_range_steps=self.missed_steps,
                    delivered_updates=self.delivered_updates,
                    last_sample_step=None if self.last_seen is None else self.last_seen.sample_step,
                    last_update_delivery_step=self.latest_delivery_step)


@contextmanager
def tracking_feedback(runtime):
    """Install on one fresh training or frozen evaluation mission. Each owns its own track."""
    core, env, bridge = runtime.env.unwrapped, runtime.env, runtime.bridge
    if runtime.step != 0 or core.task_found or core.fixed_reliable_handoff.delay_steps != 1:
        raise ValueError("Finder tracking requires a fresh Chapter 4 one-step handoff mission.")
    track = FinderTrack(core)
    publish, detect, advance = core._publish_detection, core._maybe_detect_swept, core._advance_fixed_handoff
    compile_guidance, public_receipt = bridge.compile_guidance, env.get_public_delivered_target

    def discovery(finder_idx):
        publish(finder_idx)
        track.discover()

    def detect_or_observe(agent_start, target_start):
        if core.task_found:
            track.observe()
        else:
            detect(agent_start, target_start)

    def deliver():
        first = advance()
        if not first:
            track.deliver_update()
        return first

    def receipt():
        packet = public_receipt()
        if packet is not None and track.latest_delivery_step is not None:
            packet["received_step"] = track.latest_delivery_step
        return packet

    def guidance(*args, **kwargs):
        context = compile_guidance(*args, **kwargs)
        if track.last_seen is None:
            return context
        assignments = []
        for item in context.agent_assignments:
            if item.agent_id == core.finder_idx:
                item = track.assignment(item)
            elif item.agent_id < core.n_search:
                # The upper allocator can retain the old search assignment while the handoff is pending.
                position = tuple(core._agent_pos[item.agent_id].tolist())
                item = replace(item, assignment_kind="hold", assignment_id="UNASSIGNED", planned_path=(),
                               final_waypoint=position, tracking_waypoint=position, hold_position=position,
                               hold_state=True, reachable=False)
            assignments.append(item)
        return replace(context, agent_assignments=tuple(assignments))

    with mission_feedback(runtime) as arrivals:
        capture = core._update_capture

        def finish_tracking(agent_start, target_start):
            capture(agent_start, target_start)
            if core.mission_complete:
                core.agent_finished[core.finder_idx] = True

        with (installed_hooks(core, _publish_detection=discovery, _maybe_detect_swept=detect_or_observe,
                              _advance_fixed_handoff=deliver, _update_capture=finish_tracking),
              installed_hooks(public_receipt.__self__, get_public_delivered_target=receipt),
              installed_hooks(bridge, compile_guidance=guidance)):
            yield arrivals, track
