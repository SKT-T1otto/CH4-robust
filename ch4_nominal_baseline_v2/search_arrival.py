"""Credit the installed D2 search assignment at the native physics/reward boundary."""
from contextlib import ExitStack, contextmanager
from math import dist

import numpy as np


SEARCH_ARRIVAL_REWARD = "assigned_search_endpoint_once_v1"


class SearchArrival:
    """One boat's consecutive effective endpoints during one mission."""

    def __init__(self):
        self.endpoint = None
        self.assignment = 0
        self.settled = False
        self.start = None

    def before_action(self, guidance, position, radius):
        self.start = None
        if (guidance is None or guidance.assignment_kind != "search" or guidance.hold_state
                or not guidance.reachable or not guidance.planned_path):
            return
        # Snapshot the endpoint in the same precision as the physical navigation interface.
        endpoint = tuple(np.asarray(guidance.final_waypoint, dtype=np.float32).tolist())
        if not np.allclose(guidance.planned_path[-1], endpoint, rtol=0, atol=1e-6):
            return
        inside = dist(position, endpoint) < radius
        if endpoint != self.endpoint:
            self.endpoint = endpoint
            self.assignment += 1
            self.settled = inside  # A newly assigned point already occupied earns no arrival.
        if not inside and not self.settled:
            self.start = tuple(position)

    def after_action(self, position, radius, mapper):
        start, self.start = self.start, None
        if start is None or dist(position, self.endpoint) >= radius:
            return None
        if not mapper.endpoint_status(position, role="searcher")["reachable"]:
            return None
        self.settled = True
        return dict(assignment=self.assignment, endpoint=list(self.endpoint), start=list(start), end=list(position))


@contextmanager
def assigned_search_arrivals(env):
    """Bind the reward to this episode only, including zero-residual evaluations."""
    core = env.unwrapped
    trackers = [SearchArrival() for _ in range(3)]
    events = []
    integrate = core._apply_agent_dynamics

    def advance(actions):
        context = env.installed_context
        assignments = {a.agent_id: a for a in context.agent_assignments} if context and not core.task_found else {}
        for i, tracker in enumerate(trackers):
            guidance = None if core.agent_finished[i] else assignments.get(i)
            tracker.before_action(guidance, core._agent_pos[i].tolist(), core.search_arrive_eps)
        return integrate(actions)

    def capture():
        # Native collision termination bypasses this hook. Discovery takes precedence.
        if core.task_found:
            return
        for i, tracker in enumerate(trackers):
            event = tracker.after_action(core._agent_pos[i].tolist(), core.search_arrive_eps, core.map_module)
            if event is not None:
                core.just_reached_waypoint[i] = True
                events.append(dict(step=core.step_count, agent=i, **event))

    with ExitStack() as restore:
        for name, hook in (("_apply_agent_dynamics", advance), ("_capture_search_arrival_rewards", capture)):
            if name in vars(core):
                restore.callback(setattr, core, name, vars(core)[name])
            else:
                restore.callback(delattr, core, name)
            setattr(core, name, hook)
        yield events
