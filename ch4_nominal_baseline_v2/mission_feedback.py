"""Episode-local task feedback shared by all Chapter 4 MADDPG policies and D2."""
from contextlib import contextmanager
from math import dist

from .capture import continuous_capture
from .navigation import install_executor_navigation
from .search_arrival import SearchArrival, assigned_search_arrivals, effective_endpoint, installed_hooks


SEARCH_PROGRESS = "earned_arrivals_per_executed_search_assignment_v1"
STANDBY_HOLD = "consecutive_steps_at_current_observed_standby_endpoint_v2"


@contextmanager
def mission_feedback(runtime):
    """Install before the first action, including the observation supplied at reset."""
    if runtime.step != 0:
        raise ValueError("Install Chapter 4 mission feedback before the first physical step.")
    install_executor_navigation(runtime)
    env = runtime.env
    core = env.unwrapped
    search = [SearchArrival() for _ in range(3)]
    native_obs = core._get_obs
    standby_endpoint = None
    standby_steps = 0

    def sync_standby_endpoint():
        nonlocal standby_endpoint, standby_steps
        guidance = next((a for a in env.installed_context.agent_assignments if a.agent_id == core.executor_idx), None)
        endpoint = effective_endpoint(guidance, "executor_standby") if not core.task_found else None
        if endpoint != standby_endpoint:
            standby_endpoint, standby_steps = endpoint, 0
        return endpoint

    def observations():
        rows = native_obs()
        for i, tracker in enumerate(search):
            rows[i][19] = tracker.arrivals / max(1, tracker.assignment)
        if not core.executor_target_assigned:
            # Guidance can change after scoring the old physical step and before publishing next_obs.
            sync_standby_endpoint()
            rows[core.executor_idx][21] = standby_steps / max(1, core.executor_hold_steps)
        return rows

    def standby(nav_distances, speeds):
        # This hook is called only before handoff. The capture code owns its own
        # post-handoff counter. The installed guidance is stable throughout a physics step.
        nonlocal standby_steps
        i = core.executor_idx
        # Preserve native tracking-waypoint bookkeeping independently of the hold award.
        if nav_distances[i] < core.executor_hold_radius and not core.current_target_arrived[i]:
            core.waypoint_reached_counts[i] += 1
            core.current_target_arrived[i] = True
        endpoint = sync_standby_endpoint()
        distance = dist(core._agent_pos[i].tolist(), endpoint) if endpoint is not None else float("inf")
        stable = distance < core.executor_hold_radius and float(speeds[i]) < core.hold_speed_thresh
        standby_steps = min(standby_steps + 1, core.executor_hold_steps) if stable else 0
        core.hold_counters[i] = standby_steps
        if stable and standby_steps == core.executor_hold_steps and not core.executor_wait_held:
            core.executor_wait_held = True
            core.just_held_target[i] = True
            core.hold_success_counts[i] += 1
            core._executor_wait_hold_event = True

    with (assigned_search_arrivals(env, search) as arrivals, continuous_capture(core),
          installed_hooks(core, _get_obs=observations, _update_executor_hold_events=standby)):
        runtime.observations = env.refresh_observation_after_guidance()
        yield arrivals
