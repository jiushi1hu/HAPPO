"""Shared scalar/batch release dispatch under current physical constraints."""
import numpy as np
from harl.envs.cascade_reservoir.service_projection import project_release
from harl.envs.cascade_reservoir.data_loader import IDS


FLOW_TOLERANCE = 1e-8

# Release-feasibility ablations. ``backward`` is the original kernel: the
# downstream storage envelope is propagated upstream so a joint release choice
# is feasible for every reservoir at once. ``forward_local`` disables that
# propagation and keeps only each reservoir's own storage interval, applied as
# releases are computed upstream to downstream.
FEASIBILITY_MODES = ('backward', 'forward_local')
DEFAULT_FEASIBILITY_MODE = 'backward'


def validate_feasibility_mode(mode):
    """Return a supported propagation mode; reject everything else."""
    if not isinstance(mode, str) or mode not in FEASIBILITY_MODES:
        raise ValueError('feasibility_mode must be one of '+str(list(FEASIBILITY_MODES)))
    return mode


class InfeasibleCascade(RuntimeError):
    """A physical infeasibility that may carry machine-readable evidence."""

    def __init__(self, message, conflicts=None):
        super().__init__(message)
        self.conflicts = [] if conflicts is None else [dict(value) for value in conflicts]


def _matrix(value, name, shape=None):
    result = np.asarray(value, dtype=np.float64)
    if result.ndim != 2 or result.shape[1] != 5 or not np.isfinite(result).all():
        raise ValueError(name+' must be a finite batch of five-vectors')
    if shape is not None and result.shape != shape:
        raise ValueError('All dispatch matrices must have the same shape')
    return result


def _vectors(value, name, shape):
    result = np.asarray(value, dtype=np.float64)
    if result.shape not in ((5,), shape) or not np.isfinite(result).all():
        raise ValueError(name+' must be a finite five-vector or matching batch')
    return np.broadcast_to(result, shape)


def _backward(storage, external, storage_lower, storage_upper, engineering_min, engineering_max, dt):
    """Propagate downstream storage and outlet compatibility upstream."""
    lower, upper = engineering_min.copy(), engineering_max.copy()
    conflicts = np.zeros(storage.shape, dtype=bool)
    for i in range(3, -1, -1):
        lower[:, i] = np.maximum(lower[:, i], lower[:, i+1]-external[:, i+1]+
                                (storage_lower[:, i+1]-storage[:, i+1])/dt)
        upper[:, i] = np.minimum(upper[:, i], upper[:, i+1]-external[:, i+1]+
                                (storage_upper[:, i+1]-storage[:, i+1])/dt)
        conflicts[:, i] |= lower[:, i] > upper[:, i]
    return lower, upper, conflicts


def release_from_normalized_action(lower, upper, action):
    """Linearly interpolate a feasible release for a normalized action."""
    return lower + action * (upper - lower)


def dispatch_release(storage, external, actions, storage_lower, storage_upper,
                     release_cap, dt, *, mapping_min=None, mapping_max=None, feasibility_mode=DEFAULT_FEASIBILITY_MODE,
                     service_projection=None):
    """Return release dispatch for independent rows, each with five reservoirs.

    Inputs are ``(N,5)`` arrays; release_cap may also be a five-vector.
    The default engineering interval is [0, release_cap]. Supplied mapping
    endpoints must be engineering limits within that interval.
    All returned arrays retain the leading row dimension, including diagnostics.
    No input is modified. Empty batches are supported.

    ``feasibility_mode='backward'`` is the original downstream-to-upstream
    propagation. ``feasibility_mode='forward_local'`` is the ablation: each
    reservoir is bounded only by its own storage interval and capacity, with
    the resulting upstream release still passed downstream as inflow.
    Empty physical intervals raise in both modes. With a service projection,
    the cascade-compatible hard bounds define the action mapping and its inverse.
    """
    feasibility_mode = validate_feasibility_mode(feasibility_mode)
    if service_projection is not None and feasibility_mode != 'backward':
        raise ValueError('two_stage requires backward cascade compatibility; forward_local disables it')
    storage = _matrix(storage, 'Storage')
    shape = storage.shape
    external = _matrix(external, 'External inflow', shape)
    actions = _matrix(actions, 'Normalized actions', shape)
    storage_lower = _matrix(storage_lower, 'Lower storage bounds', shape)
    storage_upper = _matrix(storage_upper, 'Upper storage bounds', shape)
    cap = _vectors(release_cap, 'Release capacity', shape)
    if not np.isscalar(dt) or not np.isfinite(dt) or dt <= 0.:
        raise ValueError('The dispatch time step must be finite and positive')
    if ((external < 0.).any() or (actions < 0.).any() or (actions > 1.).any() or
            (cap < 0.).any() or (storage_lower > storage_upper).any()):
        raise ValueError('Invalid forcing, actions, capacity or storage bounds')
    engineering_min = (np.zeros_like(storage) if mapping_min is None else
                       _vectors(mapping_min, 'Engineering minimum', shape))
    engineering_max = cap if mapping_max is None else _vectors(mapping_max, 'Engineering maximum', shape)
    if ((engineering_min < 0.) | (engineering_max > cap) | (engineering_min > engineering_max)).any():
        raise ValueError('Engineering bounds must be ordered and within total outlet capacity')
    lower, upper = engineering_min, engineering_max
    if feasibility_mode == 'backward':
        lower, upper, failed = _backward(storage, external, storage_lower, storage_upper,
                                         engineering_min, engineering_max, dt)
        if failed.any():
            conflicts = []
            for row, i in zip(*np.where(failed)):
                conflicts.append(dict(row=int(row), reservoir=IDS[i], reservoir_index=int(i),
                    reason='cascade_storage_compatibility', release_lower_m3s=float(lower[row, i]),
                    release_upper_m3s=float(upper[row, i]), timestep_seconds=float(dt),
                    current_storage_m3=float(storage[row, i]), cascade_storage_m3=storage[row].tolist(), external_inflow_m3s=external[row].tolist(),
                    next_storage_min_m3=storage_lower[row].tolist(), next_storage_max_m3=storage_upper[row].tolist(),
                    engineering_min_m3s=engineering_min[row].tolist(), engineering_max_m3s=engineering_max[row].tolist()))
            raise InfeasibleCascade('Empty physically compatible release interval', conflicts)
    inflow, release, low, high = [np.empty(shape) for _ in range(4)]
    controls = np.ones(shape, dtype=np.float32)
    extra = {}
    if service_projection is None:
        mapping_min, mapping_max = engineering_min, engineering_max
        target = release_from_normalized_action(mapping_min, mapping_max, actions)
    else:
        mapping_min, mapping_max = low, high
        target = np.empty(shape)
        extra = dict(service_intervals_m3s=np.empty(shape, dtype=object),
                     service_feasible=np.empty(shape, dtype=bool),
                     guaranteed_output_feasible=np.empty(shape, dtype=bool),
                     ecological_flow_feasible=np.empty(shape, dtype=bool),
                     navigation_flow_feasible=np.empty(shape, dtype=bool))
    empty = np.zeros(shape, dtype=bool)
    for i in range(5):
        inflow[:, i] = external[:, i]+(release[:, i-1] if i else 0.)
        storage_floor = inflow[:, i] + (storage[:, i]-storage_upper[:, i])/dt
        storage_ceiling = inflow[:, i] + (storage[:, i]-storage_lower[:, i])/dt
        low[:, i] = np.maximum(lower[:, i], storage_floor)
        high[:, i] = np.minimum(upper[:, i], storage_ceiling)
        failed = low[:, i] > high[:, i]
        if failed.any():
            empty[failed, i] = True
            raise InfeasibleCascade('Empty feasible release interval at reservoir '+str(i),
                conflicts=[dict(row=int(row), reservoir=IDS[i], reservoir_index=int(i),
                    reason='reservoir_release_interval', feasibility_mode=feasibility_mode,
                    current_storage_m3=float(storage[row, i]), actual_inflow_m3s=float(inflow[row, i]),
                    next_storage_min_m3=float(storage_lower[row, i]), next_storage_max_m3=float(storage_upper[row, i]),
                    storage_release_min_m3s=float(storage_floor[row]), storage_release_max_m3s=float(storage_ceiling[row]),
                    engineering_min_m3s=float(engineering_min[row, i]), engineering_max_m3s=float(engineering_max[row, i]),
                    timestep_seconds=float(dt), release_lower_m3s=float(low[row, i]),
                    release_upper_m3s=float(high[row, i]))
                    for row in np.flatnonzero(failed)])
        collapsed = high[:, i]-low[:, i] <= FLOW_TOLERANCE
        controls[collapsed, i] = 0.
        if service_projection is None:
            release[:, i] = np.clip(target[:, i], low[:, i], high[:, i])
        else:
            # Eq. (3) uses the full hard interval before applying any service floor.
            target[:, i] = release_from_normalized_action(mapping_min[:, i], mapping_max[:, i], actions[:, i])
            for row in range(shape[0]):
                components, output_ok = service_projection.intervals(
                    i, storage[row, i], inflow[row, i], low[row, i], high[row, i])
                extra['service_intervals_m3s'][row, i] = components
                extra['service_feasible'][row, i] = bool(components)
                extra['guaranteed_output_feasible'][row, i] = output_ok
                extra['ecological_flow_feasible'][row, i] = service_projection.ecology[i] <= high[row, i]
                extra['navigation_flow_feasible'][row, i] = service_projection.navigation[i] <= high[row, i]
                release[row, i] = project_release(target[row, i], components, low[row, i], high[row, i])
    span = mapping_max - mapping_min
    # At unchanged targets the analytic inverse is the command, including
    # singleton mappings where all commands represent the same release.
    realized = np.divide(release-mapping_min, span, out=actions.copy(),
                         where=(span > 0) & (release != target))
    magnitude = np.abs(actions-realized)
    return dict(inflow=inflow, release=release, low=low, high=high,
                mapping_min=mapping_min, mapping_max=mapping_max, target_release=target,
                degenerate_mapping=(span == 0), realized_action=realized, correction_magnitude=magnitude,
                correction_penalty=-np.maximum(0., magnitude-.03), action_violation=magnitude>.03,
                controls=controls, actions=actions.copy(), empty_interval=empty,
                forced_interval=(controls == 0),
                feasibility_mode=feasibility_mode,
                physical_low_m3s=low.copy(), physical_high_m3s=high.copy(), **extra)
