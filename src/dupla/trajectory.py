"""Validation and slicing of trajectory actions, proprioceptive states and ground-truth streams."""
import h5py
import numpy as np

from ._io import require


def check_ground_truth(data, declarations, steps):
    """Validate ground-truth group declarations and array lengths/ticks."""
    group = data.get("ground_truth")
    require(group is None or isinstance(group, h5py.Group), "ground_truth must be an HDF5 group")
    names = set() if group is None else set(group)
    require(names == set(declarations), "Declared and stored ground_truth streams disagree")
    for name, spec in declarations.items():
        stream = group[name]
        if spec["axis"] == "event":
            require(
                isinstance(stream, h5py.Group) and set(stream) == {"ticks", "values"},
                f"{name}: sparse events require ticks and values",
            )
            ticks = stream["ticks"][:]
            require(
                ticks.ndim == 1
                and ticks.dtype.kind in "iu"
                and stream["values"].ndim >= 1
                and len(ticks) == len(stream["values"])
                and np.all(ticks[1:] >= ticks[:-1])
                and np.all(ticks >= 0)
                and np.all(ticks <= steps),
                f"{name}: invalid sparse event ticks",
            )
        else:
            length = steps + int(spec["axis"] == "state")
            require(
                isinstance(stream, h5py.Dataset) and stream.ndim >= 1 and len(stream) == length,
                f"{name}: {spec['axis']} axis requires {length} entries",
            )


def _read(stream, start, stop):
    source = stream.asstr() if h5py.check_string_dtype(stream.dtype) is not None else stream
    return source[start:stop]


def read_ground_truth(data, declarations, start, stop, steps):
    """Read aligned ground-truth interval, state, and sparse event slices for [start, stop)."""
    result = {}
    for name, spec in declarations.items():
        stream = data[f"ground_truth/{name}"]
        if spec["axis"] == "event":
            ticks = stream["ticks"][:]
            i = ticks.searchsorted(start, side="left")
            j = ticks.searchsorted(stop, side="right" if stop == steps else "left")
            result[name] = {"ticks": ticks[i:j], "values": _read(stream["values"], i, j)}
        else:
            result[name] = _read(stream, start, stop + int(spec["axis"] == "state"))
    return result


def check_trajectory(
    data,
    *,
    episode_id,
    steps,
    expected_dim,
    state_paths,
    state_spec,
    gt_specs,
    check_finite=False,
):
    """Validate HDF5 trajectory arrays, action dimensions, state matrices, and optional finiteness."""
    actions = data["actions"]
    executed = data["executed_actions"]
    require(
        actions.ndim == 2
        and actions.shape[0] == steps
        and actions.shape[1] > 0
        and actions.dtype.kind in "iuf"
        and executed.shape == actions.shape
        and executed.dtype.kind in "iuf",
        f"{episode_id}: incompatible action streams",
    )
    require(
        expected_dim is None or actions.shape[1] == expected_dim,
        f"{episode_id}: action dim {actions.shape[1]} disagrees with action_spec ({expected_dim})",
    )
    mask = data["action_mask"]
    require(mask.shape == (steps,) and mask.dtype == np.bool_, f"{episode_id}: expected one boolean mask per step")
    if check_finite:
        require(np.isfinite(actions[:]).all(), f"{episode_id}: non-finite values in actions")
        require(np.isfinite(executed[:]).all(), f"{episode_id}: non-finite values in executed_actions")
    for name, path in state_paths.items():
        state = data[path]
        require(
            state.ndim >= 1 and len(state) == steps + 1 and state.dtype.kind in "biuf",
            f"{episode_id}: {name} must have N+1 numeric states",
        )
        spec = state_spec["fields"][name]
        require(
            state.shape[1:] == tuple(spec["shape"]) and state.dtype.name == spec["dtype"],
            f"{episode_id}: {name} disagrees with state_spec",
        )
        if check_finite and state.dtype.kind == "f":
            require(np.isfinite(state[:]).all(), f"{episode_id}: non-finite values in {name}")
    check_ground_truth(data, gt_specs, steps)
