"""Resolve action dimensions and declared state and ground-truth fields."""
from ._io import integer, require


def expected_action_dim(action_spec, *, label="action_spec"):
    """Extract expected action dimensionality from either dimensions[] or dim."""
    require(isinstance(action_spec, dict), f"{label} must be a mapping")
    has_dims = "dimensions" in action_spec
    has_dim = "dim" in action_spec
    if has_dims:
        dims = action_spec["dimensions"]
        require(isinstance(dims, list) and len(dims) > 0, f"{label}.dimensions must be a non-empty list")
    if has_dim:
        dim = integer(action_spec["dim"], f"{label}.dim", minimum=1)
        if has_dims:
            require(len(action_spec["dimensions"]) == dim,
                    f"{label}: dim ({dim}) disagrees with dimensions length ({len(dims)})")
        return dim
    return len(action_spec["dimensions"]) if has_dims else None


def resolve_episode_specs(episode_meta, release):
    """Resolve the named state specification and declared ground-truth streams."""
    state_spec_id = episode_meta["state_spec_id"]
    state_spec = release.state_specs[state_spec_id]
    state_paths = {name: f"states/{name}" for name in state_spec["fields"]}
    gt_specs = episode_meta["streams"]["trajectory"].get("ground_truth", {})
    return state_spec_id, state_spec, state_paths, gt_specs
