from typing import Any

import numpy as np


def contact_geom_groups(model: Any, body_names: tuple[str, ...]) -> list[np.ndarray]:
    from mujoco._enums import mjtObj
    from mujoco._functions import mj_name2id

    body_ids = [mj_name2id(model, mjtObj.mjOBJ_BODY, name) for name in body_names]
    if any(body_id < 0 for body_id in body_ids):
        raise ValueError("Unknown contact body in the selected robot model.")
    groups = [
        np.flatnonzero(
            (model.geom_bodyid == body_id)
            & ((model.geom_contype != 0) | (model.geom_conaffinity != 0))
        )
        for body_id in body_ids
    ]
    if any(len(group) == 0 for group in groups):
        raise ValueError("Contact bodies need collision geometry.")
    return groups


def contact_clearances(
    model: Any,
    data: Any,
    geom_groups: list[np.ndarray],
) -> np.ndarray:
    return np.asarray(
        [
            min(geom_minimum_z(model, data, int(geom_id)) for geom_id in geom_ids)
            for geom_ids in geom_groups
        ]
    )


def contact_height_spans(
    model: Any,
    data: Any,
    geom_groups: list[np.ndarray],
) -> np.ndarray:
    spans = []
    for geom_ids in geom_groups:
        heights = [geom_minimum_z(model, data, int(geom_id)) for geom_id in geom_ids]
        spans.append(max(heights) - min(heights))
    return np.asarray(spans)


def geom_minimum_z(model: Any, data: Any, geom_id: int) -> float:
    from mujoco._enums import mjtGeom

    rotation = data.geom_xmat[geom_id].reshape(3, 3)
    size = model.geom_size[geom_id]
    kind = model.geom_type[geom_id]
    if kind == mjtGeom.mjGEOM_BOX:
        extent = float(np.abs(rotation[2]) @ size)
    elif kind == mjtGeom.mjGEOM_SPHERE:
        extent = float(size[0])
    elif kind == mjtGeom.mjGEOM_CAPSULE:
        extent = float(abs(rotation[2, 2]) * size[1] + size[0])
    elif kind == mjtGeom.mjGEOM_CYLINDER:
        radial = np.linalg.norm(rotation[2, :2]) * size[0]
        extent = float(abs(rotation[2, 2]) * size[1] + radial)
    elif kind == mjtGeom.mjGEOM_ELLIPSOID:
        extent = float(np.linalg.norm(rotation[2] * size))
    else:
        extent = float(model.geom_rbound[geom_id])
    return float(data.geom_xpos[geom_id, 2] - extent)
