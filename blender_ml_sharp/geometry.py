"""Dependency-free point-cloud operations used by the Blender operators."""

from __future__ import annotations

from dataclasses import dataclass
from math import sqrt
from typing import Iterable, Sequence

Point = tuple[float, float, float]
Color = tuple[float, float, float, float]


@dataclass(frozen=True)
class PointCloud:
    """Point data needed to merge imported Gaussian splats."""

    positions: tuple[Point, ...]
    colors: tuple[Color, ...]
    scales: tuple[Point, ...]
    rotations: tuple[tuple[float, float, float, float], ...]


def centroid(points: Sequence[Point]) -> Point:
    """Return the arithmetic centroid, or the origin for an empty cloud."""
    if not points:
        return (0.0, 0.0, 0.0)
    count = float(len(points))
    return tuple(
        sum(point[index] for point in points) / count for index in range(3)
    )  # type: ignore[return-value]


def translation_to_align(source: Sequence[Point], target: Sequence[Point]) -> Point:
    """Return a translation that puts ``source``'s centroid on ``target``'s centroid."""
    source_center = centroid(source)
    target_center = centroid(target)
    return tuple(
        target_center[index] - source_center[index] for index in range(3)
    )  # type: ignore[return-value]


def apply_translation(points: Iterable[Point], offset: Point) -> tuple[Point, ...]:
    """Translate each point by ``offset``."""
    return tuple(
        tuple(point[index] + offset[index] for index in range(3))  # type: ignore[return-value]
        for point in points
    )


def merge_clouds(clouds: Iterable[PointCloud]) -> PointCloud:
    """Concatenate clouds while preserving per-point Gaussian attributes."""
    positions: list[Point] = []
    colors: list[Color] = []
    scales: list[Point] = []
    rotations: list[tuple[float, float, float, float]] = []
    for cloud in clouds:
        positions.extend(cloud.positions)
        colors.extend(cloud.colors)
        scales.extend(cloud.scales)
        rotations.extend(cloud.rotations)
    return PointCloud(tuple(positions), tuple(colors), tuple(scales), tuple(rotations))


def nearest_distance(point: Point, candidates: Sequence[Point]) -> float:
    """Return the Euclidean distance to the closest candidate point."""
    if not candidates:
        raise ValueError("candidates must not be empty")
    return min(
        sqrt(sum((point[index] - candidate[index]) ** 2 for index in range(3)))
        for candidate in candidates
    )
