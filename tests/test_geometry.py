from blender_ml_sharp.geometry import (
    PointCloud,
    apply_translation,
    centroid,
    merge_clouds,
    translation_to_align,
)


def cloud(offset: float) -> PointCloud:
    return PointCloud(
        positions=((offset, 0.0, 0.0), (offset + 2.0, 0.0, 0.0)),
        colors=((1.0, 0.0, 0.0, 1.0),) * 2,
        scales=((1.0, 1.0, 1.0),) * 2,
        rotations=((1.0, 0.0, 0.0, 0.0),) * 2,
    )


def test_centroid_alignment_translation() -> None:
    source = ((1.0, 2.0, 3.0), (3.0, 2.0, 3.0))
    target = ((11.0, 2.0, 3.0), (13.0, 2.0, 3.0))
    offset = translation_to_align(source, target)
    assert offset == (10.0, 0.0, 0.0)
    assert centroid(apply_translation(source, offset)) == centroid(target)


def test_merge_preserves_all_point_attributes() -> None:
    merged = merge_clouds((cloud(0.0), cloud(10.0)))
    assert len(merged.positions) == 4
    assert merged.positions[-1] == (12.0, 0.0, 0.0)
    assert len(merged.colors) == len(merged.scales) == len(merged.rotations) == 4
