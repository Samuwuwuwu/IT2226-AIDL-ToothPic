import json

import pytest

from aidl_ml.detection.family_merge import merge_family, merge_family_refined, same_region
from aidl_ml.detection.label_view import label_paths


def annotation(box, target='plaque'):
    return {'target': target, 'box': box, 'kind': 'source_mask', 'original_label': target,
            'annotation_ref': 'mask.png'}


def evidence(name, boxes, source='ods'):
    return {'source': source, 'name': name, 'projected': [annotation(box) for box in boxes]}


def test_union_preserves_both_extents_and_separate_regions():
    small, broad, separate = [.2, .2, .4, .4], [.1, .1, .5, .5], [.7, .7, .9, .9]
    anchors = [{'target': 'plaque', 'source': 'ods', 'source_image': 'a'}]
    boxes, stats = merge_family([evidence('b', [broad, separate]), evidence('a', [small])], anchors)
    assert len(boxes) == 2
    assert boxes[0]['box'] == broad
    assert len(boxes[0]['merged_from']) == 2
    assert boxes[1]['box'] == separate
    assert stats['matched_source_boxes'] == 1


def test_ambiguous_matches_keep_distinct_regions():
    left, right = [.1, .1, .3, .3], [.4, .1, .6, .3]
    broad = [.05, .05, .65, .35]
    anchors = [{'target': 'plaque', 'source': 'ods', 'source_image': 'a'}]
    boxes, stats = merge_family([evidence('a', [left, right]), evidence('b', [broad])], anchors)
    assert len(boxes) == 2
    assert stats['ambiguous_source_boxes'] == 1
    assert sum(len(b['related_evidence']) for b in boxes) == 1


def test_different_classes_and_school_pseudo_are_not_merged():
    box = [.1, .1, .4, .4]
    other = {'source': 'lesi', 'name': 'b', 'projected': [annotation(box, 'caries')]}
    boxes, _ = merge_family([evidence('a', [box]), other, evidence('school', [box], 'school')], [])
    assert {b['target'] for b in boxes} == {'plaque', 'caries'}
    assert len(boxes) == 2
    assert not same_region(box, [.6, .6, .9, .9])


def test_label_view_only_reads_its_own_split_labels(tmp_path):
    source, view = tmp_path / 'source', tmp_path / 'view'
    image = source / 'images' / 'valid' / 'img_1.jpg'
    label = view / 'labels' / 'valid' / 'img_1.txt'
    label.parent.mkdir(parents=True)
    label.write_text('0 0.5 0.5 0.2 0.2\n', encoding='utf8')
    assert label_paths([image], source.resolve(), view) == [str(label)]
    with pytest.raises(ValueError):
        label_paths([source / 'images' / 'test' / 'img_1.jpg'], source.resolve(), view)
    with pytest.raises(ValueError):
        label_paths([source / 'images' / 'train' / 'missing.jpg'], source.resolve(), view)


@pytest.mark.parametrize('preferred', ['a', 'b'])
def test_refined_merge_recovers_separate_instances_under_broad_box(preferred):
    broad = [.05, .05, .75, .4]
    left, right = [.1, .1, .3, .3], [.45, .1, .65, .3]
    anchors = [{'target': 'plaque', 'source': 'ods', 'source_image': preferred}]
    boxes, stats, _ = merge_family_refined([evidence('a', [broad]), evidence('b', [left, right], 'lesi')], anchors)
    assert {tuple(b['box']) for b in boxes} == {tuple(left), tuple(right)}
    assert stats['coarse_source_boxes'] == 1
    assert all(len(b['related_evidence']) == 1 for b in boxes)


def test_refined_merge_keeps_alternate_extent_without_inflating_single_instance():
    small, broad = [.2, .2, .4, .4], [.1, .1, .6, .6]
    anchors = [{'target': 'plaque', 'source': 'ods', 'source_image': 'a'}]
    boxes, _, _ = merge_family_refined([evidence('a', [small]), evidence('b', [broad], 'lesi')], anchors)
    assert len(boxes) == 1
    assert boxes[0]['box'] == small
    assert len(boxes[0]['merged_from']) == 2


def test_refined_merge_does_not_split_overlapping_fragments():
    broad = [.05, .05, .75, .4]
    fragments = [[.1, .1, .4, .3], [.15, .1, .45, .3]]
    boxes, stats, _ = merge_family_refined([evidence('a', [broad]), evidence('b', fragments, 'lesi')], [])
    assert stats['coarse_source_boxes'] == 0
    assert boxes


def test_refined_merge_does_not_count_augmented_copies_as_new_instances():
    first, duplicate, unmatched = [.1, .1, .3, .3], [.11, .1, .31, .3], [.7, .7, .9, .9]
    anchors = [{'target': 'plaque', 'source': 'ods', 'source_image': 'a'}]
    boxes, stats, unresolved = merge_family_refined(
        [evidence('a', [first]), evidence('b', [duplicate, unmatched])], anchors)
    assert len(boxes) == 1
    assert len(boxes[0]['related_evidence']) == 1
    assert [a['box'] for a in unresolved] == [unmatched]
    assert stats['unresolved_variant_boxes'] == 1
