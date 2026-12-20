import json
from pathlib import Path

import pytest
import yaml

from aidl_ml.detection.quality import (inspect_boxes, inspect_evidence, valid_box,
                                       validate_quality_gate, view_fingerprint, view_images)
from aidl_ml.detection.data import sha, yolo_line
from aidl_ml.detection.quality_view import deduplicate, export_view


def ann(target, box, source='lesi'):
    return {'target': target, 'box': box, 'source': source,
            'merged_from': [{'source': source}], 'related_evidence': []}


def test_quality_distinguishes_geometry_and_possible_conflicts():
    box = [.1, .1, .3, .3]
    flags = inspect_boxes([ann('caries', box), ann('tooth_discoloration', box, 'hibogi'),
                           ann('caries', box), ann('plaque', [0, 0, 0, 1])], (640, 480))
    assert not valid_box([0, 0, float('nan'), 1])
    assert {f['reason'] for f in flags if f['severity'] == 'critical'} == {
        'possible_label_conflict', 'same_class_overlap', 'invalid_box_or_class'}


def test_shared_source_colocation_is_reviewed_without_assuming_exclusivity():
    box = [.1, .1, .3, .3]
    flags = inspect_boxes([ann('calculus', box), ann('plaque', box)], (640, 480))
    assert [(f['reason'], f['severity']) for f in flags] == [('co_located_labels', 'review')]


def test_alignment_and_unresolved_evidence_are_flagged():
    a = ann('caries', [.1, .1, .2, .2])
    registry = {'evidence': [{'source': 'lesi', 'projected': [a],
                              'match': {'method': 'sift_homography', 'correlation': .97, 'inliers': 40, 'overlap': 1}}]}
    flags = inspect_evidence({'source_annotations': [a], 'unresolved_source_evidence': [a]}, registry)
    assert {f['reason'] for f in flags} == {'questionable_alignment', 'unresolved_source_variant'}


def test_dedup_keeps_different_classes_and_original_evidence():
    box = [.1, .1, .3, .3]
    original = [ann('caries', box), ann('caries', [.101, .1, .301, .3], 'hibogi'), ann('calculus', box)]
    kept, removed = deduplicate(original)
    assert len(kept) == 2 and removed['caries'] == 1
    assert kept[0]['deduplicated_targets'][0]['source'] == 'hibogi'
    assert 'deduplicated_targets' not in original[0]


def test_quality_view_preserves_source_and_updates_counts(tmp_path):
    base, parent, output = (tmp_path / name for name in ('base', 'parent', 'quality'))
    base.mkdir()
    (base / 'export.json').write_text('{}')
    parent.mkdir()
    boxes = [ann('caries', [.1, .1, .3, .3]), ann('caries', [.101, .1, .301, .3], 'hibogi')]
    for split, items in (('train', boxes), ('valid', boxes[:1])):
        labels = parent / 'labels' / split
        labels.mkdir(parents=True)
        (labels / (split + '.txt')).write_text('\n'.join(yolo_line(a['target'], a['box']) for a in items) + '\n')
    provenance = {split: {'split': split, 'source_annotations': items}
                  for split, items in (('train', boxes), ('valid', boxes[:1]))}
    (parent / 'provenance.json').write_text(json.dumps(provenance))
    (parent / 'dataset.yaml').write_text(yaml.safe_dump({'path': str(parent)}))
    (parent / 'export.json').write_text(json.dumps({
        'policy': 'aligned-family-instances-v2', 'image_source': str(base),
        'base_export_sha256': sha(base / 'export.json'),
        'counts': {'train': {'output_boxes': 2}, 'valid': {'output_boxes': 1}},
        'classes': {'train/caries': {'output_boxes': 2}, 'valid/caries': {'output_boxes': 1}}}))
    report = export_view(parent, output)
    assert report['counts']['train']['output_boxes'] == 1
    assert report['classes']['train/caries']['output_boxes'] == 1
    assert report['counts']['valid']['output_boxes'] == 1
    result = json.loads((output / 'provenance.json').read_text())
    assert result['train']['source_annotations'][0]['deduplicated_targets'][0]['source'] == 'hibogi'
    assert len(json.loads((parent / 'provenance.json').read_text())['train']['source_annotations']) == 2


def test_quality_gate_rejects_failed_or_changed_data(tmp_path):
    root = tmp_path / 'view'
    root.mkdir()
    provenance = {}
    for split in ('train', 'valid'):
        (root / 'images' / split).mkdir(parents=True)
        (root / 'labels' / split).mkdir(parents=True)
        ident = 'img_' + split
        (root / 'images' / split / (ident + '.jpg')).write_bytes(b'image')
        (root / 'labels' / split / (ident + '.txt')).write_text('0 0.5 0.5 0.2 0.2\n')
        provenance[ident] = {'split': split}
    (root / 'export.json').write_text('{}')
    (root / 'provenance.json').write_text(json.dumps(provenance))
    data = root / 'dataset.yaml'
    data.write_text(yaml.safe_dump({'path': str(root)}))
    images = view_images(root, provenance, {i: r['split'] for i, r in provenance.items()})
    report = tmp_path / 'audit.json'
    report.write_text(json.dumps({'training_gate_passed': False}))
    with pytest.raises(ValueError, match='did not pass'):
        validate_quality_gate(data, report)
    report.write_text(json.dumps({'training_gate_passed': True,
                                  'fingerprint': view_fingerprint(data, root, provenance, images)}))
    validate_quality_gate(data, report)
    (root / 'labels/train/img_train.txt').write_text('changed')
    with pytest.raises(ValueError, match='changed'):
        validate_quality_gate(data, report)


def test_gate_requires_report():
    with pytest.raises(ValueError, match='quality-report'):
        validate_quality_gate(Path('unused.yaml'), None)
