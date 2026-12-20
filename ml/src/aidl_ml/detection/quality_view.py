"""Make a separate view with near-identical same-class targets consolidated."""

import argparse
import json
import os
import tempfile
from collections import Counter
from pathlib import Path

import yaml

from aidl_ml.detection.data import sha, yolo_line
from aidl_ml.detection.label_view import image_source
from aidl_ml.detection.review import iou


def deduplicate(annotations, threshold=.90):
    """Keep one target for near-identical same-class boxes and retain both records."""
    ranked = sorted(enumerate(annotations), key=lambda pair: (
        -len({a['source'] for a in pair[1]['merged_from']}), -len(pair[1]['merged_from']), pair[0]))
    kept, removed = [], []
    for index, annotation in ranked:
        matches = [(iou(annotation['box'], other['box']), i) for i, (_, other) in enumerate(kept)
                   if other['target'] == annotation['target']]
        overlap, match = max(matches, default=(0, -1))
        if overlap >= threshold:
            kept[match][1].setdefault('deduplicated_targets', []).append(annotation)
            removed.append(annotation['target'])
        else:
            kept.append((index, dict(annotation)))
    return [a for _, a in sorted(kept)], Counter(removed)


def export_view(parent, output):
    parent = parent.resolve()
    source = image_source(parent)
    export = json.loads((parent / 'export.json').read_text(encoding='utf8'))
    if source is None or export['policy'] != 'aligned-family-instances-v2':
        raise ValueError('Expected the family-instance v2 view')
    if output.exists():
        raise FileExistsError(output)
    provenance = json.loads((parent / 'provenance.json').read_text(encoding='utf8'))
    output.parent.mkdir(parents=True, exist_ok=True)
    counts = Counter()
    with tempfile.TemporaryDirectory(prefix=output.name + '.building-', dir=output.parent) as tmp:
        stage = Path(tmp) / 'view'
        for split in ('train', 'valid'):
            (stage / 'labels' / split).mkdir(parents=True)
        for ident, row in provenance.items():
            split = row['split']
            if split not in ('train', 'valid'):
                raise ValueError('Test data cannot be included in this view')
            annotations = row['source_annotations']
            expected = [yolo_line(a['target'], a['box']) for a in annotations]
            if (parent / 'labels' / split / (ident + '.txt')).read_text(encoding='utf8').splitlines() != expected:
                raise ValueError(f'Parent labels differ from provenance: {ident}')
            row['source_annotations'], removed = deduplicate(annotations)
            for cls, n in removed.items():
                counts[split + '/' + cls] += n
            lines = [yolo_line(a['target'], a['box']) for a in row['source_annotations']]
            (stage / 'labels' / split / (ident + '.txt')).write_text('\n'.join(lines) + '\n', encoding='utf8')
        (stage / 'provenance.json').write_text(json.dumps(provenance), encoding='utf8')
        config = yaml.safe_load((parent / 'dataset.yaml').read_text(encoding='utf8'))
        config['path'] = str(output.resolve())
        (stage / 'dataset.yaml').write_text(yaml.safe_dump(config, sort_keys=False), encoding='utf8')
        for key, n in counts.items():
            split, cls = key.split('/', 1)
            export['counts'][split]['output_boxes'] -= n
            export['classes'][key]['output_boxes'] -= n
        report = {**export, 'policy': 'aligned-family-quality-v1', 'parent_view': str(parent),
                  'parent_export_sha256': sha(parent / 'export.json'),
                  'parent_provenance_sha256': sha(parent / 'provenance.json'),
                  'deduplication_iou': .90, 'consolidated_targets': dict(counts),
                  'note': 'Near-identical same-class targets are consolidated. Original targets remain in deduplicated_targets.'}
        (stage / 'export.json').write_text(json.dumps(report, indent=2), encoding='utf8')
        os.replace(stage, output)
    return report


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--parent', type=Path, default=Path('data/detection/v3_family_merged'))
    p.add_argument('--output', type=Path, required=True)
    args = p.parse_args()
    print(json.dumps(export_view(args.parent, args.output)['consolidated_targets'], indent=2))


if __name__ == '__main__':
    main()
