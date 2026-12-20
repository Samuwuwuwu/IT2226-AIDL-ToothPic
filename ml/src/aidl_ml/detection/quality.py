"""Audit source-derived detection labels without changing or discarding images."""

import argparse
import hashlib
import html
import json
import math
from collections import Counter, defaultdict
from pathlib import Path

import yaml
from PIL import Image, ImageDraw, ImageOps

from aidl_ml.detection import CLASSES
from aidl_ml.detection.data import SOURCE_SCOPES, sha, yolo_line
from aidl_ml.detection.diagnostics import font
from aidl_ml.detection.family_merge import box_area, fraction_inside
from aidl_ml.detection.label_view import image_source
from aidl_ml.detection.review import iou


# These are review conventions for the intended detector. Source boxes can
# describe a different extent. The audit flags possible differences.
CONVENTIONS = {
    'caries': 'One visible caries lesion on a tooth surface.',
    'calculus': 'One distinct deposit on a tooth surface.',
    'hypodontia': 'One visible missing-tooth gap or identifiable arch position.',
    'mouth_ulcer': 'One visible ulcer, with separate ulcers kept apart.',
    'tooth_discoloration': 'One visibly discolored tooth, covering its visible crown.',
    'gingivitis': 'One contiguous visibly inflamed gum region.',
    'plaque': 'One contiguous visible plaque region on a tooth surface.',
}

# These conditions can be confused visually or co-occur. Overlap is a review
# signal, and cannot establish that either source label is wrong.
CONFUSABLE = {frozenset(pair) for pair in (
    ('calculus', 'tooth_discoloration'), ('calculus', 'plaque'),
    ('caries', 'tooth_discoloration'), ('caries', 'calculus'),
)}


def valid_box(box):
    return (isinstance(box, (list, tuple)) and len(box) == 4
            and all(isinstance(v, (int, float)) and math.isfinite(v) for v in box)
            and 0 <= box[0] < box[2] <= 1 and 0 <= box[1] < box[3] <= 1)


def annotation_sources(annotation):
    return {a['source'] for a in annotation.get('merged_from', [])} or {annotation.get('source', '?')}


def inspect_boxes(annotations, size):
    """Return review signals. A critical signal prevents automatic training."""
    flags = []

    def add(reason, severity, indices, detail):
        boxes = [annotations[i] for i in indices]
        flags.append({'reason': reason, 'severity': severity,
                      'classes': sorted({a.get('target', '?') for a in boxes}),
                      'sources': sorted(set().union(*(annotation_sources(a) for a in boxes))),
                      'boxes': [a.get('box') for a in boxes], 'detail': detail})

    good = []
    width, height = size
    scale = 640 / max(width, height)
    for i, a in enumerate(annotations):
        box, cls = a.get('box'), a.get('target')
        if cls not in CLASSES or not valid_box(box):
            add('invalid_box_or_class', 'critical', [i], 'Invalid normalized box or class.')
            continue
        good.append(i)
        w, h = (box[2] - box[0]) * width * scale, (box[3] - box[1]) * height * scale
        ratio = max(w / h, h / w)
        if min(w, h) < 4:
            add('tiny_box', 'review', [i], f'Short side {min(w, h):.1f}px at 640 input.')
        if ratio > (20 if cls in ('gingivitis', 'plaque') else 12):
            add('elongated_box', 'review', [i], f'Aspect ratio {ratio:.1f}:1.')
        if cls in ('caries', 'calculus', 'mouth_ulcer') and box_area(box) > .35:
            add('large_focal_box', 'review', [i], f'{box_area(box):.0%} of image.')
    for pos, i in enumerate(good):
        a = annotations[i]
        for j in good[pos + 1:]:
            b = annotations[j]
            overlap = iou(a['box'], b['box'])
            if a['target'] == b['target'] and overlap >= .55:
                add('same_class_overlap', 'critical' if overlap >= .9 else 'review',
                    [i, j], f'IoU {overlap:.2f}.')
            elif frozenset((a['target'], b['target'])) in CONFUSABLE and overlap >= .75:
                shared = annotation_sources(a) & annotation_sources(b)
                if shared:
                    add('co_located_labels', 'review', [i, j],
                        f'Same source labels both classes, IoU {overlap:.2f}.')
                else:
                    add('possible_label_conflict', 'critical' if overlap >= .85 else 'review',
                        [i, j], f'Different sources and classes, IoU {overlap:.2f}.')
    return flags


def inspect_evidence(row, registry_row):
    flags = []
    for e in registry_row.get('evidence', []):
        if e['source'] == 'school' or not e.get('projected'):
            continue
        m = e.get('match', {})
        method = m.get('method')
        weak = (method == 'sift_homography' and
                (m.get('correlation', 0) < .98 or m.get('inliers', 0) < 50 or m.get('overlap', 0) < .97))
        weak |= method == 'aligned' and m.get('correlation', 0) < .99
        if weak:
            a = next((a for a in e['projected'] if a['target'] in CLASSES), None)
            if a:
                flags.append({'reason': 'questionable_alignment', 'severity': 'review',
                              'classes': [a['target']], 'sources': [e['source']], 'boxes': [a['box']],
                              'detail': f'{method}: {json.dumps(m, sort_keys=True)}'})
    for a in row.get('unresolved_source_evidence', []):
        flags.append({'reason': 'unresolved_source_variant', 'severity': 'review',
                      'classes': [a['target']], 'sources': [a['source']], 'boxes': [a['box']],
                      'detail': 'A source copy has a box with no matched target.'})
    for a in row['source_annotations']:
        for b in a.get('related_evidence', []):
            if not valid_box(b.get('box')):
                continue
            ratio = max(box_area(a['box']), box_area(b['box'])) / min(box_area(a['box']), box_area(b['box']))
            if ratio >= 3 and max(fraction_inside(a['box'], b['box']), fraction_inside(b['box'], a['box'])) >= .8:
                flags.append({'reason': 'source_extent_disagreement', 'severity': 'review',
                              'classes': [a['target']], 'sources': sorted({a['source'], b['source']}),
                              'boxes': [a['box'], b['box']], 'detail': f'Area ratio {ratio:.1f}x.'})
    return flags


def choose_examples(flags, per_class=10):
    """Prioritize serious flags while spreading examples across reasons and sources."""
    chosen = []
    for cls in CLASSES:
        groups = defaultdict(list)
        for f in flags:
            if cls in f['classes']:
                groups[f['reason']].append(f)
        for group in groups.values():
            group.sort(key=lambda f: (f['severity'] != 'critical',
                       hashlib.sha256(f"42:{f['image_id']}:{f['detail']}".encode()).digest()))
        order = sorted(groups, key=lambda r: (not any(f['severity'] == 'critical' for f in groups[r]), r))
        used, sources = set(), set()
        while len(used) < per_class:
            added = False
            for reason in order:
                available = [f for f in groups[reason] if f['image_id'] not in used]
                if not available or len(used) >= per_class:
                    continue
                f = next((f for f in available if set(f['sources']) - sources), available[0])
                chosen.append((cls, f))
                used.add(f['image_id'])
                sources.update(f['sources'])
                added = True
            if not added:
                break
    return chosen


def render_review(examples, images, output):
    output.mkdir()
    by_class = defaultdict(list)
    for cls, flag in examples:
        by_class[cls].append(flag)
    links = []
    for cls, items in by_class.items():
        cards = []
        for item in items:
            with Image.open(images[item['image_id']]) as im:
                im = im.convert('RGB')
            w, h = im.size
            draw = ImageDraw.Draw(im)
            for i, box in enumerate(item['boxes']):
                if valid_box(box):
                    draw.rectangle(tuple(v * (w if j % 2 == 0 else h) for j, v in enumerate(box)),
                                   outline=('#22e871' if i == 0 else '#ff9a26'), width=max(3, round(w / 150)))
            thumb = ImageOps.contain(im, (450, 265))
            card = Image.new('RGB', (470, 360), '#182332')
            card.paste(thumb, ((470 - thumb.width) // 2, (265 - thumb.height) // 2))
            d = ImageDraw.Draw(card)
            d.text((8, 268), f'{" / ".join(item["classes"])} | {item["split"]} | {item["severity"]}',
                   fill='white', font=font(15))
            d.text((8, 290), item['reason'], fill='white', font=font(15))
            d.text((8, 313), ' + '.join(item['sources'])[:50], fill='#b9c9dd', font=font(13))
            d.text((8, 333), item['detail'][:65], fill='#b9c9dd', font=font(12))
            cards.append(card)
        sheet = Image.new('RGB', (940, 360 * ((len(cards) + 1) // 2)), '#101827')
        for i, card in enumerate(cards):
            sheet.paste(card, ((i % 2) * 470, (i // 2) * 360))
        name = cls + '.jpg'
        sheet.save(output / name, quality=89)
        links.append(f'<figure><a href="{name}"><img src="{name}"></a><figcaption>{html.escape(cls)}</figcaption></figure>')
    (output / 'index.html').write_text('<!doctype html><meta charset="utf-8"><title>Label quality review</title>'
        '<style>main{display:grid;grid-template-columns:repeat(auto-fit,minmax(300px,1fr))}img{width:100%}</style>'
        '<h1>Label quality review</h1><p>Green: first region. Orange: related region.</p><main>'
        + ''.join(links) + '</main>', encoding='utf8')


def view_images(source, provenance, assigned):
    images = {}
    for split in ('train', 'valid'):
        for path in (source / 'images' / split).iterdir():
            if not path.is_file() or path.stem in images or assigned.get(path.stem) != split:
                raise ValueError('Duplicate or misplaced image')
            images[path.stem] = path
    if set(images) != set(assigned) or set(provenance) != set(assigned):
        raise ValueError('Export and frozen split IDs differ')
    return images


def view_fingerprint(data, root, provenance, images):
    labels_hash, images_hash = hashlib.sha256(), hashlib.sha256()
    for ident in sorted(provenance):
        split = provenance[ident]['split']
        label = root / 'labels' / split / (ident + '.txt')
        for accumulator, path in ((labels_hash, label), (images_hash, images[ident])):
            accumulator.update(f'{split}:{ident}:{sha(path)}\n'.encode('ascii'))
    return {'dataset_sha256': sha(data), 'export_sha256': sha(root / 'export.json'),
            'provenance_sha256': sha(root / 'provenance.json'),
            'labels_sha256': labels_hash.hexdigest(), 'images_sha256': images_hash.hexdigest()}


def validate_quality_gate(data, report_path):
    if report_path is None:
        raise ValueError('Merged training requires --quality-report from a passing quality audit')
    report = json.loads(report_path.read_text(encoding='utf8'))
    if not report.get('training_gate_passed'):
        raise ValueError('The dataset quality audit did not pass')
    config = yaml.safe_load(data.read_text(encoding='utf8'))
    root = Path(config['path']).resolve()
    source = image_source(root) or root
    provenance = json.loads((root / 'provenance.json').read_text(encoding='utf8'))
    assigned = {ident: row['split'] for ident, row in provenance.items()}
    images = view_images(source, provenance, assigned)
    if report.get('fingerprint') != view_fingerprint(data, root, provenance, images):
        raise ValueError('The audited dataset, labels or images changed')


def audit(data, registry, split_dir, output, examples=10):
    config = yaml.safe_load(data.read_text(encoding='utf8'))
    root = Path(config['path']).resolve()
    source = image_source(root) or root
    provenance = json.loads((root / 'provenance.json').read_text(encoding='utf8'))
    export = json.loads((root / 'export.json').read_text(encoding='utf8'))
    frozen = json.loads((split_dir / 'run.json').read_text(encoding='utf8'))
    if sha(registry) != frozen['registry_sha256'] or sha(split_dir / 'run.json') != export['split_run_sha256']:
        raise ValueError('Registry or split does not match the export')
    assigned = {}
    for split in ('train', 'valid'):
        path = split_dir / f'{split}.jsonl'
        if sha(path) != frozen['files_sha256'][path.name]:
            raise ValueError(f'Frozen {split} split changed')
        with path.open(encoding='utf8') as stream:
            for row in map(json.loads, stream):
                if row['image_id'] in assigned:
                    raise ValueError('Family ID crosses splits')
                assigned[row['image_id']] = split
    if set(assigned) != set(provenance):
        raise ValueError('Export and frozen split IDs differ')
    images = view_images(source, provenance, assigned)

    output.mkdir(parents=True, exist_ok=False)
    flags, counts, coverage, structural = [], Counter(), defaultdict(Counter), []
    seen = set()
    with registry.open(encoding='utf8') as stream:
        for registry_row in map(json.loads, stream):
            ident = registry_row['image_id']
            if ident not in provenance:
                continue
            if ident in seen:
                raise ValueError('Duplicate registry family')
            seen.add(ident)
            row = provenance[ident]
            if row['split'] != assigned[ident]:
                raise ValueError('Split mismatch')
            with Image.open(images[ident]) as image:
                size = image.size
                image.verify()
            anns = row['source_annotations']
            try:
                expected = [yolo_line(a['target'], a['box']) for a in anns]
                actual = (root / 'labels' / row['split'] / (ident + '.txt')).read_text(encoding='utf8').splitlines()
                if expected != actual:
                    structural.append({'image_id': ident, 'reason': 'label_file_mismatch'})
            except (ValueError, OSError, KeyError):
                structural.append({'image_id': ident, 'reason': 'invalid_or_missing_label'})
            row_flags = inspect_boxes(anns, size) + inspect_evidence(row, registry_row)
            for f in row_flags:
                f.update(image_id=ident, split=row['split'])
            flags.extend(row_flags)
            counts[row['split'] + '_images'] += 1
            counts[row['split'] + '_boxes'] += len(anns)
            for source_name in row['sources']:
                source_targets = {a['target'] for e in registry_row['evidence'] if e['source'] == source_name
                                  for a in (e.get('projected') or [])}
                for cls in SOURCE_SCOPES.get(source_name, []):
                    c = coverage[source_name + '/' + cls]
                    c['in_scope_images'] += 1
                    c['without_reference'] += not any(a['target'] == cls for a in anns)
                    c['without_source_reference'] += cls not in source_targets
    if seen != set(provenance):
        raise ValueError('Registry is missing families')
    reasons = Counter(f['reason'] for f in flags)
    critical = Counter(f['reason'] for f in flags if f['severity'] == 'critical')
    by_class = defaultdict(Counter)
    for f in flags:
        for cls in f['classes']:
            by_class[cls][f['reason']] += 1
    report = {'fingerprint': view_fingerprint(data, root, provenance, images),
              'registry_sha256': sha(registry), 'counts': dict(counts), 'conventions': CONVENTIONS,
              'flags': dict(reasons), 'flags_by_class': {k: dict(v) for k, v in by_class.items()},
              'critical': dict(critical), 'structural_errors': structural, 'coverage': dict(coverage),
              'training_gate_passed': not critical and not structural,
              'gate_rule': 'No invalid labels, near-identical same-class boxes (IoU >= 0.90), or '
                           'near-identical confusable-class boxes without shared source support (IoU >= 0.85). '
                           'Shared-source co-location remains a review signal.',
              'limitations': ['Source scope does not certify negatives or complete annotation.',
                              'Geometric flags cannot establish clinical truth or patient independence.',
                              'Source subsets overlap; coverage is measured on merged references.']}
    (output / 'audit.json').write_text(json.dumps(report, indent=2), encoding='utf8')
    with (output / 'flags.jsonl').open('w', encoding='utf8') as stream:
        for f in flags:
            stream.write(json.dumps(f) + '\n')
    critical_flags = [f for f in flags if f['severity'] == 'critical']
    (output / 'critical.json').write_text(json.dumps(critical_flags, indent=2), encoding='utf8')
    render_review([('critical_conflicts', f) for f in critical_flags], images, output / 'critical_review')
    selected = choose_examples(flags, examples)
    (output / 'examples.json').write_text(json.dumps(selected, indent=2), encoding='utf8')
    render_review(selected, images, output / 'review')
    return report


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--data', type=Path, default=Path('data/detection/v3_family_quality/dataset.yaml'))
    p.add_argument('--registry', type=Path, default=Path('data/curated/dental_registry_v1/manifest.jsonl'))
    p.add_argument('--split-dir', type=Path, default=Path('data/splits/dental_family_v3'))
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--examples', type=int, default=10)
    args = p.parse_args()
    result = audit(args.data, args.registry, args.split_dir, args.output, args.examples)
    print(json.dumps({k: result[k] for k in ('counts', 'flags', 'critical', 'training_gate_passed')}, indent=2))


if __name__ == '__main__':
    main()
