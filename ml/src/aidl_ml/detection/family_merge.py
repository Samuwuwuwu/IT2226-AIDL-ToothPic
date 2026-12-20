"""Export a separate source-only view with aligned family annotations combined."""

import argparse
import json
import os
import tempfile
from collections import Counter, defaultdict
from pathlib import Path

import yaml

from aidl_ml.detection import CLASSES
from aidl_ml.detection.data import SOURCE_SCOPES, sha, yolo_line
from aidl_ml.detection.review import iou


def same_region(a, b, iou_threshold=0.5, containment_threshold=0.8):
    """Match overlapping boxes, including a small region inside a larger one."""
    intersection = max(0, min(a[2], b[2]) - max(a[0], b[0])) * max(0, min(a[3], b[3]) - max(a[1], b[1]))
    area = lambda box: (box[2] - box[0]) * (box[3] - box[1])
    return iou(a, b) >= iou_threshold or intersection / max(1e-12, min(area(a), area(b))) >= containment_threshold


def union_box(a, b):
    return [min(a[0], b[0]), min(a[1], b[1]), max(a[2], b[2]), max(a[3], b[3])]


def box_area(box):
    return (box[2] - box[0]) * (box[3] - box[1])


def fraction_inside(inner, outer):
    intersection = max(0, min(inner[2], outer[2]) - max(inner[0], outer[0])) * max(
        0, min(inner[3], outer[3]) - max(inner[1], outer[1]))
    return intersection / max(1e-12, box_area(inner))


def merge_family(evidence, anchors):
    """Merge likely duplicate instances while retaining separate source boxes.

    A box matching several existing instances is recorded as related evidence
    without enlarging or joining those instances.
    """
    preferred = {(a['target'], a['source'], a['source_image']) for a in anchors}
    groups = defaultdict(list)
    for e in evidence:
        if e['source'] == 'school':
            continue
        for a in e['projected'] or []:
            if a['target'] in CLASSES and a['kind'] != 'pseudo':
                groups[a['target'], e['source'], e['name']].append({
                    **a, 'source': e['source'], 'source_image': e['name']})
    result, stats = [], Counter()
    for target in CLASSES:
        clusters = []
        keys = sorted((k for k in groups if k[0] == target), key=lambda k: (k not in preferred, k))
        for key in keys:
            candidates = groups[key]
            stats['source_boxes'] += len(candidates)
            links = [[i for i, cluster in enumerate(clusters) if same_region(a['box'], cluster['box'])]
                     for a in candidates]
            incoming = Counter(i for matches in links for i in matches)
            additions = []
            for a, matches in zip(candidates, links):
                if not matches:
                    additions.append({**a, 'box': list(a['box']), 'merged_from': [a], 'related_evidence': []})
                    continue
                best = max(matches, key=lambda i: iou(a['box'], clusters[i]['box']))
                proposed = union_box(a['box'], clusters[best]['box'])
                bridges = any(i != best and same_region(proposed, c['box']) for i, c in enumerate(clusters))
                if len(matches) > 1 or incoming[best] > 1 or bridges:
                    clusters[best]['related_evidence'].append(a)
                    stats['ambiguous_source_boxes'] += 1
                else:
                    clusters[best]['box'] = proposed
                    clusters[best]['merged_from'].append(a)
                    stats['matched_source_boxes'] += 1
            clusters.extend(additions)
        result.extend(clusters)
    # Different ambiguous clusters can end up with the same serialized box.
    # Keep one YOLO target and retain all of its source evidence.
    unique = {}
    for a in result:
        key = yolo_line(a['target'], a['box'])
        if key in unique:
            unique[key]['merged_from'].extend(a['merged_from'])
            unique[key]['related_evidence'].extend(a['related_evidence'])
            stats['exact_duplicate_outputs'] += 1
        else:
            unique[key] = a
    stats['output_boxes'] = len(unique)
    return list(unique.values()), stats


def merge_family_refined(evidence, anchors):
    """Recover distinct instances under broad annotations from another source.

    Geometry is a heuristic. A broad box is replaced only when one source
    supplies at least two mostly contained, spatially separate boxes. The broad
    annotation remains linked to the resulting targets as evidence.
    """
    preferred = {(a['target'], a['source'], a['source_image']) for a in anchors}
    groups = defaultdict(list)
    for e in evidence:
        if e['source'] == 'school':
            continue
        for index, a in enumerate(e['projected'] or []):
            if a['target'] in CLASSES and a['kind'] != 'pseudo':
                groups[a['target'], e['source'], e['name']].append({
                    **a, 'source': e['source'], 'source_image': e['name'], 'source_box_index': index})

    result, unresolved, stats = [], [], Counter()
    for target in CLASSES:
        all_keys = sorted(k for k in groups if k[0] == target)
        stats['source_boxes'] += sum(len(groups[k]) for k in all_keys)
        # Augmented copies from one source are correlated. Use one copy per
        # source for target construction and keep the other copies as evidence.
        by_source = defaultdict(list)
        for key in all_keys:
            by_source[key[1]].append(key)
        representatives = {min(keys, key=lambda k: (k not in preferred, -len(groups[k]), k))
                           for keys in by_source.values()}
        keys = sorted(representatives, key=lambda k: (k not in preferred, k))
        variants = [a for k in all_keys if k not in representatives for a in groups[k]]
        stats['variant_source_boxes'] += len(variants)
        coarse = []
        fine_groups = defaultdict(list)
        for key in keys:
            for a in groups[key]:
                for other in keys:
                    if other[1:] == key[1:]:
                        continue
                    inside = [b for b in groups[other]
                              if box_area(b['box']) <= 0.65 * box_area(a['box'])
                              and fraction_inside(b['box'], a['box']) >= 0.85]
                    # Distinct boxes from one source image give evidence for
                    # separate instances. Overlapping fragments do not.
                    if any(not same_region(b['box'], c['box'], 0.15, 0.25)
                           for i, b in enumerate(inside) for c in inside[i + 1:]):
                        coarse.append(a)
                        break
                else:
                    fine_groups[key].append(a)
        stats['coarse_source_boxes'] += len(coarse)

        clusters = []
        for key in keys:
            candidates = fine_groups[key]
            links = [[i for i, c in enumerate(clusters) if same_region(a['box'], c['box'])]
                     for a in candidates]
            incoming = Counter(i for matches in links for i in matches)
            additions = []
            for a, matches in zip(candidates, links):
                if not matches:
                    additions.append({**a, 'box': list(a['box']), 'merged_from': [a], 'related_evidence': []})
                    continue
                best = max(matches, key=lambda i: iou(a['box'], clusters[i]['box']))
                proposed = union_box(a['box'], clusters[best]['box'])
                bridges = any(i != best and same_region(proposed, c['box']) for i, c in enumerate(clusters))
                if len(matches) > 1 or incoming[best] > 1 or bridges:
                    clusters[best]['related_evidence'].append(a)
                    stats['ambiguous_source_boxes'] += 1
                else:
                    # Strong agreement can combine extents. Containment alone
                    # keeps the preferred geometry and records the alternative.
                    if iou(a['box'], clusters[best]['box']) >= 0.5:
                        clusters[best]['box'] = proposed
                    clusters[best]['merged_from'].append(a)
                    stats['matched_source_boxes'] += 1
            clusters.extend(additions)

        for a in coarse:
            matches = [c for c in clusters if fraction_inside(c['box'], a['box']) >= 0.75]
            for c in matches:
                c['related_evidence'].append(a)
            if not matches:
                # A later merge may have changed the geometry. Keep the
                # original target if none of its finer evidence survived.
                clusters.append({**a, 'box': list(a['box']), 'merged_from': [a], 'related_evidence': []})
                stats['restored_coarse_boxes'] += 1
        for a in variants:
            matches = [c for c in clusters if same_region(a['box'], c['box'], 0.3, 0.8)]
            if matches:
                for c in matches:
                    c['related_evidence'].append(a)
                stats['linked_variant_boxes'] += 1
            else:
                unresolved.append(a)
                stats['unresolved_variant_boxes'] += 1
        result.extend(clusters)

    unique = {}
    for a in result:
        key = yolo_line(a['target'], a['box'])
        if key in unique:
            unique[key]['merged_from'].extend(a['merged_from'])
            unique[key]['related_evidence'].extend(a['related_evidence'])
            stats['exact_duplicate_outputs'] += 1
        else:
            unique[key] = a
    stats['output_boxes'] = len(unique)
    return list(unique.values()), stats, unresolved


def export_merged(base, registry, split_dir, output, policy='instances-v2'):
    run = json.loads((split_dir / 'run.json').read_text(encoding='utf8'))
    base_export = json.loads((base / 'export.json').read_text(encoding='utf8'))
    if run['version'] != 3 or sha(registry) != run['registry_sha256']:
        raise ValueError('Expected the frozen v3 registry')
    for name in ('train.jsonl', 'valid.jsonl'):
        if sha(split_dir / name) != run['files_sha256'][name]:
            raise ValueError(f'Changed split: {name}')
    if base_export['split_run_sha256'] != sha(split_dir / 'run.json') or base_export['include_pseudo']:
        raise ValueError('Expected the matching source-only v3 export')
    if output.exists():
        raise FileExistsError(output)
    provenance = json.loads((base / 'provenance.json').read_text(encoding='utf8'))
    ids = {i for i, r in provenance.items() if r['split'] in ('train', 'valid')}
    frozen = {}
    for split in ('train', 'valid'):
        with (split_dir / f'{split}.jsonl').open(encoding='utf8') as f:
            for r in map(json.loads, f):
                if r['image_id'] in frozen:
                    raise ValueError('Repeated family ID in frozen splits')
                frozen[r['image_id']] = (split, r['sha256'])
    if ids != set(frozen):
        raise ValueError('Base export does not match frozen train/validation IDs')
    images = {p.stem: p for split in ('train', 'valid') for p in (base / 'images' / split).iterdir() if p.is_file()}
    if set(images) != ids:
        raise ValueError('Base image files do not match frozen IDs')
    output.parent.mkdir(parents=True, exist_ok=True)
    totals, by_class, merged, seen = defaultdict(Counter), defaultdict(Counter), {}, set()
    with tempfile.TemporaryDirectory(prefix=output.name + '.building-', dir=output.parent) as tmp:
        stage = Path(tmp) / 'dataset'
        for split in ('train', 'valid'):
            (stage / 'labels' / split).mkdir(parents=True)
        with registry.open(encoding='utf8') as f:
            for row in map(json.loads, f):
                ident = row['image_id']
                if ident not in ids:
                    continue
                if ident in seen or row['sha256'] != frozen[ident][1]:
                    raise ValueError('Registry ID or image hash mismatch')
                seen.add(ident)
                split = frozen[ident][0]
                base_row = provenance[ident]
                if base_row['split'] != split:
                    raise ValueError('Base split mismatch')
                if policy == 'instances-v2':
                    annotations, stats, unresolved = merge_family_refined(row['evidence'], base_row['source_annotations'])
                else:
                    annotations, stats = merge_family(row['evidence'], base_row['source_annotations'])
                    unresolved = []
                if not annotations:
                    raise ValueError(f'Empty merged labels: {ident}')
                totals[split].update(stats)
                totals[split]['base_boxes'] += len(base_row['source_annotations'])
                for a in annotations:
                    by_class[split, a['target']].update(output_boxes=1)
                source_boxes = [(e['source'], a['target']) for e in row['evidence'] if e['source'] != 'school'
                                for a in (e['projected'] or []) if a['target'] in CLASSES and a['kind'] != 'pseudo']
                for _, target in source_boxes:
                    by_class[split, target].update(source_boxes=1)
                sources = sorted({source for source, _ in source_boxes})
                scopes = sorted(set().union(*(set(SOURCE_SCOPES.get(s, [])) for s in sources)))
                merged[ident] = {**base_row, 'sources': sources, 'coverage_assumed': scopes,
                                 'source_annotations': annotations, 'unresolved_source_evidence': unresolved}
                (stage / 'labels' / split / (ident + '.txt')).write_text(
                    '\n'.join(yolo_line(a['target'], a['box']) for a in annotations) + '\n', encoding='utf8')
        if seen != ids:
            raise ValueError('Missing registry families')
        image_root = (base / 'images').resolve()
        config = {'path': str(output.resolve()), 'train': str(image_root / 'train'),
                  'val': str(image_root / 'valid'), 'names': list(CLASSES)}
        (stage / 'dataset.yaml').write_text(yaml.safe_dump(config, sort_keys=False), encoding='utf8')
        (stage / 'provenance.json').write_text(json.dumps(merged), encoding='utf8')
        report = {'policy': 'aligned-family-' + policy, 'include_pseudo': False,
                  'image_source': str(base.resolve()), 'iou_threshold': 0.5, 'containment_threshold': 0.8,
                  'coarse_rule': {'min_containment': 0.85, 'max_child_area_ratio': 0.65,
                                  'distinct_child_iou': 0.15, 'distinct_child_overlap': 0.25},
                  'registry_sha256': sha(registry), 'split_run_sha256': sha(split_dir / 'run.json'),
                  'base_export_sha256': sha(base / 'export.json'), 'test': 'untouched and excluded',
                  'counts': dict(totals), 'classes': {f'{s}/{c}': dict(v) for (s, c), v in sorted(by_class.items())},
                  'note': 'Separate source instances remain separate. Related source evidence is retained. '
                          'V2 recovers distinct fine instances inside a broad annotation. Geometry is heuristic. '
                          'Images are read from the base export using the ToothPic label-view loader. '
                          'Source annotations may still disagree.'}
        (stage / 'export.json').write_text(json.dumps(report, indent=2), encoding='utf8')
        os.replace(stage, output)
    return report


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--base', type=Path, default=Path('data/detection/v3_source'))
    p.add_argument('--registry', type=Path, default=Path('data/curated/dental_registry_v1/manifest.jsonl'))
    p.add_argument('--split-dir', type=Path, default=Path('data/splits/dental_family_v3'))
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--policy', choices=('instances-v1', 'instances-v2'), default='instances-v2')
    args = p.parse_args()
    print(json.dumps(export_merged(args.base, args.registry, args.split_dir, args.output, args.policy), indent=2))


if __name__ == '__main__':
    main()
