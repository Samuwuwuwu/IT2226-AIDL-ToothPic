"""Compare strict box and center-based agreement on validation only."""

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

import yaml
from PIL import Image, ImageDraw

from aidl_ml.detection import CLASSES
from aidl_ml.detection.data import SOURCE_SCOPES, sha
from aidl_ml.detection.diagnostics import font, match_boxes, select_examples
from aidl_ml.detection.geometry import card, loose_pairs, sheets
from aidl_ml.detection.label_view import image_source
from aidl_ml.detection.train import digest


def agreement(annotations, predictions):
    strict, unmatched_p, unmatched_a = match_boxes(annotations, predictions)
    loose = loose_pairs(annotations, predictions, unmatched_p, unmatched_a)
    return strict, loose, unmatched_p, unmatched_a


def rates(counts):
    result = dict(counts)
    for name, matches in (('strict', counts['strict_matches']),
                          ('mutual_center', counts['strict_matches'] + counts['mutual_center_extra']),
                          ('either_center', counts['strict_matches'] + counts['center_extra'])):
        result[name + '_precision'] = matches / counts['predictions'] if counts['predictions'] else None
        result[name + '_recall'] = matches / counts['references'] if counts['references'] else None
    return result


def count_agreement(annotations, predictions):
    strict, loose, _, _ = agreement(annotations, predictions)
    return Counter(references=len(annotations), predictions=len(predictions), strict_matches=len(strict),
                   center_extra=len(loose),
                   mutual_center_extra=sum(p['prediction_center_in_reference'] and p['reference_center_in_prediction']
                                           for p in loose),
                   oversized_center_extra=sum(p['area_ratio'] > 2 for p in loose))


def read_view(dataset):
    config = yaml.safe_load(dataset.read_text(encoding='utf8'))
    root = Path(config['path']).resolve()
    source = image_source(root) or root
    rows = json.loads((root / 'provenance.json').read_text(encoding='utf8'))
    rows = {i: r for i, r in rows.items() if r['split'] == 'valid'}
    images = {p.stem: p for p in (source / 'images' / 'valid').iterdir() if p.is_file()}
    if set(rows) != set(images) or list(config['names']) != list(CLASSES):
        raise ValueError('Validation images or class order do not match the view')
    return rows, images, root


def run(checkpoint, original, merged, output, device='0', confidence=.25):
    from ultralytics import YOLO

    a_rows, images, _ = read_view(original)
    b_rows, b_images, _ = read_view(merged)
    if images != b_images:
        raise ValueError('Views must use exactly the same validation images')
    model = YOLO(str(checkpoint))
    if list(model.names.values()) != list(CLASSES):
        raise ValueError('Unexpected checkpoint classes')
    output.mkdir(parents=True, exist_ok=False)
    counts = {name: defaultdict(Counter) for name in ('original', 'merged')}
    sources = {name: defaultdict(Counter) for name in counts}
    examples = defaultdict(list)
    rendered = {}
    paths = [images[i] for i in sorted(images)]
    for start in range(0, len(paths), 8):
        batch = paths[start:start + 8]
        results = model.predict([str(p) for p in batch], device=device, imgsz=640,
                                conf=confidence, iou=.7, verbose=False)
        for path, result in zip(batch, results):
            preds = [{'target': CLASSES[int(c)], 'box': b, 'score': float(s)} for c, b, s in
                     zip(result.boxes.cls.tolist(), result.boxes.xyxyn.tolist(), result.boxes.conf.tolist())]
            for name, rows in (('original', a_rows), ('merged', b_rows)):
                row = rows[path.stem]
                anns = row['source_annotations']
                for cls in CLASSES:
                    aa = [a for a in anns if a['target'] == cls]
                    pp = [p for p in preds if p['target'] == cls]
                    counts[name][cls].update(count_agreement(aa, pp))
                for source in row['sources']:
                    scope = SOURCE_SCOPES.get(source, [])
                    aa = [a for a in anns if a['target'] in scope]
                    pp = [p for p in preds if p['target'] in scope]
                    sources[name][source].update(count_agreement(aa, pp))
                if name != 'merged':
                    continue
                strict, loose, up, ua = agreement(anns, preds)
                rendered[path.stem] = (anns, preds)
                for pair in loose:
                    ai, pi = pair['annotation'], pair['prediction']
                    a = anns[ai]
                    examples[a['target'], 'center_only'].append({'image_id': path.stem, 'index': ai,
                        'prediction': pi, 'source': a['source'], 'class': a['target'], 'outcome': 'center_only',
                        'label': f'IoU {pair["iou"]:.2f} | area {pair["area_ratio"]:.1f}x'})
                paired_p = {p['prediction'] for p in loose}
                paired_a = {p['annotation'] for p in loose}
                for pi in set(up) - paired_p:
                    p = preds[pi]
                    examples[p['target'], 'unmatched_prediction'].append({'image_id': path.stem, 'index': pi,
                        'source': '+'.join(row['sources']), 'class': p['target'], 'outcome': 'FP',
                        'label': f'Unmatched prediction, score {p["score"]:.2f}'})
                for ai in set(ua) - paired_a:
                    a = anns[ai]
                    examples[a['target'], 'unmatched_reference'].append({'image_id': path.stem, 'index': ai,
                        'source': a['source'], 'class': a['target'], 'outcome': 'FN',
                        'label': 'Unmatched reference'})
    cards, chosen = [], []
    for key in sorted(examples):
        for item in select_examples(examples[key], 1, 42):
            anns, preds = rendered[item['image_id']]
            if item['outcome'] == 'center_only':
                cards.append(card(images[item['image_id']], item, anns[item['index']]['box'],
                                  preds[item['prediction']]['box']))
            elif item['outcome'] == 'FP':
                cards.append(card(images[item['image_id']], item, preds[item['index']]['box']))
            else:
                cards.append(card(images[item['image_id']], item, anns[item['index']]['box']))
            chosen.append(item)
    sheets(cards, output / 'review', 'Validation disagreements | green: reference or prediction | orange: prediction')
    report = {'split': 'val', 'checkpoint_sha256': digest(checkpoint), 'confidence': confidence,
              'nms_iou': .7, 'strict_iou': .5, 'imgsz': 640,
              'views': {name: {'dataset_sha256': sha(data),
                              'classes': {c: rates(v) for c, v in counts[name].items()},
                              'overall': rates(sum(counts[name].values(), Counter())),
                              'sources': {s: rates(v) for s, v in sources[name].items()}}
                        for name, data in (('original', original), ('merged', merged))},
              'examples': chosen,
              'limitations': ['Center matches can reward oversized boxes and cannot prove tooth identity.',
                              'Source subsets overlap and use merged references within each source scope.',
                              'Unmatched predictions and references are not adjudicated clinical errors.']}
    (output / 'agreement.json').write_text(json.dumps(report, indent=2), encoding='utf8')
    return report


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--checkpoint', type=Path, required=True)
    p.add_argument('--original', type=Path, default=Path('data/detection/v3_source/dataset.yaml'))
    p.add_argument('--merged', type=Path, default=Path('data/detection/v3_family_quality/dataset.yaml'))
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--device', default='0')
    args = p.parse_args()
    report = run(args.checkpoint, args.original, args.merged, args.output, args.device)
    print(json.dumps({k: v['overall'] for k, v in report['views'].items()}, indent=2))


if __name__ == '__main__':
    main()
