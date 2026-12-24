"""Use an alternate label directory with existing source images in Ultralytics."""

import json
from contextlib import contextmanager
from pathlib import Path
from unittest.mock import patch

import yaml

from aidl_ml.detection.data import sha


def image_source(root):
    export = json.loads((root / 'export.json').read_text(encoding='utf8'))
    if 'image_source' not in export:
        return None
    source = Path(export['image_source']).resolve()
    if export.get('policy') not in ('aligned-family-instances-v1', 'aligned-family-instances-v2',
                                    'aligned-family-quality-v1', 'aligned-family-agreement-v1') or sha(source / 'export.json') != export['base_export_sha256']:
        raise ValueError('The label view or its source export changed')
    return source


def label_paths(paths, source, root, allow_test=False):
    result = []
    for path in paths:
        relative = Path(path).resolve().relative_to(source / 'images')
        splits = ('train', 'valid', 'test') if allow_test else ('train', 'valid')
        if len(relative.parts) != 2 or relative.parts[0] not in splits:
            raise ValueError(f'Image outside the label view: {path}')
        label = root / 'labels' / relative.with_suffix('.txt')
        if not label.is_file():
            raise ValueError(f'Missing merged label: {label}')
        result.append(str(label))
    return result


@contextmanager
def use_label_view(dataset):
    config = yaml.safe_load(Path(dataset).read_text(encoding='utf8'))
    root = Path(config['path']).resolve()
    from aidl_ml.detection.dataset_export import POLICY, V2_POLICY
    export = json.loads((root / 'export.json').read_text(encoding='utf8'))
    if export.get('policy') in {POLICY, V2_POLICY}:
        import ultralytics.data.dataset as dataset_module
        provenance = json.loads((root / 'provenance.json').read_text(encoding='utf8'))
        labels = {Path(row['image_path']).resolve(): root / 'labels' / row['split'] / (ident + '.txt')
                  for ident, row in provenance.items()}

        def canonical_labels(paths):
            result = []
            for path in paths:
                label = labels.get(Path(path).resolve())
                if label is None or not label.is_file():
                    raise ValueError(f'Image outside the canonical label view: {path}')
                result.append(str(label))
            return result

        with patch.object(dataset_module, 'img2label_paths', canonical_labels):
            yield
        return
    source = image_source(root)
    if source is None:
        yield
        return
    import ultralytics.data.dataset as dataset_module
    export = json.loads((root / 'export.json').read_text(encoding='utf8'))
    allow_test = export.get('policy') == 'aligned-family-agreement-v1'

    # Ultralytics normally infers labels next to each image. Redirect only
    # during ToothPic training/evaluation and only for this verified view.
    with patch.object(dataset_module, 'img2label_paths',
                      side_effect=lambda paths: label_paths(paths, source, root, allow_test=allow_test)):
        yield
