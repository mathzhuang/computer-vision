"""Prepare the course YOLOv8 data, train a detector and annotate a whole video."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import hashlib
import json
import math
from pathlib import Path
import shutil
import time

import cv2
import numpy as np
import yaml


def write_json(path, value):
    Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding='utf-8')


def class_names(config):
    names = config.get('names')
    if isinstance(names, dict):
        names = {int(k): str(v) for k, v in names.items()}
        if sorted(names) != list(range(len(names))):
            raise ValueError('Class IDs must be contiguous from 0')
        names = [names[i] for i in range(len(names))]
    if not isinstance(names, list) or len(names) != 2 or len(set(names)) != 2:
        raise ValueError('Expected the course two-class dataset; preserve the original names/ID order')
    if config.get('nc', len(names)) != len(names):
        raise ValueError('nc and names disagree')
    return names


def dataset_source(root, config_file):
    """Support both the course YOLOv8 layout and Darknet's paired img/*.jpg/*.txt."""
    config_path = root / config_file
    if config_path.is_file():
        config = yaml.safe_load(config_path.read_text(encoding='utf-8-sig'))
        image_root, label_root = root / 'images', root / 'labels'
        description = str(config_path)
    else:
        names_file = root / 'obj.names'
        if not names_file.is_file():
            raise ValueError(f'Neither {config_file} nor YOLOv4 obj.names exists in {root}')
        names = [name.strip() for name in names_file.read_text(encoding='utf-8-sig').splitlines() if name.strip()]
        config = {'nc': len(names), 'names': names}
        image_root = root / 'img'
        label_root = image_root
        description = str(names_file)
    return config, image_root, label_root, description


def prepare(args):
    """Validate and convert YOLOv8 or Darknet source into portable train/val folders."""
    root = Path(args.source).resolve()
    output = Path(args.output).resolve()
    config, image_root, label_root, config_path = dataset_source(root, args.config)
    names = class_names(config)
    if output.exists() and any(output.iterdir()):
        raise ValueError(f'Output is not empty; use a new directory: {output}')
    if output == root or root.is_relative_to(output):
        raise ValueError('Output directory must not contain the original dataset')
    files = sorted(p for p in image_root.rglob('*') if p.suffix.lower() in {'.jpg', '.jpeg', '.png', '.bmp', '.webp'})
    if not files:
        raise ValueError(f'No training images found under {image_root}')
    by_name = defaultdict(list)
    for path in files:
        by_name[path.name.lower()].append(path)
    file_set = {p.resolve() for p in files}
    def resolve_line(line, list_path):
        raw = line.strip().strip('"').replace('\\', '/')
        candidates = [(root / raw).resolve(), (list_path.parent / raw).resolve(), Path(raw).resolve()]
        parts = raw.split('/')
        for i, part in enumerate(parts):
            if part.lower() == 'images':
                candidates.append(image_root.joinpath(*parts[i+1:]).resolve())
        valid = {p for p in candidates if p in file_set}
        if len(valid) == 1:
            return valid.pop()
        fallback = by_name[parts[-1].lower()]
        if len(valid) > 1 or len(fallback) > 1:
            raise ValueError(f'Ambiguous image path; fix the list explicitly: {line}')
        if not fallback:
            raise ValueError(f'Image missing from extracted dataset: {line}')
        return fallback[0].resolve()
    splits = {}
    for split in ('train', 'val'):
        list_path = root / f'{split}.txt'
        lines = [s for s in list_path.read_text(encoding='utf-8-sig').splitlines() if s.strip()]
        paths = [resolve_line(line, list_path) for line in lines]
        if not paths or len(paths) != len(set(paths)):
            raise ValueError(f'{split}.txt is empty or contains duplicate image entries')
        splits[split] = paths
    if set(splits['train']) & set(splits['val']):
        raise ValueError('Train and validation sets overlap')
    records, counts, fingerprints = [], {}, {}
    for split, paths in splits.items():
        boxes = Counter()
        for image in paths:
            label = label_root / image.relative_to(image_root).with_suffix('.txt')
            if not label.is_file():
                raise ValueError(f'Missing label file (empty is allowed for backgrounds): {label}')
            image_hash = hashlib.sha256(image.read_bytes()).hexdigest()
            if image_hash in fingerprints and fingerprints[image_hash] != split:
                raise ValueError(f'Identical image content appears in both splits: {image}')
            fingerprints[image_hash] = split
            for line_number, line in enumerate(label.read_text(encoding='utf-8-sig').splitlines(), 1):
                if not line.strip():
                    continue
                parts = line.split()
                if len(parts) != 5:
                    raise ValueError(f'Expected detection labels (5 fields): {label}:{line_number}')
                values = np.asarray([float(p) for p in parts])
                cls, x, y, w, h = values
                if (not np.isfinite(values).all() or cls != int(cls) or not 0 <= cls < len(names)
                        or not (0 <= x <= 1 and 0 <= y <= 1 and 0 < w <= 1 and 0 < h <= 1)
                        or x-w/2 < -0.002 or x+w/2 > 1.002 or y-h/2 < -0.002 or y+h/2 > 1.002):
                    raise ValueError(f'Invalid normalized bounding box: {label}:{line_number}')
                boxes[int(cls)] += 1
            records.append((split, image, label, image_hash))
        counts[split] = {'images': len(paths), 'boxes_per_class': {names[i]: boxes[i] for i in range(len(names))}}
        if any(boxes[i] == 0 for i in range(len(names))):
            raise ValueError(f'{split} has no annotations for one of the two classes')
    # No output mutations until the source dataset has passed validation.
    for split in splits:
        (output / 'images' / split).mkdir(parents=True, exist_ok=True)
        (output / 'labels' / split).mkdir(parents=True, exist_ok=True)
    provenance = []
    for index, (split, image, label, digest) in enumerate(records):
        name = f'{index:07d}{image.suffix.lower()}'
        dest_image = output / 'images' / split / name
        dest_label = output / 'labels' / split / Path(name).with_suffix('.txt')
        shutil.copy2(image, dest_image)
        # Normalize encoding and line endings for the training loader.
        dest_label.write_text(label.read_text(encoding='utf-8-sig'), encoding='utf-8')
        provenance.append({'split': split, 'image': str(image), 'label': str(label),
                           'destination': str(dest_image), 'sha256': digest})
    yaml_config = {'path': output.as_posix(), 'train': 'images/train', 'val': 'images/val',
                   'nc': len(names), 'names': names}
    (output / 'data.yaml').write_text(yaml.safe_dump(yaml_config, allow_unicode=True, sort_keys=False), encoding='utf-8')
    write_json(output / 'dataset_report.json', {'source': str(root), 'source_config': config_path,
                                              'names': names, 'counts': counts, 'files': provenance})
    print(json.dumps(counts, indent=2, ensure_ascii=False))
    print(f"Prepared data: {output / 'data.yaml'}")


def train(args):
    from ultralytics import YOLO
    import torch
    if not Path(args.data).is_file():
        raise ValueError('Run prepare first and pass its data.yaml')
    if min(args.epochs, args.batch, args.imgsz) < 1:
        raise ValueError('epochs, batch, imgsz must be positive')
    device = args.device or ('0' if torch.cuda.is_available() else 'cpu')
    resume = getattr(args, 'resume', None)
    model = YOLO(str(Path(resume).resolve()) if resume else args.model)
    model.train(data=str(Path(args.data).resolve()), epochs=args.epochs, batch=args.batch,
                imgsz=args.imgsz, device=device, workers=getattr(args, 'workers', 0), seed=42, deterministic=True,
                project=str(Path(args.project).resolve()), name=args.name, exist_ok=False,
                patience=20, plots=True, cache=False, amp=device != 'cpu', resume=bool(resume))
    print(f'Training finished. Actual run directory: {model.trainer.save_dir}')


def detect(args):
    from ultralytics import YOLO
    import torch
    weights = Path(args.weights).resolve()
    source = Path(args.video).resolve()
    output = Path(args.output).resolve()
    if not weights.is_file() or not source.is_file():
        raise ValueError('Trained weights and source video must exist locally')
    if output == source or output.exists():
        raise ValueError('Use a new output file; input videos are never overwritten')
    if output.suffix.lower() != '.mp4':
        raise ValueError('Use .mp4 for the output video')
    if not 0 < args.conf < 1 or not 0 < args.iou <= 1:
        raise ValueError('Invalid confidence/IoU thresholds')
    model = YOLO(str(weights))
    names = class_names({'names': model.names})
    device = args.device or ('0' if torch.cuda.is_available() else 'cpu')
    capture = cv2.VideoCapture(str(source))
    if not capture.isOpened():
        raise ValueError(f'Cannot open video: {source}')
    fps = float(capture.get(cv2.CAP_PROP_FPS))
    if not math.isfinite(fps) or fps <= 0:
        capture.release()
        raise ValueError('Video has no valid FPS; transcode it first')
    expected = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
    output.parent.mkdir(parents=True, exist_ok=True)
    partial = output.with_name(output.stem + '.partial.mp4')
    if partial.exists():
        capture.release()
        raise ValueError(f'Remove or rename the incomplete output before retrying: {partial}')
    writer, frames, counts, start = None, 0, Counter(), time.monotonic()
    preview = None
    try:
        while True:
            ok, frame = capture.read()
            if not ok:
                break
            if writer is None:
                height, width = frame.shape[:2]
                writer = cv2.VideoWriter(str(partial), cv2.VideoWriter_fourcc(*'mp4v'), fps, (width, height))
                if not writer.isOpened():
                    raise ValueError('MP4 encoder failed to initialize')
            if frame.shape[:2] != (height, width):
                raise ValueError('Video dimensions change partway through the stream')
            result = model.predict(frame, imgsz=args.imgsz, conf=args.conf, iou=args.iou,
                                   device=device, verbose=False)[0]
            annotated = result.plot()
            writer.write(annotated)
            frames += 1
            for cls in result.boxes.cls.cpu().numpy().astype(int):
                counts[names[cls]] += 1
            if preview is None or len(result.boxes):
                if preview is None or preview[0] < len(result.boxes):
                    preview = (len(result.boxes), annotated.copy(), frames - 1)
            if frames % 100 == 0:
                print(f'{frames}/{expected if expected > 0 else "?"} frames; {frames/(time.monotonic()-start):.2f} inference fps', flush=True)
    finally:
        capture.release()
        if writer is not None:
            writer.release()
    if frames == 0:
        raise ValueError('No frames decoded')
    if expected > 0 and frames != expected:
        raise ValueError(f'Only {frames}/{expected} frames decoded; incomplete result kept at {partial}')
    # Decode the encoded output to verify actual frame count, FPS and dimensions.
    check = cv2.VideoCapture(str(partial))
    encoded_fps = check.get(cv2.CAP_PROP_FPS)
    decoded = 0
    try:
        while True:
            ok, frame = check.read()
            if not ok:
                break
            if frame.shape[:2] != (height, width):
                raise ValueError('Encoded video has an unexpected resolution')
            decoded += 1
    finally:
        check.release()
    if decoded != frames or abs(encoded_fps - fps) > .02:
        raise ValueError('Output video failed frame count or FPS verification')
    partial.rename(output)
    ok, encoded = cv2.imencode('.jpg', preview[1])
    if ok:
        encoded.tofile(output.with_suffix('.preview.jpg'))
    write_json(output.with_suffix('.json'), {
        'source': str(source), 'weights': str(weights), 'classes': names, 'output': str(output),
        'frames': frames, 'verified_output_frames': decoded, 'fps': fps,
        'size_wh': [width, height], 'conf': args.conf, 'iou': args.iou, 'imgsz': args.imgsz,
        'detections_per_class': {name: counts[name] for name in names},
        'preview_frame_zero_based': preview[2], 'elapsed_seconds': time.monotonic() - start,
        'audio': 'not copied; original image frame rate and dimensions preserved'})
    print(f'Saved and verified {output}: {frames} frames, {fps:g} fps, {width}x{height}')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='command', required=True)
    p = sub.add_parser('prepare', help='Validate labels and replace obsolete absolute paths')
    p.add_argument('--source', required=True, help='Extracted course YOLOv8 mydata directory')
    p.add_argument('--config', default='speedbump-person.yaml')
    p.add_argument('--output', default='q4/dataset')
    p.set_defaults(func=prepare)
    p = sub.add_parser('train')
    p.add_argument('--data', default='q4/dataset/data.yaml')
    p.add_argument('--model', default='yolov8n.pt')
    p.add_argument('--resume', help='Resume an interrupted training run from its last.pt')
    p.add_argument('--epochs', type=int, default=100)
    p.add_argument('--batch', type=int, default=8)
    p.add_argument('--workers', type=int, default=0, help='Data loader workers; use 8 on the remote GPU instance')
    p.add_argument('--imgsz', type=int, default=640)
    p.add_argument('--device')
    p.add_argument('--project', default='q4/runs')
    p.add_argument('--name', default='speedbump_person')
    p.set_defaults(func=train)
    p = sub.add_parser('detect')
    p.add_argument('--weights', required=True)
    p.add_argument('--video', required=True)
    p.add_argument('--output', default='q4/result/detected.mp4')
    p.add_argument('--conf', type=float, default=.25)
    p.add_argument('--iou', type=float, default=.45)
    p.add_argument('--imgsz', type=int, default=640)
    p.add_argument('--device')
    p.set_defaults(func=detect)
    args = parser.parse_args()
    try:
        args.func(args)
    except (ValueError, OSError, KeyError) as error:
        parser.exit(1, f'Error: {error}\n')


if __name__ == '__main__':
    main()
