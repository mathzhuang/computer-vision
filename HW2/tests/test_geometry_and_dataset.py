"""Checks for geometric accuracy and for preserving the course dataset split."""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np
import pytest
import yaml

from q3_birdseye import make_maps, normalized_dlt, object_grid, write_image
from q4_yolo import prepare


def fixture_dataset(root):
    """Artificial images/labels for software checks only, never assignment data."""
    root = Path(root)
    (root / 'images').mkdir(parents=True)
    (root / 'labels').mkdir()
    names = ['speedbump', 'person']  # Non-default order must survive preparation.
    (root / 'speedbump-person.yaml').write_text(yaml.safe_dump({'nc': 2, 'names': names}), encoding='utf-8')
    rng = np.random.default_rng(42)
    for i in range(6):
        image = rng.integers(0, 80, (96, 128, 3), dtype=np.uint8)
        cv2.rectangle(image, (12, 32), (52, 56), (0, 255, 255), -1)
        cv2.rectangle(image, (80, 24), (100, 72), (0, 180, 0), -1)
        write_image(root / 'images' / f'{i}.png', image)
        (root / 'labels' / f'{i}.txt').write_text(
            '0 0.25 0.458333 0.3125 0.25\n1 0.703125 0.5 0.15625 0.5\n', encoding='utf-8')
    for split, indices in [('train', range(4)), ('val', range(4, 6))]:
        (root / f'{split}.txt').write_text(
            '\n'.join(f'Z:\\old_workstation\\mydata\\images\\{i}.png' for i in indices), encoding='utf-8')
    return root


def test_homography_recovers_metric_plane():
    world = object_grid((9, 6), 20)[:, :2].astype(float) + [10000, -7000]
    known = np.array([[3.2, .2, 320], [-.1, 2.8, 240], [.0003, -.0004, 1.]])
    pixels = cv2.perspectiveTransform(world.reshape(-1, 1, 2), known).reshape(-1, 2)
    fitted = normalized_dlt(world, pixels)
    interior = np.array([[10050., -6950.], [10110., -6930.]])
    np.testing.assert_allclose(cv2.perspectiveTransform(interior[:, None], fitted),
                               cv2.perspectiveTransform(interior[:, None], known), atol=1e-7)


def test_four_point_homography_and_degenerate_rejection():
    world = np.array([[0., 0], [10, 0], [10, 10], [0, 10]])
    pixels = np.array([[30., 40], [80, 35], [75, 90], [35, 85]])
    fitted = normalized_dlt(world, pixels)
    np.testing.assert_allclose(cv2.perspectiveTransform(world[:, None], fitted).reshape(-1, 2), pixels, atol=1e-8)
    # Three of four collinear points cannot uniquely determine a homography.
    bad = np.array([[0., 0], [1, 0], [2, 0], [0, 1]])
    with pytest.raises(ValueError, match='Degenerate|collinear'):
        normalized_dlt(bad, bad)


def test_single_sampling_map_matches_opencv_projection():
    K = np.array([[650., 0, 320], [0, 660, 240], [0, 0, 1]])
    distortion = np.array([-.13, .04, .002, -.001, -.005])
    H = np.array([[3., .1, 300], [.2, 3.1, 230], [.0001, -.0003, 1.]])
    PBW = np.array([[.25, 0, -30], [0, .25, -20], [0, 0, 1.]])
    mx, my = make_maps(H, PBW, K, distortion, (80, 70))
    uv = np.array([[0., 0], [79, 69], [40, 35]])
    rays = (np.linalg.inv(K) @ H @ PBW @ np.c_[uv, np.ones(len(uv))].T).T
    rays /= rays[:, 2:3]
    expected, _ = cv2.projectPoints(rays, np.zeros(3), np.zeros(3), K, distortion)
    actual = np.array([[mx[int(y), int(x)], my[int(y), int(x)]] for x, y in uv])
    np.testing.assert_allclose(actual, expected.reshape(-1, 2), atol=3e-5)


def test_identity_sampling_map():
    mx, my = make_maps(np.eye(3), np.eye(3), np.eye(3), np.zeros(5), (30, 20))
    expected_x, expected_y = np.meshgrid(np.arange(30), np.arange(20))
    np.testing.assert_array_equal(mx, expected_x)
    np.testing.assert_array_equal(my, expected_y)


def test_prepare_repairs_paths_without_changing_names_or_split(tmp_path):
    source = fixture_dataset(tmp_path / 'original')
    output = tmp_path / 'prepared'
    prepare(argparse.Namespace(source=source, output=output, config='speedbump-person.yaml'))
    result = yaml.safe_load((output / 'data.yaml').read_text(encoding='utf-8'))
    assert result['names'] == ['speedbump', 'person']
    report = json.loads((output / 'dataset_report.json').read_text(encoding='utf-8'))
    assert report['counts']['train']['images'] == 4
    assert report['counts']['val']['images'] == 2
    assert (source / 'train.txt').read_text().startswith('Z:')
    for entry in report['files']:
        assert Path(entry['destination']).read_bytes() == Path(entry['image']).read_bytes()


def test_prepare_rejects_content_leakage(tmp_path):
    source = fixture_dataset(tmp_path / 'source')
    (source / 'images/4.png').write_bytes((source / 'images/0.png').read_bytes())
    with pytest.raises(ValueError, match='Identical image content'):
        prepare(argparse.Namespace(source=source, output=tmp_path / 'out', config='speedbump-person.yaml'))
    assert not (tmp_path / 'out').exists()


def test_prepare_darknet_pairs_preserves_class_ids(tmp_path):
    source = fixture_dataset(tmp_path / 'darknet')
    (source / 'speedbump-person.yaml').unlink()
    (source / 'obj.names').write_text('speedbump\nperson\n', encoding='utf-8')
    (source / 'images').rename(source / 'img')
    for label in (source / 'labels').glob('*.txt'):
        label.rename(source / 'img' / label.name)
    for split in ('train', 'val'):
        listing = source / (split + '.txt')
        listing.write_text(listing.read_text().replace('images', 'img'), encoding='utf-8')
    output = tmp_path / 'converted'
    prepare(argparse.Namespace(source=source, output=output, config='speedbump-person.yaml'))
    config = yaml.safe_load((output / 'data.yaml').read_text(encoding='utf-8'))
    assert config['names'] == ['speedbump', 'person']
    assert len(list((output / 'labels/train').glob('*.txt'))) == 4
    assert len(list((output / 'labels/val').glob('*.txt'))) == 2
    assert (output / 'labels/train/0000000.txt').read_bytes() == (source / 'img/0.txt').read_bytes()


@pytest.mark.parametrize('problem', ['missing', 'invalid'])
def test_prepare_rejects_missing_or_invalid_labels(tmp_path, problem):
    source = fixture_dataset(tmp_path / 'source')
    label = source / 'labels/0.txt'
    if problem == 'missing':
        label.unlink()
    else:
        label.write_text('0 .5 .5 2 .3\n', encoding='utf-8')
    with pytest.raises(ValueError, match='Missing label|Invalid normalized'):
        prepare(argparse.Namespace(source=source, output=tmp_path / 'out', config='speedbump-person.yaml'))
    assert not (tmp_path / 'out').exists()
