"""Camera calibration and planar bird's-eye view (CVBook Chapters 10 and 11)."""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import shutil

import cv2
import numpy as np


def read_image(path):
    path = Path(path)
    image = cv2.imdecode(np.fromfile(path, dtype=np.uint8), cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError(f"Cannot read image: {path}")
    return image


def write_image(path, image):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    ok, encoded = cv2.imencode(path.suffix, image)
    if not ok:
        raise ValueError(f"Cannot encode image: {path}")
    encoded.tofile(path)


def write_json(path, data):
    Path(path).write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")


def positive(value):
    v = float(value)
    if not math.isfinite(v) or v <= 0:
        raise argparse.ArgumentTypeError("Expected a positive finite number")
    return v


def object_grid(pattern, square_mm):
    cols, rows = pattern
    points = np.zeros((cols * rows, 3), np.float32)
    points[:, :2] = np.mgrid[0:cols, 0:rows].T.reshape(-1, 2) * square_mm
    return points


def find_corners(image, pattern):
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    flags = cv2.CALIB_CB_ADAPTIVE_THRESH | cv2.CALIB_CB_NORMALIZE_IMAGE
    ok, corners = cv2.findChessboardCorners(gray, tuple(pattern), flags)
    if ok:
        return cv2.cornerSubPix(gray, corners, (11, 11), (-1, -1),
                                (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_MAX_ITER, 40, 1e-4))
    ok, corners = cv2.findChessboardCornersSB(gray, tuple(pattern), cv2.CALIB_CB_NORMALIZE_IMAGE)
    if not ok:
        raise ValueError(f"No complete {pattern[0]} x {pattern[1]} inner-corner grid detected")
    return corners.astype(np.float32)


def draw_points(image, points):
    image = image.copy()
    for i, (x, y) in enumerate(np.asarray(points).reshape(-1, 2)):
        xy = (int(round(x)), int(round(y)))
        cv2.circle(image, xy, 5, (0, 0, 255), 2)
        cv2.putText(image, str(i), (xy[0] + 7, xy[1] - 5),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 170, 0), 1, cv2.LINE_AA)
    return image


def board(args):
    """SVG is in millimetres; print at actual size and verify with a ruler."""
    cols, rows = args.pattern
    square = args.square_mm
    bw, bh = (cols + 1) * square, (rows + 1) * square
    if bw > 267 or bh > 175:
        raise ValueError("Board does not fit A4 landscape with margins; reduce square size")
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    left, top = (297 - bw) / 2, (210 - bh) / 2
    elements = ['<svg xmlns="http://www.w3.org/2000/svg" width="297mm" height="210mm" viewBox="0 0 297 210">',
                '<rect width="297" height="210" fill="white"/>']
    for row in range(rows + 1):
        for col in range(cols + 1):
            if (row + col) % 2 == 0:
                elements.append(f'<rect x="{left + col*square}" y="{top + row*square}" '
                                f'width="{square}" height="{square}" fill="black"/>')
    elements.append(f'<text x="148.5" y="202" text-anchor="middle" font-size="3" '
                    f'font-family="Arial">Inner corners {cols} x {rows}; square {square:g} mm; '
                    'A4 landscape; print at 100%; measure before use.</text></svg>')
    (output / 'chessboard_A4.svg').write_text('\n'.join(elements), encoding='utf-8')
    # High resolution preview; the SVG, not a rescaled screen image, is the print master.
    factor = 8
    preview = np.full((210 * factor, 297 * factor, 3), 255, np.uint8)
    for row in range(rows + 1):
        for col in range(cols + 1):
            if (row + col) % 2 == 0:
                x1, y1 = round((left + col*square)*factor), round((top + row*square)*factor)
                x2, y2 = round((left + (col+1)*square)*factor), round((top + (row+1)*square)*factor)
                preview[y1:y2, x1:x2] = 0
    write_image(output / 'chessboard_preview.png', preview)
    print(f"Print {output / 'chessboard_A4.svg'} at 100%; verify {square:g} mm squares.")


def calibrate(args):
    directory = Path(args.images).resolve()
    images = sorted(p for p in directory.iterdir() if p.suffix.lower() in {'.png', '.jpg', '.jpeg', '.bmp', '.tif', '.tiff'})
    if len(images) < 6:
        raise ValueError("Need at least 6 images; collect 15-25 varied views for the actual experiment")
    output = Path(args.output).resolve()
    if output == directory:
        raise ValueError("Use a separate output directory")
    output.mkdir(parents=True, exist_ok=True)
    grid = object_grid(args.pattern, args.square_mm)
    image_points, sources, skipped = [], [], []
    image_size = None
    for path in images:
        image = read_image(path)
        size = image.shape[1::-1]
        if image_size is not None and size != image_size:
            raise ValueError(f"Mixed image resolutions: {path} is {size}, expected {image_size}")
        image_size = size
        try:
            corners = find_corners(image, args.pattern)
        except ValueError as error:
            skipped.append({'file': str(path), 'reason': str(error)})
            print(f"Skipped {path.name}: {error}")
            continue
        image_points.append(corners)
        sources.append(path)
        write_image(output / 'corners' / f'{len(sources):03d}_{path.stem}.png', draw_points(image, corners))
    if len(sources) < 6:
        raise ValueError(f"Only {len(sources)} usable images; need at least 6, recommend 15-25")
    rms, K, distortion, rvecs, tvecs = cv2.calibrateCamera(
        [grid.copy() for _ in sources], image_points, image_size, None, None)
    if not np.isfinite(K).all() or not np.isfinite(distortion).all():
        raise ValueError("Calibration produced nonfinite parameters")
    errors = []
    for path, corners, rvec, tvec in zip(sources, image_points, rvecs, tvecs):
        projected, _ = cv2.projectPoints(grid, rvec, tvec, K, distortion)
        error = float(np.sqrt(np.mean(np.sum((projected - corners) ** 2, axis=2))))
        errors.append({'file': str(path), 'rms_px': error})
    coefficients = dict(zip(['k1', 'k2', 'rho1', 'rho2', 'k3'], distortion.ravel().tolist()))
    result = {'method': 'Zhang planar calibration / OpenCV calibrateCamera, five-parameter Brown model',
              'image_size_wh': list(image_size), 'pattern_inner_corners_cr': list(args.pattern),
              'square_mm': args.square_mm, 'camera_matrix': K.tolist(),
              'distortion_opencv_k1_k2_p1_p2_k3': distortion.ravel().tolist(),
              'distortion_course': coefficients, 'rms_px': float(rms),
              'views': errors, 'skipped': skipped}
    write_json(output / 'intrinsics.json', result)
    text = ('# Camera intrinsics\n\nImage resolution: %d x %d pixels\n\n' % image_size
            + 'K (pixels):\n\n```text\n' + np.array2string(K, precision=9) + '\n```\n\n'
            + '\n'.join(f'- {key}: {value:.12g}' for key, value in coefficients.items())
            + f'\n\nGlobal RMS reprojection error: {rms:.6f} pixels.\n'
            + f'\nUsable calibration views: {len(sources)}.\n'
            + '\nOpenCV p1 = course rho1; OpenCV p2 = course rho2.\n')
    (output / 'intrinsics.md').write_text(text, encoding='utf-8')
    print(f"Calibration: {len(sources)} views, RMS={rms:.4f} px; {output / 'intrinsics.json'}")
    if rms > 1:
        print('Review: RMS exceeds 1 pixel. Inspect corners, blur, board flatness and image diversity.')


def load_camera(path, image):
    data = json.loads(Path(path).read_text(encoding='utf-8-sig'))
    K = np.asarray(data['camera_matrix'], np.float64)
    d = np.asarray(data['distortion_opencv_k1_k2_p1_p2_k3'], np.float64).reshape(5)
    if list(image.shape[1::-1]) != data['image_size_wh']:
        raise ValueError('Wall photo resolution differs from calibration; use the same camera mode and size')
    if K.shape != (3, 3) or not np.isfinite(K).all() or not np.isfinite(d).all():
        raise ValueError('Invalid camera parameters')
    return K, d


def undistorted(args):
    image = read_image(args.image)
    K, d = load_camera(args.intrinsics, image)
    return image, cv2.undistort(image, K, d, None, K), K, d


def select(args):
    """Click known wall points in the order supplied by world_points_mm."""
    _, image, _, _ = undistorted(args)
    config = json.loads(Path(args.world_points).read_text(encoding='utf-8-sig'))
    world = np.asarray(config['world_points_mm'], np.float64)
    validate_points(world)
    scale = min(1.0, 1400 / image.shape[1], 850 / image.shape[0])
    preview = cv2.resize(image, None, fx=scale, fy=scale)
    # Actual resize dimensions avoid subpixel differences caused by rounding.
    sx, sy = preview.shape[1] / image.shape[1], preview.shape[0] / image.shape[0]
    points = []
    title = 'Click points in world-point order. Backspace: undo; Enter: save; Esc: cancel'
    def click(event, x, y, flags, param):
        if event == cv2.EVENT_LBUTTONDOWN and len(points) < len(world):
            points.append([x / sx, y / sy])
    cv2.namedWindow(title, cv2.WINDOW_AUTOSIZE)
    cv2.setMouseCallback(title, click)
    try:
        while True:
            shown = draw_points(preview, np.asarray(points).reshape(-1, 2) * [sx, sy])
            cv2.putText(shown, f'Point {len(points)}/{len(world)}', (15, 30),
                        cv2.FONT_HERSHEY_SIMPLEX, .8, (0, 0, 255), 2)
            cv2.imshow(title, shown)
            key = cv2.waitKey(30) & 0xFF
            if key == 27 or cv2.getWindowProperty(title, cv2.WND_PROP_VISIBLE) < 1:
                print('Selection cancelled; no file written.')
                return
            if key in (8, 127) and points:
                points.pop()
            if key in (10, 13) and len(points) == len(world):
                config['image_points_undistorted_px'] = points
                config['image_size_wh'] = list(image.shape[1::-1])
                config['source_image'] = str(Path(args.image).resolve())
                config['intrinsics_file'] = str(Path(args.intrinsics).resolve())
                Path(args.output).parent.mkdir(parents=True, exist_ok=True)
                write_json(args.output, config)
                print(f'Saved {args.output}')
                return
    finally:
        cv2.destroyAllWindows()


def validate_points(points):
    if points.ndim != 2 or points.shape[1] != 2 or len(points) < 4 or not np.isfinite(points).all():
        raise ValueError('Need at least four finite 2D points')
    if len(np.unique(points, axis=0)) != len(points) or np.linalg.matrix_rank(points - points.mean(axis=0)) < 2:
        raise ValueError('Duplicate or collinear point configuration')


def normalized_dlt(world, pixels):
    """Homogeneous linear least squares, Chapter 05; Hartley normalization."""
    world, pixels = np.asarray(world, np.float64), np.asarray(pixels, np.float64)
    validate_points(world)
    validate_points(pixels)
    if len(world) != len(pixels):
        raise ValueError('Point correspondence counts differ')
    def normalize(points):
        center = points.mean(axis=0)
        scale = math.sqrt(2) / np.linalg.norm(points - center, axis=1).mean()
        T = np.array([[scale, 0, -scale*center[0]], [0, scale, -scale*center[1]], [0, 0, 1]])
        return (T @ np.c_[points, np.ones(len(points))].T).T[:, :2], T
    w, Tw = normalize(world)
    p, Tp = normalize(pixels)
    A = []
    for (x, y), (u, v) in zip(w, p):
        A.extend([[-x, -y, -1, 0, 0, 0, u*x, u*y, u],
                  [0, 0, 0, -x, -y, -1, v*x, v*y, v]])
    A = np.asarray(A)
    if np.linalg.matrix_rank(A) < 8:
        raise ValueError('Degenerate correspondences; homography is not uniquely determined')
    _, _, Vt = np.linalg.svd(A, full_matrices=(len(A) < 9))
    H = np.linalg.inv(Tp) @ Vt[-1].reshape(3, 3) @ Tw
    if not np.isfinite(H).all() or np.linalg.matrix_rank(H) < 3:
        raise ValueError('Singular homography')
    return H / (H[2, 2] if abs(H[2, 2]) > 1e-12 else np.linalg.norm(H))


def make_maps(H, PBW, K, distortion, size):
    """IB -> physical plane -> undistorted pixels -> Brown distortion -> ID."""
    width, height = size
    mx = np.full((height, width), -1, np.float32)
    my = np.full((height, width), -1, np.float32)
    inverseK = np.linalg.inv(K)
    M = inverseK @ H @ PBW
    k1, k2, p1, p2, k3 = distortion
    for start in range(0, height, 128):
        stop = min(height, start + 128)
        u, v = np.meshgrid(np.arange(width), np.arange(start, stop))
        points = M @ np.stack([u.ravel(), v.ravel(), np.ones(u.size)])
        good = np.abs(points[2]) > 1e-10
        x = np.divide(points[0], points[2], out=np.full(u.size, np.nan), where=good)
        y = np.divide(points[1], points[2], out=np.full(u.size, np.nan), where=good)
        with np.errstate(over='ignore', invalid='ignore'):
            r2 = x*x + y*y
            radial = 1 + k1*r2 + k2*r2**2 + k3*r2**3
            xd = x*radial + 2*p1*x*y + p2*(r2 + 2*x*x)
            yd = y*radial + 2*p2*x*y + p1*(r2 + 2*y*y)
            pixel = K @ np.stack([xd, yd, np.ones(u.size)])
            good &= np.isfinite(pixel).all(axis=0) & (np.abs(pixel[2]) > 1e-10)
            uu = np.divide(pixel[0], pixel[2], out=np.full(u.size, -1.), where=good)
            vv = np.divide(pixel[1], pixel[2], out=np.full(u.size, -1.), where=good)
        good &= np.isfinite(uu) & np.isfinite(vv) & (np.abs(uu) < 1e7) & (np.abs(vv) < 1e7)
        mx[start:stop] = np.where(good, uu, -1).reshape(stop-start, width).astype(np.float32)
        my[start:stop] = np.where(good, vv, -1).reshape(stop-start, width).astype(np.float32)
    return mx, my


def birdseye(args):
    original, undist, K, d = undistorted(args)
    output = Path(args.output).resolve()
    source = Path(args.image).resolve()
    if source.is_relative_to(output):
        raise ValueError('Keep the input photo outside the output directory')
    output.mkdir(parents=True, exist_ok=True)
    if args.points:
        config = json.loads(Path(args.points).read_text(encoding='utf-8-sig'))
        world = np.asarray(config['world_points_mm'], np.float64)
        pixels = np.asarray(config['image_points_undistorted_px'], np.float64)
        if config.get('source_image') and Path(config['source_image']).resolve() != source:
            raise ValueError('Selected point file belongs to a different image')
        if config.get('intrinsics_file') and Path(config['intrinsics_file']).resolve() != Path(args.intrinsics).resolve():
            raise ValueError('Selected point file belongs to different intrinsics')
    else:
        pixels = find_corners(undist, args.pattern).reshape(-1, 2)
        world = object_grid(args.pattern, args.square_mm)[:, :2]
    H = normalized_dlt(world, pixels)
    projected = cv2.perspectiveTransform(world.astype(np.float64).reshape(-1, 1, 2), H).reshape(-1, 2)
    error = float(np.sqrt(np.mean(np.sum((projected - pixels)**2, axis=1))))
    xmin, ymin, xmax, ymax = args.bounds_mm
    if not np.isfinite(args.bounds_mm).all() or xmax <= xmin or ymax <= ymin:
        raise ValueError('Bounds must satisfy xmin < xmax and ymin < ymax')
    width = math.ceil((xmax-xmin) * args.pixels_per_mm)
    height = math.ceil((ymax-ymin) * args.pixels_per_mm)
    if min(width, height) < 2 or max(width, height, *original.shape[:2]) >= 32767 or width*height > 25_000_000:
        raise ValueError('Output must be at least 2x2, below 32767 per side and at most 25 megapixels')
    PBW = np.array([[1/args.pixels_per_mm, 0, xmin], [0, 1/args.pixels_per_mm, ymin], [0, 0, 1]])
    mx, my = make_maps(H, PBW, K, d, (width, height))
    bird = cv2.remap(original, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)
    valid = (mx >= 0) & (my >= 0) & (mx <= original.shape[1]-1) & (my <= original.shape[0]-1)
    write_image(output / 'undistorted.png', undist)
    write_image(output / 'correspondences.png', draw_points(undist, pixels))
    write_image(output / 'birdseye.png', bird)
    write_image(output / 'valid_mask.png', valid.astype(np.uint8)*255)
    shutil.copy2(source, output / ('original_wall' + source.suffix))
    camera = Path(args.intrinsics).resolve()
    if camera != output / 'intrinsics.json':
        shutil.copy2(camera, output / 'intrinsics.json')
    camera_md = camera.with_suffix('.md')
    if camera_md.is_file() and camera_md != output / 'intrinsics.md':
        shutil.copy2(camera_md, output / 'intrinsics.md')
    write_json(output / 'geometry.json', {
        'source_image': str(source), 'intrinsics_file': str(camera),
        'world_points_mm': world.tolist(), 'image_points_undistorted_px': pixels.tolist(),
        'H_world_to_undistorted': H.tolist(), 'P_bird_to_world': PBW.tolist(),
        'world_axes': 'origin=first indexed inner corner in auto mode; x=column direction, y=row direction',
        'bounds_mm': list(args.bounds_mm), 'pixels_per_mm': args.pixels_per_mm,
        'output_size_wh': [width, height], 'homography_rms_px': error,
        'valid_fraction': float(valid.mean()),
        'sampling': 'single cv2.remap from original distorted photo with bilinear interpolation'})
    print(f"Bird's-eye view: {width}x{height}; homography RMS={error:.4f} px; valid={valid.mean():.1%}")
    if error > 2:
        print('Review: homography RMS exceeds 2 pixels; inspect point ordering and physical measurements.')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='command', required=True)
    def add_pattern(p):
        p.add_argument('--pattern', type=int, nargs=2, default=[9, 6], metavar=('COLS', 'ROWS'))
        p.add_argument('--square-mm', type=positive, default=20)
    p = sub.add_parser('board', help='Create an A4 landscape printable chessboard')
    add_pattern(p)
    p.add_argument('--output', default='q3/assets')
    p.set_defaults(func=board)
    p = sub.add_parser('calibrate', help='Estimate intrinsics and five Brown coefficients')
    add_pattern(p)
    p.add_argument('--images', required=True)
    p.add_argument('--output', default='q3/calibration')
    p.set_defaults(func=calibrate)
    for command, function in [('select', select), ('birdseye', birdseye)]:
        p = sub.add_parser(command)
        p.add_argument('--image', required=True)
        p.add_argument('--intrinsics', required=True)
        if command == 'select':
            p.add_argument('--world-points', required=True)
            p.add_argument('--output', default='q3/points.json')
        else:
            add_pattern(p)
            p.add_argument('--points', help='Optional JSON of measured wall/image correspondences')
            p.add_argument('--bounds-mm', nargs=4, type=float, required=True, metavar=('XMIN','YMIN','XMAX','YMAX'))
            p.add_argument('--pixels-per-mm', type=positive, default=4)
            p.add_argument('--output', default='q3/result')
        p.set_defaults(func=function)
    args = parser.parse_args()
    if hasattr(args, 'pattern') and min(args.pattern) < 2:
        parser.error('At least two inner corners per dimension are required')
    try:
        args.func(args)
    except (ValueError, OSError, KeyError, cv2.error) as error:
        parser.exit(1, f'Error: {error}\n')


if __name__ == '__main__':
    main()
