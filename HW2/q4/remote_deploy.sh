#!/usr/bin/env bash
# Wait for a complete, verified upload, then start the supervised GPU pipeline.
set -euo pipefail
cd /root/HW2
mkdir -p q4/remote_job q4/logs
trap 'code=$?; if [[ "$code" != 0 ]]; then printf "Deployment failed (%s): %s\n" "$code" "$(date -Is)" >> q4/remote_job/deployment_failure.log; sync; sleep 300; /usr/local/bin/shutdown; fi' EXIT

bundle=/root/hw2_gpu_bundle.tar.gz
expected_bytes=2238361043
expected_sha256=2c01b8291436711447fd7b839a6a9cf0ca6dad34292f9b483a73802ad4d9b04c
deadline=$((SECONDS + 5400))
while true; do
    current=$(stat -c %s "$bundle" 2>/dev/null || echo 0)
    printf '{"stage":"uploading","bytes":%s,"expected_bytes":%s}\n' "$current" "$expected_bytes" > q4/remote_job/deployment_status.json
    if [[ "$current" -eq "$expected_bytes" ]]; then break; fi
    if [[ "$current" -gt "$expected_bytes" || "$SECONDS" -ge "$deadline" ]]; then
        echo 'Upload size or deadline check failed' >&2
        exit 1
    fi
    sleep 15
done
printf '{"stage":"verifying_and_extracting"}\n' > q4/remote_job/deployment_status.json
printf '%s  %s\n' "$expected_sha256" "$bundle" | sha256sum -c -
tar -xzf "$bundle" -C /root
cp /root/hw2_deploy_staging/q4_yolo.py /root/HW2/q4_yolo.py
cp /root/hw2_deploy_staging/q4/* /root/HW2/q4/
sed -i 's/\r$//' q4/remote_train.sh
export PATH="/root/hw2-gpu-env/bin:$PATH"
python - <<'PY'
from pathlib import Path
import json
import cv2
import torch
import yaml

root = Path('q4/dataset').resolve()
config_path = root / 'data.yaml'
config = yaml.safe_load(config_path.read_text(encoding='utf-8'))
assert config['names'] == ['person', 'speedbump'], config
config['path'] = str(root)
config_path.write_text(yaml.safe_dump(config, sort_keys=False), encoding='utf-8')
counts = {}
for split, expected in [('train', 9380), ('val', 2344)]:
    images = sorted((root / 'images' / split).glob('*'))
    labels = sorted((root / 'labels' / split).glob('*.txt'))
    assert len(images) == len(labels) == expected, (split, len(images), len(labels))
    assert {p.stem for p in images} == {p.stem for p in labels}
    for image in (images[0], images[-1]):
        assert cv2.imread(str(image)) is not None, image
    counts[split] = len(images)
cap = cv2.VideoCapture('q4/source/sptest-video(1).mp4')
assert cap.isOpened()
assert int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) == 316
cap.release()
assert torch.cuda.is_available()
assert Path('yolov8n.pt').is_file()
Path('q4/remote_job/remote_validation.json').write_text(json.dumps({
    'counts': counts, 'classes': config['names'], 'video_frames': 316,
    'gpu': torch.cuda.get_device_name(0), 'archive_sha256_verified': True,
}, indent=2), encoding='utf-8')
print('Remote data and CUDA verification passed', counts, flush=True)
PY
python -m pip freeze > q4/remote_job/environment.txt
printf '{"stage":"training_started"}\n' > q4/remote_job/deployment_status.json
trap - EXIT
exec env BATCH=32 WORKERS=8 EPOCHS=100 SHUTDOWN_DELAY_SECONDS=300 AUTO_SHUTDOWN=1 \
    python -u q4/remote_background.py
