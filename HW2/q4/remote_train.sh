#!/usr/bin/env bash
# Run from the uploaded HW2 directory. Input data must include images AND labels.
set -euo pipefail
cd "$(dirname "$0")/.."

python -c 'import torch; assert torch.cuda.is_available(), "CUDA unavailable: select a CUDA PyTorch image"; print(torch.cuda.get_device_name(0))'
python -m pip install -r requirements.txt

if [[ ! -f q4/dataset/data.yaml ]]; then
    python q4_yolo.py prepare --source q4/source/mydata --output q4/dataset
else
    # The prepared YAML may have been created on Windows; rebase it on this host.
    python - <<'PY'
from pathlib import Path
import yaml

config_path = Path("q4/dataset/data.yaml")
config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
config["path"] = str(config_path.parent.resolve())
config_path.write_text(yaml.safe_dump(config, sort_keys=False), encoding="utf-8")
PY
fi

run_name="${RUN_NAME:-speedbump_person_$(date +%Y%m%d_%H%M%S)}"
mkdir -p q4/logs
python -u q4_yolo.py train \
    --data q4/dataset/data.yaml --model yolov8n.pt \
    --epochs "${EPOCHS:-100}" --imgsz 640 --batch "${BATCH:-16}" \
    --device 0 --workers "${WORKERS:-8}" --project q4/runs --name "$run_name" \
    2>&1 | tee "q4/logs/${run_name}.log"

video="${VIDEO:-q4/source/sptest-video(1).mp4}"
python -u q4_yolo.py detect \
    --weights "q4/runs/${run_name}/weights/best.pt" \
    --video "$video" --device 0 --imgsz 640 --conf 0.25 --iou 0.45 \
    --output "q4/result/${run_name}.mp4" \
    2>&1 | tee "q4/logs/${run_name}_detect.log"

printf '\nCompleted: %s\n' "q4/result/${run_name}.mp4"
printf 'Download q4/result, q4/logs, and q4/runs/%s before releasing the instance.\n' "$run_name"
