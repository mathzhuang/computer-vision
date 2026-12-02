"""Run the GPU training/video pipeline independently of an SSH connection."""
from __future__ import annotations

import csv
from datetime import datetime
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tarfile
import time
from zoneinfo import ZoneInfo


def now():
    return datetime.now(ZoneInfo('Asia/Shanghai')).isoformat(timespec='seconds')


def main():
    root = Path(__file__).resolve().parents[1]
    control = root / 'q4' / 'remote_job'
    control.mkdir(exist_ok=True)
    run_name = os.environ.get('RUN_NAME') or datetime.now(ZoneInfo('Asia/Shanghai')).strftime('gpu_3090_%Y%m%d_%H%M%S')
    state = {'job_id': run_name, 'status': 'starting', 'supervisor_pid': os.getpid(),
             'started_at': now(), 'directory': str(root), 'device': '0',
             'model': 'yolov8n.pt', 'epochs_max': int(os.environ.get('EPOCHS', '100')),
             'batch': int(os.environ.get('BATCH', '32')), 'workers': int(os.environ.get('WORKERS', '8')),
             'training_directory': str(root / 'q4' / 'runs' / run_name),
             'output_video': str(root / 'q4' / 'result' / (run_name + '.mp4')),
             'pipeline_log': str(control / (run_name + '.log'))}

    def save():
        state['updated_at'] = now()
        temporary = control / 'status.json.tmp'
        temporary.write_text(json.dumps(state, indent=2, ensure_ascii=False), encoding='utf-8')
        temporary.replace(control / 'status.json')

    save()
    env = os.environ.copy()
    env['PATH'] = str(Path(sys.executable).parent) + os.pathsep + env.get('PATH', '')
    env.update(RUN_NAME=run_name, BATCH=str(state['batch']), WORKERS=str(state['workers']),
               EPOCHS=str(state['epochs_max']), PYTHONUNBUFFERED='1', MPLBACKEND='Agg',
               OMP_NUM_THREADS='8', MKL_NUM_THREADS='8')
    exit_code = 1
    try:
        with Path(state['pipeline_log']).open('w', encoding='utf-8') as log:
            child = subprocess.Popen(['bash', 'q4/remote_train.sh'], cwd=root, env=env,
                                     stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT,
                                     start_new_session=True)
            state.update(status='running', child_pid=child.pid)
            save()
            while child.poll() is None:
                metrics = Path(state['training_directory']) / 'results.csv'
                if metrics.is_file():
                    try:
                        rows = list(csv.DictReader(metrics.read_text(encoding='utf-8').splitlines()))
                        if rows:
                            state['last_completed_epoch'] = int(rows[-1]['epoch'].strip())
                            state['latest_metrics'] = {k.strip(): v.strip() for k, v in rows[-1].items()}
                    except (OSError, ValueError, KeyError, AttributeError):
                        pass
                save()
                time.sleep(10)
            exit_code = child.returncode
            state.update(exit_code=exit_code, ended_at=now())
            state['status'] = 'complete' if exit_code == 0 and Path(state['output_video']).is_file() else 'failed'
            save()
    except Exception as error:
        state.update(status='failed', error=repr(error), exit_code=exit_code, ended_at=now())
        save()

    state['pipeline_status'] = state['status']
    save()
    archive = Path(os.environ.get('RESULT_ARCHIVE_DIR', str(root / 'q4' / 'archives'))) / f'{run_name}_results.tar.gz'
    archive.parent.mkdir(parents=True, exist_ok=True)
    paths = [Path(state['pipeline_log']), Path(state['output_video']),
             Path(state['training_directory']), root / 'q4_yolo.py',
             root / 'q4' / 'remote_train.sh', root / 'q4' / 'remote_background.py',
             root / 'q4' / 'data_audit.json', root / 'requirements.txt', control / 'status.json',
             control / 'environment.txt', control / 'remote_validation.json']
    detection_report = Path(state['output_video']).with_suffix('.json')
    preview = Path(state['output_video']).with_suffix('.preview.jpg')
    paths.extend([detection_report, preview])
    state['shutdown_archive'] = str(archive)
    try:
        with tarfile.open(archive, 'w:gz', compresslevel=1) as tar:
            for path in paths:
                if path.is_file():
                    tar.add(path, arcname=path.relative_to(root).as_posix(), recursive=False)
                elif path.is_dir():
                    tar.add(path, arcname=path.relative_to(root).as_posix(), recursive=True)
        with archive.open('rb') as stream:
            digest = hashlib.file_digest(stream, 'sha256').hexdigest()
        archive.with_suffix(archive.suffix + '.sha256').write_text(digest + '\n', encoding='ascii')
        state['shutdown_archive_sha256'] = digest
    except Exception as error:
        state['archive_error'] = repr(error)

    manifest = archive.with_suffix('.status.json')
    manifest.write_text(json.dumps(state, indent=2, ensure_ascii=False), encoding='utf-8')
    os.sync()

    if os.environ.get('AUTO_SHUTDOWN', '1') != '1':
        state['auto_shutdown'] = False
        save()
        return

    delay = max(0, int(os.environ.get('SHUTDOWN_DELAY_SECONDS', '300')))
    state['status'] = 'shutting_down'
    state['shutdown_delay_seconds'] = delay
    save()
    time.sleep(delay)
    shutdown = Path(os.environ.get('SHUTDOWN_COMMAND', '/usr/local/bin/shutdown'))
    if shutdown.is_file() and os.access(shutdown, os.X_OK):
        try:
            with Path(state['pipeline_log']).open('a', encoding='utf-8') as log:
                result = subprocess.run([str(shutdown)], stdin=subprocess.DEVNULL,
                                        stdout=log, stderr=subprocess.STDOUT, timeout=60)
            state['shutdown_exit_code'] = result.returncode
            state['status'] = 'shutdown_requested' if result.returncode == 0 else 'shutdown_command_failed'
        except Exception as error:
            state.update(status='shutdown_command_failed', shutdown_error=repr(error))
    else:
        state['status'] = 'shutdown_command_missing'
    save()
    print(json.dumps(state, ensure_ascii=False), flush=True)


if __name__ == '__main__':
    main()
