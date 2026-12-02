"""Save remote progress and retrieve verified result archives before shutdown."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import tarfile
import time
import traceback

import paramiko


def main():
    root = Path(__file__).resolve().parents[1]
    config = json.loads((root / 'q4' / 'remote_connection.json').read_text(encoding='utf-8'))
    control = root / 'q4' / 'remote_job'
    control.mkdir(exist_ok=True)
    failures = 0
    while True:
        client = paramiko.SSHClient()
        client.load_host_keys(config['known_hosts_file'])
        try:
            client.connect(config['host'], port=config['port'], username=config['username'],
                           key_filename=config['key_file'], allow_agent=False, look_for_keys=False,
                           timeout=25, auth_timeout=25, banner_timeout=25)
            with client.open_sftp() as sftp:
                state = None
                for remote, local in [(config['deployment_status_file'], 'deployment_status.json'),
                                      (config['status_file'], 'status.json')]:
                    try:
                        with sftp.open(remote, 'r') as stream:
                            value = json.loads(stream.read())
                        temporary = control / (local + '.tmp')
                        temporary.write_text(json.dumps(value, indent=2, ensure_ascii=False), encoding='utf-8')
                        temporary.replace(control / local)
                        if local == 'status.json':
                            state = value
                    except (FileNotFoundError, json.JSONDecodeError):
                        continue
                if state and state.get('shutdown_archive_sha256'):
                    archive = root / 'q4' / 'archives' / Path(state['shutdown_archive']).name
                    archive.parent.mkdir(exist_ok=True)
                    partial = archive.with_suffix('.partial')
                    sftp.get(state['shutdown_archive'], str(partial))
                    with partial.open('rb') as stream:
                        actual = hashlib.file_digest(stream, 'sha256').hexdigest()
                    if actual != state['shutdown_archive_sha256']:
                        raise ValueError('Downloaded result archive SHA-256 mismatch')
                    partial.replace(archive)
                    with tarfile.open(archive) as tar:
                        members = [m for m in tar.getmembers()
                                   if m.name.startswith(('q4/result/', 'q4/runs/'))]
                        tar.extractall(root, members=members, filter='data')
                    (control / 'retrieval.json').write_text(json.dumps({
                        'status': 'downloaded_and_verified', 'archive': str(archive),
                        'sha256': actual, 'pipeline_status': state.get('pipeline_status'),
                        'job_id': state['job_id'], 'downloaded_at_unix': time.time(),
                    }, indent=2), encoding='utf-8')
                    print('RESULTS_DOWNLOADED_AND_VERIFIED', archive, flush=True)
                    return
                if state:
                    print('REMOTE_STATUS', state['status'], 'epoch', state.get('last_completed_epoch'), flush=True)
                else:
                    print('WAITING_FOR_REMOTE_TRAINING', flush=True)
            failures = 0
        except Exception as error:
            failures += 1
            print('MONITOR_RETRY', failures, type(error).__name__, str(error), flush=True)
            if failures >= 20:
                traceback.print_exc()
                return
        finally:
            client.close()
        time.sleep(30)


if __name__ == '__main__':
    main()
