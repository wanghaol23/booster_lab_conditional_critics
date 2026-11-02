from pathlib import Path
import hashlib
import json
import subprocess

base = Path('/root/shared-nvme/k1-course-20261102')
repo = base / 'reference-109ae12c'
evidence = base / 'evidence'
subprocess.run(['git', 'init', str(repo)], check=True, stdout=subprocess.DEVNULL)
subprocess.run(['git', '-C', str(repo), 'config', 'user.name', 'Course K1 Experiment'], check=True)
subprocess.run(['git', '-C', str(repo), 'config', 'user.email', 'course-k1@localhost'], check=True)
subprocess.run(['git', '-C', str(repo), 'add', '.'], check=True)
subprocess.run(['git', '-C', str(repo), 'add', '-f', 'legged_lab/envs/booster/datasets/k1_motion_amp'], check=True)
subprocess.run(['git', '-C', str(repo), 'commit', '-qm', 'snapshot upstream 109ae12cb41b951acf6512c7616a9e675e7a03ff'], check=True)
manifest = {
    'source_commit': '109ae12cb41b951acf6512c7616a9e675e7a03ff',
    'archive_sha256': hashlib.sha256((base.parent / 'k1-reference-109ae12c.tar.gz').read_bytes()).hexdigest(),
    'source_files': {},
}
for path in sorted(repo.rglob('*')):
    if path.is_file() and '.git' not in path.parts and '__pycache__' not in path.parts:
        manifest['source_files'][str(path.relative_to(repo))] = hashlib.sha256(path.read_bytes()).hexdigest()
(evidence / 'source_manifest.json').write_text(json.dumps(manifest, indent=2) + '\n')
# Only redirect source hard-coded author log output to the persistent experiment path.
p = repo / 'legged_lab/scripts/train.py'
s = p.read_text().replace('"/Workspace/zhangyufeng/booster_lab/logs"', '"/root/shared-nvme/k1-course-20261102/logs"')
p.write_text(s)
subprocess.run(['git', '-C', str(repo), 'diff', '--binary', '--unified=0', '--output=' + str(evidence / 'launch_compatibility.patch')], check=True)
