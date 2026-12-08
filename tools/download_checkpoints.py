#!/usr/bin/env python3
"""Download and verify checkpoint assets without recording credentials."""
import hashlib
import json
import os
from pathlib import Path
import subprocess
import urllib.parse
import urllib.request

ROOT = Path(__file__).resolve().parents[1]
REPO = 'Vermouth145/fog-causal-detection'
TAG = 'v1.0.0'


class SafeRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        redirected = super().redirect_request(req, fp, code, msg, headers, newurl)
        if redirected is not None and urllib.parse.urlsplit(req.full_url).netloc != urllib.parse.urlsplit(newurl).netloc:
            redirected.remove_header('Authorization')
        return redirected


def credentials():
    token = os.environ.get('GITHUB_TOKEN')
    if token:
        return token
    env = os.environ.copy()
    env.update(GIT_TERMINAL_PROMPT='0', GCM_INTERACTIVE='Never')
    try:
        result = subprocess.run(['git', '-c', 'credential.interactive=never', 'credential', 'fill'],
                                input='protocol=https\nhost=github.com\n\n', text=True,
                                stdout=subprocess.PIPE, stderr=subprocess.PIPE, env=env, check=True)
    except (OSError, subprocess.CalledProcessError):
        raise SystemExit('Sign in with Git credential manager, or set GITHUB_TOKEN locally with repository read access.')
    pairs = dict(line.split('=', 1) for line in result.stdout.splitlines() if '=' in line)
    if not pairs.get('password'):
        raise SystemExit('No GitHub credential available. Configure Git credentials or set GITHUB_TOKEN locally.')
    return pairs['password']


def sha256(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def main():
    models = json.loads((ROOT / 'provenance/models.json').read_text())
    pending = []
    for model in models:
        target = (ROOT / model['checkpoint']).resolve()
        if ROOT not in target.parents:
            raise SystemExit('Invalid checkpoint path in manifest.')
        if target.exists():
            if sha256(target) != model['checkpoint_sha256']:
                raise SystemExit('Existing checkpoint hash differs; inspect it before replacing: ' + target.name)
            print('Verified existing checkpoint:', target.name)
        else:
            pending.append((model, target))
    if not pending:
        return
    token = credentials()
    opener = urllib.request.build_opener(SafeRedirect())
    headers = {'Authorization': 'Bearer ' + token, 'User-Agent': 'fog-causal-checkpoint-download',
               'Accept': 'application/vnd.github+json', 'X-GitHub-Api-Version': '2022-11-28'}
    request = urllib.request.Request('https://api.github.com/repos/' + REPO + '/releases/tags/' + TAG, headers=headers)
    with opener.open(request, timeout=60) as response:
        release = json.load(response)
    assets = {asset['name']: asset for asset in release['assets']}
    for model, target in pending:
        if target.name not in assets:
            raise SystemExit('Release is missing ' + target.name)
        target.parent.mkdir(parents=True, exist_ok=True)
        request_headers = dict(headers, Accept='application/octet-stream')
        request = urllib.request.Request(assets[target.name]['url'], headers=request_headers)
        partial = target.with_suffix(target.suffix + '.part')
        h = hashlib.sha256()
        with opener.open(request, timeout=120) as response, partial.open('wb') as f:
            while True:
                chunk = response.read(1024 * 1024)
                if not chunk:
                    break
                h.update(chunk)
                f.write(chunk)
        if h.hexdigest() != model['checkpoint_sha256']:
            raise SystemExit('Downloaded hash differs; the .part file was retained for inspection: ' + target.name)
        partial.replace(target)
        print('Downloaded and verified:', target.name)


if __name__ == '__main__':
    main()
