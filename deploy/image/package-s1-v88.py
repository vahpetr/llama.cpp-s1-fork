#!/usr/bin/env python3
# [TAG_RAD1_V88] Keep the original text runtime under text/serve.
"""Stage the media layer. Accept only trusted local build outputs."""
import argparse
import hashlib
import json
from pathlib import Path
import re
import shutil
import runpy

HERE = Path(__file__).resolve().parent
PROGRAMS = ('bin/radiance', 'bin/llama-rad1-direct')
PLUGINS = ('architectures/qwen4exp_fp8.so', 'kernels/libavx.so', 'kernels/libgeneric.so',
           'kernels/libhalo.so', 'kernels/libref.so', 'kernels/spechub.so')
UI_TYPES = {'.png', '.ico', '.svg', '.webmanifest', '.html', '.css', '.js', '.json'}


def check(condition, message):
    if not condition:
        raise ValueError(message)


def sha(path):
    with path.open('rb') as src:
        return hashlib.file_digest(src, 'sha256').hexdigest()


def stage(hip, ui, output):
    output.mkdir(mode=0o700)
    root = output/'opt/rad1'
    vision = root/'vision'
    assets = output/'opt/s1-ui-v88'
    manifest = {}

    def copy(src, dest, mode=0o444):
        check(src.is_file() and src == src.resolve() and src.stat().st_size, 'unexpected input')
        dest.parent.mkdir(parents=True, mode=0o755, exist_ok=True)
        with src.open('rb') as data, dest.open('xb') as f:
            shutil.copyfileobj(data, f)
        dest.chmod(mode)
        name = dest.relative_to(output).as_posix()
        check(sha(src) == sha(dest), 'changed source '+name)
        manifest[name] = sha(dest)

    pins = {}
    for name in (*PROGRAMS, *PLUGINS):
        src = name if name in PROGRAMS else 'radiance_home/'+name
        pins[src] = sha(hip/src)
        copy(hip/src, vision/name, 0o555)
    check((hip/'runtime.sha256').read_text() == ''.join(f'{v}  {k}\n' for k,v in pins.items()),
          'wrong program or plugin set')
    previous = json.loads((HERE/'runtime-v86.json').read_bytes())['payload']
    for name in ('deepseek41', 'hyv4flash', 'mistrallarge5', 'museglimmer'):
        rel = 'architectures/' + name + '.so'
        copy(hip/'radiance_home'/rel, vision/rel, 0o555)
    copy(HERE/'rad1-v85', root/'text/serve', 0o555)
    check(sha(root/'text/serve') == previous['/opt/rad1/serve'], 'text launcher mismatch')
    copy(HERE/'serve', root/'serve', 0o555)
    profiles = dict(runpy.run_path(str(HERE/'package-s1-v85.py'))['profiles'](HERE.parents[1]))
    for name in ('flashnext', 'mistral5', 'deepseek41', 'hy41', 'muse'):
        data = profiles[name]
        off = '    mm-max-patches: 0\n'
        check(data.count(off) == 1, 'unexpected media profile')
        path = vision/(name + '.yaml')
        path.write_text(data.replace(off, ''))
        path.chmod(0o444)
        manifest[path.relative_to(output).as_posix()] = sha(path)
    copy(HERE/'serve-vision', root/'serve-vision', 0o555)
    copy(HERE/'qwen4-vision-v88.yaml', vision/'qwen4.yaml')
    copy(HERE/'qwen4-prealloc-v88.yaml', vision/'qwen4-prealloc.yaml')
    base = (vision/'qwen4.yaml').read_bytes()
    option = b'    kv-prealloc: on\n'
    check((vision/'qwen4-prealloc.yaml').read_bytes() == base + option, 'inconsistent profiles')
    check(base.count(b'    max-num-seqs: 2\n') == base.count(b'  max-in-flight: 1\n') == 1,
          'unexpected slot defaults')
    for count in (1, 2, 3):
        data = base.replace(b'    max-num-seqs: 2\n', b'    max-num-seqs: %d\n' % count)
        data = data.replace(b'  max-in-flight: 1\n', b'  max-in-flight: %d\n' % count)
        for suffix, extra in (('', b''), ('-prealloc', option)):
            path = vision/f'qwen4-{count}{suffix}.yaml'
            path.write_bytes(data + extra)
            path.chmod(0o444)
            manifest[path.relative_to(output).as_posix()] = sha(path)
    copy(HERE/'NOTICE-v88.md', vision/'NOTICE.md')
    check(json.loads((ui/'build.json').read_bytes()) == {'version':'s1-v88'}, 'UI build ID')
    check((ui/'index.html').is_file(), 'missing UI index')
    for path in sorted(ui.rglob('*')):
        check(not path.is_symlink(), 'unexpected UI symlink')
        if path.is_dir():
            continue
        name = path.relative_to(ui).as_posix()
        check(re.fullmatch(r'[a-zA-Z0-9_][a-zA-Z0-9._/-]*', name) and path.suffix in UI_TYPES,
              'unexpected UI asset '+name)
        copy(path, assets/name)
    for folder in output.rglob('*'):
        if folder.is_dir():
            folder.chmod(0o755)
    # Recreate the parent inventory, replacing only the public launcher.
    items = {k.removeprefix('/opt/rad1/'): v for k, v in previous.items()
             if k.startswith('/opt/rad1/') and k != '/opt/rad1/runtime.sha256'}
    ledger = root/'runtime.sha256'
    def records():
        return ''.join(f'{v}  {k}\n' for k, v in sorted(items.items())).encode()

    check(hashlib.sha256(records()).hexdigest() == previous['/opt/rad1/runtime.sha256'],
          'unexpected parent inventory')
    items['serve'] = sha(root/'serve')
    ledger.write_bytes(records())
    ledger.chmod(0o444)
    manifest[ledger.relative_to(output).as_posix()] = sha(ledger)
    receipt = root/'v88.sha256'
    receipt.write_text(''.join(f'{v}  /{k}\n' for k,v in sorted(manifest.items())))
    receipt.chmod(0o444)
    print('v88 payload',len(manifest),'manifest',sha(receipt))


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ('hip','ui','output'):
        cli.add_argument(name, type=Path)
    args = cli.parse_args()
    stage(args.hip.resolve(), args.ui.resolve(), args.output.absolute())
