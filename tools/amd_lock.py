"""Derive installer/runtime-lock-linux-amd.json from the Linux lock: same packages and versions, ROCm wheels.

Maintainer tool; run it with any Python that has `packaging`, after changing the Linux lock or
runtime_registry.py. torch and torchvision are replaced by their rocm6.3 builds of the same base
version, torch's CUDA-only requirements (nvidia-*, triton) are dropped, and the ROCm wheel's own
pinned requirements (pytorch-triton-rocm) are added from the PyTorch index. Everything else is
copied verbatim from the Linux lock; installed sizes are re-read from each wheel's zip directory
with HTTP range requests, so the free-space estimate reflects the real installed size. Nothing is
installed. Uncompressed-size lookups are cached under .setup/wheel-size-cache.json for re-runs.
"""
from __future__ import annotations
import argparse, base64, hashlib, json, re, shutil, sys, urllib.parse, urllib.request, zipfile
from email.parser import HeaderParser
from pathlib import Path
from packaging.requirements import Requirement
from packaging.tags import Tag, compatible_tags, cpython_tags
from packaging.utils import canonicalize_name, parse_wheel_filename
from packaging.version import Version

sys.path.insert(0, str(Path(__file__).resolve().parent))
import linux_lock
from linux_lock import ROOT, get, inspect_wheel, entry, lock_id, BASE_ENV, LEGACY, PLATFORMS

ROCM_INDEX = 'https://download.pytorch.org/whl/rocm6.3/'
REPLACED = {'torch', 'torchvision'}
SIZE_CACHE = ROOT / '.setup/wheel-size-cache.json'


def rocm_candidates(name):
    """(filename, url, sha256, bytes or None) for every wheel on the rocm6.3 index of one package."""
    _, _, page = get(ROCM_INDEX + canonicalize_name(name) + '/')
    rows = []
    for href, text in re.findall(r'<a href="([^"]+)"[^>]*>([^<]+)</a>', page.decode('utf-8')):
        link, _, fragment = urllib.parse.urljoin(ROCM_INDEX, href).partition('#sha256=')
        if text.endswith('.whl') and fragment: rows.append((urllib.parse.unquote(text), link, fragment, None))
    return rows


def rocm_wheel(name, version, python):
    """Best manylinux x86_64 wheel of one exact release on the rocm6.3 index."""
    major, minor = map(int, python.split('.')[:2])
    order = {tag: i for i, tag in enumerate([*cpython_tags((major, minor), platforms=PLATFORMS),
                                             *compatible_tags((major, minor), platforms=PLATFORMS)])}
    def rank(filename):
        tags = parse_wheel_filename(filename)[3]
        return min((order.get(Tag(t.interpreter, t.abi, LEGACY.get(t.platform, t.platform)), 10**9) for t in tags), default=10**9)
    found = [row for row in rocm_candidates(name) if parse_wheel_filename(row[0])[1] == Version(version)]
    best = min(found, key=lambda row: rank(row[0]), default=None)
    if best is None or rank(best[0]) == 10**9:
        raise RuntimeError(f'No Linux x86_64 ROCm wheel for {name}=={version} (Python {python}).')
    if best[3] is None:
        _, headers, _ = get(best[1], {'Range': 'bytes=0-0'})
        best = (*best[:3], int(headers['Content-Range'].rsplit('/', 1)[1]))
    return best


def fetch_wheel(name, version, python):
    """PyTorch-index packages come from the rocm6.3 index; anything else from PyPI."""
    if canonicalize_name(name).startswith('pytorch-'):
        return rocm_wheel(name, version, python)
    return linux_lock.linux_wheel(name, version, python)


def record_exceptions(row):
    """Wheel paths whose RECORD entry does not match the pinned archive itself.

    PyTorch repackages some wheels after RECORD is written (re-linked HIP libraries,
    dropped soname links). The archive sha256 stays pinned and verified at download, so
    runtime verification skips exactly these recorded paths for that dist.
    """
    filename, url, digest, size = row
    folder = ROOT / '.setup/downloads' / digest
    dest = folder / filename
    if not (dest.is_file() and dest.stat().st_size == size and hashlib.sha256(dest.read_bytes()).hexdigest() == digest):
        folder.mkdir(parents=True, exist_ok=True)
        partial = dest.with_name(dest.name + '.partial')
        with urllib.request.urlopen(urllib.request.Request(url, headers=linux_lock.HEADERS), timeout=900) as response, partial.open('wb') as out:
            shutil.copyfileobj(response, out, 4 * 1024**2)
        if hashlib.sha256(partial.read_bytes()).hexdigest() != digest:
            raise RuntimeError('ROCm wheel download hash mismatch: ' + filename)
        partial.replace(dest)
    exceptions = set()
    with zipfile.ZipFile(dest) as wheel:
        record = next(n for n in wheel.namelist() if n.endswith('.dist-info/RECORD'))
        for line in wheel.read(record).decode('utf-8').splitlines():
            if not line: continue
            path, hash_value, size_text = line.rsplit(',', 2)
            path = path.strip('"')
            if not hash_value or path.endswith('RECORD'): continue
            try: data = wheel.read(path)
            except KeyError: exceptions.add(path); continue
            algo, expected = hash_value.split('=')
            actual = base64.urlsafe_b64encode(getattr(hashlib, algo)(data).digest()).rstrip(b'=').decode()
            if actual != expected or (size_text and int(size_text) != len(data)): exceptions.add(path)
    return sorted(exceptions)


def load_size_cache():
    if SIZE_CACHE.is_file():
        return json.loads(SIZE_CACHE.read_text(encoding='utf-8'))
    return {}


def cache_wheel(cache, row, size, requires):
    cache[row[2]] = [size, requires]
    SIZE_CACHE.parent.mkdir(parents=True, exist_ok=True)
    SIZE_CACHE.write_text(json.dumps(cache, indent=1), encoding='utf-8')


def convert_group(group):
    python = group['python']
    env = {**BASE_ENV, 'python_version': '.'.join(python.split('.')[:2]), 'python_full_version': python}
    packages, installed, queue = [], 0, []
    names = set()
    for package in group['packages']:
        if package.get('bundled'):
            packages.append(dict(package)); installed += package['bytes'] * 3  # rebuilt pure sources; compressed estimate
            names.add(canonicalize_name(package['name']))
            continue
        key = canonicalize_name(package['name'])
        if key.startswith('nvidia-') or key == 'triton':
            continue  # CUDA-only requirements of the cu128 torch build.
        if key in REPLACED:
            version = package['version'].split('+')[0] + '+rocm6.3'
            row = rocm_wheel(package['name'], version, python)
        else:
            version = package['version']
            row = (package['filename'], package['url'], package['sha256'], package['bytes'])
        names.add(key)
        queue.append((package['name'], version, row, key in REPLACED))
    cache = load_size_cache()
    while queue:
        name, version, row, replaced = queue.pop(0)
        if row[2] in cache:
            size, requires = cache[row[2]]
        else:
            size, requires = inspect_wheel(row[1], row[3])
            cache_wheel(cache, row, size, requires)
        item = entry(name, version, row)
        if canonicalize_name(name).startswith('pytorch-'):
            # Audited against the pinned archive; empty when RECORD is self-consistent.
            item['record_exceptions'] = record_exceptions(row)
        packages.append(item); installed += size
        print(f"  {group['key']}: {row[0]} ({size / 1024**2:.0f} MiB installed)", flush=True)
        # Only the replaced wheels changed their requirement sets; the rest of the group is
        # already complete from the Linux derivation.
        if not replaced: continue
        for text in requires:
            requirement = Requirement(text)
            if requirement.marker is None or not requirement.marker.evaluate(env):
                continue
            key = canonicalize_name(requirement.name)
            if key in names: continue
            pins = [s.version for s in requirement.specifier if s.operator == '==']
            if len(pins) != 1: raise RuntimeError(f'{name} needs unpinned {text}; pin it explicitly.')
            names.add(key);queue.append((key, pins[0], fetch_wheel(key, pins[0], python), False))
    packages.sort(key=lambda p: canonicalize_name(p['name']))
    return dict(group, packages=packages), installed


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument('--output', type=Path, default=ROOT / 'installer/runtime-lock-linux-amd.json')
    args = parser.parse_args()
    linux = json.loads((ROOT / 'installer/runtime-lock-linux.json').read_text(encoding='utf-8'))
    groups, sizes = [], {}
    for group in linux['groups']:
        print('Group', group['key'], flush=True)
        converted, sizes[group['key']] = convert_group(group)
        groups.append(converted)
    unique = {p['sha256']: p['bytes'] for g in groups for p in g['packages'] if p.get('url')}
    download, installed = sum(unique.values()), sum(sizes.values())
    lock = dict(linux, groups=groups, download_bytes=download, installed_bytes_estimate=installed,
                # Verified downloads + installed runtimes + the largest group's transient extraction + 2 GiB margin.
                fresh_free_bytes_required=download + installed + max(sizes.values()) + 2 * 1024**3,
                registry_sha256=hashlib.sha256((ROOT / 'mocap/runtime_registry.py').read_bytes()).hexdigest())
    lock['id'] = lock_id(lock)
    temporary = args.output.with_name(args.output.name + '.partial')
    temporary.write_text(json.dumps(lock, indent=2) + '\n', encoding='utf-8');temporary.replace(args.output)
    print(f'Wrote {args.output}: {download / 1024**3:.2f} GiB download, {installed / 1024**3:.2f} GiB installed, '
          f'{lock["fresh_free_bytes_required"] / 1024**3:.2f} GiB free space required.')


if __name__ == '__main__':
    sys.exit(main())
