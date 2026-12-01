"""An isolated GEM-X package environment over the ExMR CPython installation."""

from functools import lru_cache
from pathlib import Path
import hashlib
import json
import os
import re
import sys

from .paths import ROOT

IS_WINDOWS = os.name == 'nt'
LOCK = 'installer/gemx-runtime-lock.json' if IS_WINDOWS else 'installer/gemx-runtime-lock-linux-amd.json'
SETUP_FILES = (LOCK, 'tools/setup_gemx.py', 'installer/verify_gemx.py')
NOTICE = ('Close RGB MoCap and run Setup_GEMX.cmd.' if IS_WINDOWS
          else 'Close RGB MoCap and run runtime/bin/python3.10 -I -X utf8 -B tools/setup_gemx.py.')


@lru_cache(maxsize=8)
def identity(root, stamps):
    from .storage import sha256
    return hashlib.sha256(''.join(sha256(root / name) for name in SETUP_FILES).encode()).hexdigest()


def runtime_id(root):
    from .result_artifacts import file_stat
    return identity(root, tuple(tuple(file_stat(root / name)) for name in SETUP_FILES))


def configuration(root=ROOT):
    if os.name not in ('nt', 'posix'):
        raise RuntimeError('GEM-X is available on Windows and Linux.')
    root = Path(root).resolve()
    try:
        record = json.loads((root / '.setup/gemx-runtime.json').read_text(encoding='utf-8'))
        generation = record['generation']
        if not re.fullmatch(r'[0-9a-f]{12}-[0-9a-f]{8}', generation) or record['identity'] != runtime_id(root):
            raise ValueError('Runtime generation changed.')
        parent = (root / 'runtime_gemx').resolve()
        folder = (parent / generation).resolve()
        py = folder / ('Scripts/python.exe' if IS_WINDOWS else 'bin/python')
        if parent.parent != root or folder.parent != parent or not py.is_file() or not (folder / 'engine/LICENSE').is_file():
            raise ValueError('Runtime files are missing.')
        base = root / 'runtime_exmr'
        venv = folder / 'pyvenv.cfg'
        base_python = base / ('python.exe' if IS_WINDOWS else 'bin/python3.12')
        if not base_python.is_file() or venv.stat().st_size > 16 * 1024:
            raise ValueError('ExMR CPython base is unavailable.')
        settings = {key.strip(): value.strip() for key, _, value in
                    (line.partition('=') for line in venv.read_text(encoding='utf-8').splitlines())}
        home = Path(settings['home'])
        expected_home = base if IS_WINDOWS else base / 'bin'
        if not home.is_absolute():
            home = (folder / home).resolve()
        if (home.resolve() != expected_home.resolve()
                or settings['include-system-site-packages'] != 'false'):
            raise ValueError('The GEM-X environment must use this installation\'s ExMR Python in isolation.')
    except (OSError, ValueError, KeyError, TypeError) as error:
        raise RuntimeError('GEM-X runtime needs setup. ' + NOTICE) from error
    return {**record, 'python': py, 'engine': folder / 'engine', 'folder': folder}


def command(stage, args):
    cfg = configuration()
    return [str(cfg['python']), '-I', '-B', '-X', 'utf8', '-u',
            str(ROOT / 'gemx_worker_boot.py'), stage, *map(str, args)]


def apply_platform_overrides():
    """Bind platform adaptations for the pinned engine before it is imported.

    The lock's skin_mode selects SOMA-X's LBS backend. Warp kernels target
    NVIDIA only, so ROCm runtimes force the dense PyTorch paths at the two
    construction boundaries every engine caller imports: SomaRuntimeConfig
    (skinning mode) and SkeletonTransfer (rotation fitting). The pinned engine
    files themselves stay byte-identical.
    """
    if IS_WINDOWS:
        return
    lock = json.loads((ROOT / LOCK).read_text(encoding='utf-8'))
    mode = lock.get('skin_mode', 'warp')
    if mode == 'warp':
        return
    import gem.common.soma as soma_package
    from gem.common.soma import body as soma_body
    original_config = soma_body.SomaRuntimeConfig

    def SomaRuntimeConfig(*args, **kwargs):
        if args:
            raise TypeError('SomaRuntimeConfig accepts keyword arguments only.')
        kwargs['mode'] = mode
        return original_config(**kwargs)

    soma_body.SomaRuntimeConfig = SomaRuntimeConfig
    soma_package.SomaRuntimeConfig = SomaRuntimeConfig
    # Importing the package binds SkeletonTransfer into every consumer module's
    # namespace, so rebind each known binding site as well as the definition.
    import soma
    import soma.body.soma as soma_body_layer
    import soma.fitting.pose_inversion as pose_inversion_module
    import soma.fitting.pose_inversion_mhr as pose_inversion_mhr_module
    import soma.geometry.skeleton_transfer as skeleton_transfer_module
    import soma.hand.soma as soma_hand_layer
    original_transfer = skeleton_transfer_module.SkeletonTransfer

    def SkeletonTransfer(*args, **kwargs):
        kwargs['use_warp_for_rotations'] = False
        return original_transfer(*args, **kwargs)

    for module in (skeleton_transfer_module, soma_body_layer, soma_hand_layer,
                   pose_inversion_module, pose_inversion_mhr_module):
        module.SkeletonTransfer = SkeletonTransfer


def activate():
    cfg = configuration()
    if Path(sys.executable).resolve() != cfg['python'].resolve():
        raise RuntimeError('GEM-X worker started with the wrong interpreter. ' + NOTICE)
    if sys.version_info[:3] != (3, 12, 10):
        raise RuntimeError('GEM-X requires the verified Python 3.12.10 base. ' + NOTICE)
    if Path(sys.base_prefix).resolve() != (ROOT / 'runtime_exmr').resolve():
        raise RuntimeError('GEM-X Python base has moved. ' + NOTICE)
    sys.path.insert(0, str(cfg['engine']))
    apply_platform_overrides()
    return cfg
