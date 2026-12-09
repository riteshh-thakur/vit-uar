"""Shared launcher: makes path arguments absolute, switches to the authors' detection/ or segmentation/ folder (their
configs use paths relative to it), registers the ViT-UAR modules and runs the authors' train.py / test.py unchanged."""
import os
import runpy
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PATH_FLAGS = {'--work-dir', '--resume-from', '--load-from', '--out', '--show-dir', '--tmpdir'}


def _absolutise(argv):
    out, take = [], False
    for a in argv:
        if take or (not a.startswith('-') and os.path.exists(a)):
            a = os.path.abspath(a)
        take = a in PATH_FLAGS
        out.append(a)
    return out


def launch(task, script):
    """task: 'det' or 'seg'; script: 'train.py' or 'test.py' of the authors' code base."""
    sub = 'detection' if task == 'det' else 'segmentation'
    base = os.path.join(ROOT, sub)
    argv = _absolutise(sys.argv[1:])
    if script == 'train.py' and '--work-dir' not in argv and argv:
        cfg = os.path.splitext(os.path.basename(argv[0]))[0]
        argv += ['--work-dir', os.path.join(ROOT, 'work_dirs', cfg)]
    sys.path[:0] = [base, ROOT]
    os.chdir(base)
    if task == 'det':
        import mmdet_custom  # noqa: F401
        import vituar.det  # noqa: F401
    else:
        import mmseg_custom  # noqa: F401
        import vituar.seg  # noqa: F401
    sys.argv = [os.path.join(base, script)] + argv
    runpy.run_path(sys.argv[0], run_name='__main__')
