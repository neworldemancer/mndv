"""UMAP in its own uv env (envs/umap), like the torch models in envs/torch.

umap-learn (with numba/llvmlite) is not part of the main env, which stays lean for
visualization. Callers in the main env use:

    from umap_env import run_umap
    emb = run_umap(X, n_components=8, random_state=7, log_fn=print)

which pickles the input, runs this file as a script inside envs/umap
(`uv run --project envs/umap python umap_env.py <in.pkl> <out.pkl>`; uv creates the
env on first use, ~1 min) and returns the embedding.

The script part imports only numpy + umap, so it runs in the small env as is.
"""
import os
import pickle
import shutil
import subprocess
import sys
import tempfile
import time

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
UMAP_ENV_DIR = os.path.join(SCRIPT_DIR, 'envs', 'umap')


def run_umap(X, n_components, log_fn=print, **umap_kwargs):
    """UMAP-embed ``X`` (n, d) to ``n_components`` dims in envs/umap; returns float64 (n, n_components).

    ``umap_kwargs`` go to ``umap.UMAP`` (e.g. random_state, n_neighbors, min_dist).
    Raises RuntimeError if uv is missing or the UMAP run fails.
    """
    import numpy as np

    uv = shutil.which('uv')
    if uv is None:
        raise RuntimeError("uv not found on PATH (needed for the UMAP env) - run the installer first")
    with tempfile.TemporaryDirectory(prefix='mndv_umap_') as tmp:
        inp, out = os.path.join(tmp, 'in.pkl'), os.path.join(tmp, 'out.pkl')
        with open(inp, 'wb') as f:
            pickle.dump({'X': np.asarray(X), 'n_components': int(n_components), 'kwargs': umap_kwargs}, f)
        env = {k: v for k, v in os.environ.items()
               if k not in ('UV_PROJECT_ENVIRONMENT', 'VIRTUAL_ENV')}  # don't leak the main env
        log_fn(f"  UMAP {np.shape(X)} -> {n_components}D in {UMAP_ENV_DIR} (first use sets up the env, ~1 min)")
        t0 = time.time()
        r = subprocess.run([uv, 'run', '--project', UMAP_ENV_DIR, 'python', os.path.abspath(__file__), inp, out],
                           capture_output=True, text=True, cwd=SCRIPT_DIR, env=env)
        if r.returncode != 0 or not os.path.exists(out):
            tail = '\n'.join((r.stderr or r.stdout or '').strip().splitlines()[-15:])
            raise RuntimeError(f"UMAP run failed (exit {r.returncode}):\n{tail}")
        with open(out, 'rb') as f:
            emb = pickle.load(f)
        log_fn(f"  UMAP done ({time.time() - t0:.1f}s)")
        return emb


def _main(inp, out):
    """Script side: runs inside envs/umap."""
    import numpy as np
    import umap

    with open(inp, 'rb') as f:
        job = pickle.load(f)
    emb = umap.UMAP(n_components=job['n_components'], **job['kwargs']).fit_transform(job['X'])
    with open(out, 'wb') as f:
        pickle.dump(np.asarray(emb, dtype=np.float64), f)


if __name__ == '__main__':
    _main(sys.argv[1], sys.argv[2])
