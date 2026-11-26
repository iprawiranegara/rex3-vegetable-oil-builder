from __future__ import annotations
import gc
import os
import time
from pathlib import Path
from typing import Any, Callable, Iterator
import numpy as np
BAND = 2048

def bands(start: int, stop: int, grid: int=BAND) -> Iterator[tuple[int, int]]:
    a = start
    while a < stop:
        b = min(stop, (a // grid + 1) * grid)
        yield (a, b)
        a = b

def _is_cupy(xp) -> bool:
    return getattr(xp, '__name__', '') == 'cupy'

def inv_inplace(a, xp):
    if not _is_cupy(xp):
        return np.linalg.inv(a)
    from cupyx.scipy.linalg import lu_factor, lu_solve
    n = a.shape[0]
    lu, piv = lu_factor(a.T, overwrite_a=True, check_finite=False)
    ident = xp.eye(n, dtype=xp.float64).T
    x = lu_solve((lu, piv), ident, overwrite_b=True, check_finite=False)
    del lu, piv
    return x.T

def gemm(a, b, xp, *, out=None, alpha: float=1.0, beta: float=0.0):
    if _is_cupy(xp):
        import cupy.cublas as cublas
        return cublas.gemm('N', 'N', a, b, out=out, alpha=alpha, beta=beta)
    product = alpha * (a @ b)
    if out is None:
        return product
    out *= beta
    out += product
    return out

class ImatrixSource:

    def __init__(self, dataset, xp, band: int=BAND):
        self.ds, self.xp, self.band = (dataset, xp, band)
        self.n = dataset.shape[0]

    def load(self, rows: tuple[int, int], cols: tuple[int, int]):
        xp = self.xp
        (r0, r1), (c0, c1) = (rows, cols)
        out = xp.empty((r1 - r0, c1 - c0), dtype=xp.float64)
        for a, b in bands(r0, r1, self.band):
            host = -np.asarray(self.ds[a:b, c0:c1], dtype=np.float64)
            lo, hi = (max(a, c0), min(b, c1))
            if lo < hi:
                idx = np.arange(lo, hi)
                host[idx - a, idx - c0] += 1.0
            out[a - r0:b - r0] = xp.asarray(host)
            del host
        return out

class Spill:

    def __init__(self, directory: Path, xp, band: int=BAND):
        self.dir, self.xp, self.band = (Path(directory), xp, band)
        self.dir.mkdir(parents=True, exist_ok=True)
        self.maps: dict[str, np.memmap] = {}

    def put(self, name: str, arr) -> None:
        path = self.dir / f'{name}.f64'
        mm = np.memmap(path, dtype=np.float64, mode='w+', shape=arr.shape)
        for a, b in bands(0, arr.shape[0], self.band):
            mm[a:b] = _to_host(arr[a:b], self.xp)
        mm.flush()
        self.maps[name] = mm

    def get(self, name: str):
        mm = self.maps[name]
        out = self.xp.empty(mm.shape, dtype=self.xp.float64)
        for a, b in bands(0, mm.shape[0], self.band):
            out[a:b] = self.xp.asarray(np.array(mm[a:b]))
        return out

    def write_to(self, name: str, ds, r0: int, c0: int) -> None:
        mm = self.maps[name]
        for a, b in bands(r0, r0 + mm.shape[0], self.band):
            ds[a:b, c0:c0 + mm.shape[1]] = np.array(mm[a - r0:b - r0])

    def drop_all(self) -> None:
        for name in list(self.maps):
            mm = self.maps.pop(name)
            mm._mmap.close()
            del mm
        gc.collect()
        for path in self.dir.glob('*.f64'):
            path.unlink()

def _to_host(arr, xp):
    return xp.asnumpy(arr) if _is_cupy(xp) else np.asarray(arr)

def write_block(ds, r0: int, c0: int, arr, xp, band: int=BAND) -> None:
    for a, b in bands(r0, r0 + arr.shape[0], band):
        ds[a:b, c0:c0 + arr.shape[1]] = _to_host(arr[a - r0:b - r0], xp)

def schur_inverse_streamed(src: ImatrixSource, out_ds, P: int, spill: Spill, xp, *, free: Callable[[], None]=lambda: None, log: Callable[[str], None]=print, on_step: Callable[[str], None]=lambda s: None) -> dict[str, Any]:
    N = src.n
    I1, I2 = ((0, P), (P, N))
    timings: dict[str, float] = {}

    def step(name, t0):
        free()
        on_step(name)
        timings[name] = time.time() - t0
        log(f'{name} done in {timings[name]:.1f}s')
    t = time.time()
    D = inv_inplace(src.load(I2, I2), xp)
    step('D = inv(M22)', t)
    t = time.time()
    spill.put('D', D)
    M21 = src.load(I2, I1)
    W = gemm(D, M21, xp)
    del M21, D
    step('W = D M21', t)
    t = time.time()
    spill.put('W', W)
    S = src.load(I1, I1)
    M12 = src.load(I1, I2)
    gemm(M12, W, xp, out=S, alpha=-1.0, beta=1.0)
    del M12, W
    step('S = M11 - M12 W', t)
    t = time.time()
    E = inv_inplace(S, xp)
    del S
    write_block(out_ds, 0, 0, E, xp)
    spill.put('E', E)
    step('E = inv(S); L11', t)
    t = time.time()
    M12 = src.load(I1, I2)
    V = gemm(E, M12, xp)
    del E, M12
    step('V = E M12', t)
    t = time.time()
    D = spill.get('D')
    L12 = gemm(V, D, xp, alpha=-1.0)
    del V
    write_block(out_ds, 0, P, L12, xp)
    step('L12 = -V D', t)
    t = time.time()
    W = spill.get('W')
    gemm(W, L12, xp, out=D, alpha=-1.0, beta=1.0)
    del L12
    write_block(out_ds, P, P, D, xp)
    del D
    step('L22 = D - W L12', t)
    t = time.time()
    E = spill.get('E')
    L21 = gemm(W, E, xp, alpha=-1.0)
    del W, E
    write_block(out_ds, P, 0, L21, xp)
    del L21
    step('L21 = -W E', t)
    spill.drop_all()
    return {'split': P, 'N': N, 'timings_s': timings}

def residual_streamed(src: ImatrixSource, inv_ds, P: int, xp, *, free: Callable[[], None]=lambda: None, band: int=BAND) -> dict[str, Any]:
    N = src.n
    parts = ((0, P), (P, N))
    inv_src = _DatasetBlocks(inv_ds, xp, band)
    max_abs, max_inv = (0.0, 0.0)
    inv_min = np.inf
    colsum = np.zeros(N)
    rowsum = np.zeros(N)
    for j, cj in enumerate(parts):
        for i, ri in enumerate(parts):
            R = xp.zeros((ri[1] - ri[0], cj[1] - cj[0]), dtype=xp.float64)
            for k, rk in enumerate(parts):
                Mik = src.load(ri, rk)
                Lkj = inv_src.load(rk, cj)
                if i == 0:
                    max_inv = max(max_inv, _absmax(Lkj))
                    inv_min = min(inv_min, float(Lkj.min()))
                    colsum[cj[0]:cj[1]] += _to_host(Lkj.sum(axis=0), xp)
                    rowsum[rk[0]:rk[1]] += _to_host(Lkj.sum(axis=1), xp)
                gemm(Mik, Lkj, xp, out=R, alpha=1.0, beta=1.0)
                del Mik, Lkj
                free()
            if i == j:
                d = xp.arange(R.shape[0])
                R[d, d] -= 1.0
            max_abs = max(max_abs, _absmax(R))
            del R
            free()
    return {'max_abs_residual': max_abs, 'max_abs_inverse': max_inv, 'min_inverse': float(inv_min), 'column_sums': {'min': float(colsum.min()), 'max': float(colsum.max()), 'median': float(np.median(colsum))}, 'row_sums': {'min': float(rowsum.min()), 'max': float(rowsum.max()), 'median': float(np.median(rowsum))}, 'cells_checked': N * N}

def refine_streamed(src: ImatrixSource, inv_ds, P: int, spill: Spill, xp, *, free: Callable[[], None]=lambda: None, log: Callable[[str], None]=print, band: int=BAND) -> dict[str, Any]:
    N = src.n
    parts = ((0, P), (P, N))
    old = _DatasetBlocks(inv_ds, xp, band)
    t0 = time.time()
    for i, ri in enumerate(parts):
        for j, cj in enumerate(parts):
            R = xp.zeros((ri[1] - ri[0], cj[1] - cj[0]), dtype=xp.float64)
            for k, rk in enumerate(parts):
                Mik = src.load(ri, rk)
                Xkj = old.load(rk, cj)
                gemm(Mik, Xkj, xp, out=R, alpha=-1.0, beta=1.0)
                del Mik, Xkj
                free()
            if i == j:
                d = xp.arange(R.shape[0])
                R[d, d] += 1.0
            spill.put(f'R{i}{j}', R)
            del R
            free()
    t_residual = time.time() - t0
    log(f'refinement residual blocks parked in {t_residual:.1f}s')
    t1 = time.time()
    max_update = 0.0
    for i, ri in enumerate(parts):
        for j, cj in enumerate(parts):
            delta = xp.zeros((ri[1] - ri[0], cj[1] - cj[0]), dtype=xp.float64)
            for k, rk in enumerate(parts):
                Xik = old.load(ri, rk)
                Rkj = spill.get(f'R{k}{j}')
                gemm(Xik, Rkj, xp, out=delta, alpha=1.0, beta=1.0)
                del Xik, Rkj
                free()
            max_update = max(max_update, _absmax(delta))
            acc = old.load(ri, cj)
            acc += delta
            del delta
            spill.put(f'N{i}{j}', acc)
            del acc
            free()
        for j, cj in enumerate(parts):
            spill.write_to(f'N{i}{j}', inv_ds, ri[0], cj[0])
    spill.drop_all()
    t_update = time.time() - t1
    log(f'refinement update written in {t_update:.1f}s; max |X R| = {max_update:.3e}')
    return {'max_abs_update': max_update, 'timings_s': {'residual': t_residual, 'update': t_update}}

def _absmax(arr) -> float:
    return float(max(float(arr.max()), -float(arr.min())))

class _DatasetBlocks:

    def __init__(self, ds, xp, band):
        self.ds, self.xp, self.band = (ds, xp, band)

    def load(self, rows, cols):
        (r0, r1), (c0, c1) = (rows, cols)
        out = self.xp.empty((r1 - r0, c1 - c0), dtype=self.xp.float64)
        for a, b in bands(r0, r1, self.band):
            out[a - r0:b - r0] = self.xp.asarray(np.asarray(self.ds[a:b, c0:c1], dtype=np.float64))
        return out

def write_B_and_check_A(h5, x, x_min: float, *, band: int=1024, log: Callable[[str], None]=print) -> dict[str, Any]:
    Z, A, B = (h5['mrio_data/Z/values'], h5['mrio_data/A/values'], h5['mrio_data/B/values'])
    N = Z.shape[0]
    pos = x > x_min
    xinv = np.where(pos, 1.0 / np.where(pos, x, 1.0), 0.0)
    a_resid = a_scale = sim_resid = sim_scale = 0.0
    for r0, r1 in bands(0, N, band):
        z = Z[r0:r1, :]
        a_new = z * xinv[None, :]
        a_old = A[r0:r1, :]
        a_resid = max(a_resid, float(np.abs(a_new - a_old).max()))
        a_scale = max(a_scale, float(np.abs(a_old).max()))
        b = xinv[r0:r1, None] * z
        B[r0:r1, :] = b
        rp = pos[r0:r1]
        if rp.any():
            implied = a_old[rp][:, pos] * x[None, pos] * xinv[r0:r1][rp][:, None]
            sub = b[rp][:, pos]
            sim_resid = max(sim_resid, float(np.abs(sub - implied).max()))
            sim_scale = max(sim_scale, float(np.abs(sub).max()))
        del z, a_new, a_old, b
    log('B written; A recomputed and compared')
    return {'A_recomputed_vs_stored': {'max_abs_residual': a_resid, 'scale': a_scale}, 'B_similarity_positive_subspace': {'max_abs_residual': sim_resid, 'scale': sim_scale}, 'zero_output_count': int((~pos).sum()), 'x_min': x_min}

def create_matrix_group(h5, name: str, like: str='Z', n: int | None=None):
    src = h5[f'mrio_data/{like}']
    if f'mrio_data/{name}' in h5:
        raise FileExistsError(f'mrio_data/{name} already exists in the stage copy')
    grp = h5['mrio_data'].create_group(name)
    for key, ds in src.items():
        if key != 'values':
            h5.copy(ds, grp, name=key)
    shape = src['values'].shape
    chunks = (min(BAND, shape[0]), min(BAND, shape[1]))
    values = grp.create_dataset('values', shape=shape, dtype='float64', chunks=chunks, compression='gzip', compression_opts=1)
    values.attrs['shape'] = np.array(shape)
    return values

def fsync_path(path: Path) -> None:
    with open(path, 'rb+') as stream:
        os.fsync(stream.fileno())
