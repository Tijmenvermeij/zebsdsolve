"""HDF5 containers for native export snapshots. No crystallographic calculations here."""
from pathlib import Path
import json
import os
import tempfile
import numpy as np

TSL = [0, 1, 2, 22, 4, 42, 3, 32, 6, 62, 23, 43]

def _h5py():
    try:
        import h5py
    except ImportError as e:
        raise ImportError("HDF5 export requires h5py: pip install 'zebsdsolve[hdf5]'") from e
    return h5py

def _temporary(path):
    p = Path(path)
    fd, name = tempfile.mkstemp(prefix='.' + p.name + '.', suffix='.h5', dir=p.parent)
    os.close(fd)
    return name

def _string(group, name, value):
    return group.create_dataset(name, data=str(value), dtype=_h5py().string_dtype('utf-8'))

def _current_snapshot(s):
    """Keep computed solutions independently of acceptance or ancillary quality scores."""
    n = s['scan']['rows'] * s['scan']['cols']
    def arrays(values, count):
        return {k: np.asarray(v, dtype=float).reshape((count, n, 4 if k == 'quaternions' else 3) if k in ('quaternions', 'euler') else (count, n)).copy()
                for k, v in values.items() if k != 'phase_count'}
    def finite(a):
        valid = np.ones(a['sweep'].shape, dtype=bool)
        for k in ('quaternions', 'euler'): valid &= np.isfinite(a[k]).all(axis=-1)
        valid &= np.any(a['quaternions'] != 0, axis=-1)
        return valid
    r = arrays(s['results'], 1)
    valid = finite(r) & np.isfinite(r['phase']) & (r['phase'] == np.floor(r['phase'])) & (r['phase'] >= 0) & (r['phase'] < len(s['phases']))
    for k, v in r.items(): v[~valid] = -1 if k in ('phase', 'sweep') else 0
    count = s['candidates']['phase_count']
    c = arrays(s['candidates'], count)
    candidate_valid = finite(c) & (c['sweep'] >= 0)
    for k, v in c.items(): v[~candidate_valid] = -1 if k == 'sweep' else 0
    return {**s, 'results': {k: v.reshape(-1).tolist() for k, v in r.items()},
            'candidates': {'phase_count': count, **{k: v.reshape(-1).tolist() for k, v in c.items()}}}

def _frame_label(s):
    """The snapshot's sample frame and where the map lies in it, or that the caller chose it."""
    frame = s.get('frame')
    return f"{frame['text']}; {frame['map']}" if frame else 'Caller-requested sample frame'

def _provenance(f, s, **extra):
    g = f.create_group('zebsdsolve')
    _string(g, 'Producer', 'zebsdsolve')
    _string(g, 'Version', s['version'])
    _string(g, 'SettingsJSON', json.dumps(s['settings']))
    _string(g, 'GeometryJSON', json.dumps(s['geometry']))
    _string(g, 'PhasesJSON', json.dumps(s['phases']))
    _string(g, 'CandidateScope', 'Best computed candidate per phase; independent of acceptance; no within-phase secondary peaks')
    _string(g, 'ProvenanceJSON', json.dumps({
        'schema_version': 1, 'version': s['version'], 'source_format': s['scan']['format'],
        'units': {'euler': 'radians', 'map': 'micrometres', 'lattice': 'angstrom, degrees'},
    }))
    n = s['scan']['rows']*s['scan']['cols']
    if 'pattern_centres' in s:
        pcs = np.asarray(s['pattern_centres'], dtype=np.float64)
        if pcs.size != n*3 or not np.isfinite(pcs).all():
            raise ValueError('Native pattern_centres must contain three finite values per map cell')
        centres = g.create_dataset('PatternCentres', data=pcs.reshape(n, 3))
        centres.attrs['Convention'] = 'Bruker: x from left / width; y from top / height; z / height'
    selected = g.create_group('Selected')
    for key, data in s['results'].items():
        width = 4 if key == 'quaternions' else 3 if key == 'euler' else 1
        selected.create_dataset(key, data=np.asarray(data).reshape((n, width) if width > 1 else (n,)))
    c = s['candidates']
    if c['phase_count']:
        cg = g.create_group('Candidates')
        cg.create_dataset('PhaseCount', data=c['phase_count'])
        for key, data in c.items():
            if key == 'phase_count': continue
            width = 4 if key == 'quaternions' else 3 if key == 'euler' else 1
            shape = (c['phase_count'],n,width) if width>1 else (c['phase_count'],n)
            cg.create_dataset(key, data=np.asarray(data).reshape(shape))
    for key, value in extra.items():
        _string(g, key, json.dumps(value) if not isinstance(value, str) else value)
    return g

def _maps(s):
    r = {k: np.asarray(v) for k, v in s['results'].items()}
    n = len(r['phase'])
    r['euler'] = r['euler'].reshape(n, 3)
    r['quaternions'] = r['quaternions'].reshape(n, 4)
    yield r
    c = s['candidates']
    count = c['phase_count']
    if count == 0:
        return
    values = np.asarray(c[s['settings']['phase_by']], dtype=float).reshape(count, n)
    values = np.where(np.isfinite(values), values, -np.inf)
    valid = np.asarray(c['sweep']).reshape(count, n) >= 0
    valid &= np.arange(count)[:, None] != r['phase'][None, :]
    # Presence outranks score, so missing quality never hides an orientation.
    order = np.lexsort((np.broadcast_to(np.arange(count)[:, None], (count, n)), -values, ~valid), axis=0)
    arrays = {k: np.asarray(v).reshape((count, n, 3 if k == 'euler' else 4) if k in ('euler', 'quaternions') else (count, n))
              for k, v in c.items() if k != 'phase_count'}
    for rank in range(int(valid.sum(axis=0).max(initial=0))):
        phase = order[rank]
        exists = valid[phase, np.arange(n)]
        out = {k: v[phase, np.arange(n)].copy() for k, v in arrays.items()}
        out['phase'] = np.where(exists, phase, -1)
        for k in out:
            if k != 'phase':
                out[k][~exists] = -1 if k == 'sweep' else 0
        yield out

def write_emsphinx(path, s):
    h5py = _h5py()
    s = _current_snapshot(s)
    if len(s['phases']) > 255:
        raise ValueError('EMSphInx phase IDs support at most 255 phases')
    rows, cols = s['scan']['rows'], s['scan']['cols']
    n = rows * cols
    temporary = _temporary(path)
    try:
        with h5py.File(temporary, 'w') as f:
            _string(f, 'Manufacturer', 'EMSphInx')  # Native reader's format discriminator.
            f.attrs['Producer'] = 'zebsdsolve'
            _provenance(f, s, Frame=_frame_label(s),
                        Ranking='Scan 1 selected; later scans alternate phases ranked by ' + s['settings']['phase_by'])
            for rank, r in enumerate(_maps(s), 1):
                ebsd = f.create_group(f'Scan {rank}/EBSD')
                header = ebsd.create_group('Header')
                for key, value in [('nRows', rows), ('nColumns', cols), ('Step X', s['geometry']['step_x_um']), ('Step Y', s['geometry']['step_y_um'])]:
                    header.create_dataset(key, data=value)
                _string(header, 'Grid Type', 'SqrGrid')
                _string(header, 'Scan ID', f'Match {rank}')
                header.create_dataset('Sample Tilt', data=s['geometry']['sample_tilt_deg'])
                pc = s['geometry']['pc']
                ratio = s['scan']['pat_w'] / s['scan']['pat_h']
                calibration = header.create_group('Pattern Center Calibration')
                for key, value in zip(['x-star', 'y-star', 'z-star'], [pc[0], (1-pc[1])/ratio, pc[2]/ratio]):
                    calibration.create_dataset(key, data=value)
                phases = header.create_group('Phase')
                for i, phase in enumerate(s['phases'], 1):
                    group = phases.create_group(str(i))
                    _string(group, 'MaterialName', phase['name'])
                    group.create_dataset('Symmetry', data=TSL[phase['laue']])
                    group.create_dataset('Space Group', data=phase['space_group'])
                    for key, v in zip(['a', 'b', 'c', 'alpha', 'beta', 'gamma'], phase['lattice']):
                        group.create_dataset('Lattice Constant '+key, data=v)
                data = ebsd.create_group('Data')
                data.create_dataset('Phase', data=np.where(r['phase'] < 0, 255, r['phase']).astype('u1'))
                for k, key in enumerate(['Phi1', 'Phi', 'Phi2']):
                    data.create_dataset(key, data=r['euler'][:, k].astype('f8'))
                for key, source in [('CI', 'ncc'), ('Metric', 'ncc'), ('IQ', 'nmi'), ('NMI', 'nmi'), ('Z', 'z'), ('Sweep', 'sweep')]:
                    data.create_dataset(key, data=r[source])
                data.create_dataset('PixelID', data=np.arange(n, dtype='u8'))
                data.create_dataset('Quaternion', data=r['quaternions'])
        os.replace(temporary, path)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)
