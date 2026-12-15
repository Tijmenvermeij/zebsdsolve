"""Stored-candidate export, native .h5oina routing and native snapshot serialization.

Run with NumPy and h5py, against a rebuilt native library and GPU.
Independent scientific frame/importer validation is private development work.
"""
from pathlib import Path
from copy import deepcopy
import hashlib
import json
import os
import sys
import tempfile
import shutil
import unittest

import h5py
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'python'))
from zebsdsolve import Solver, Error
from zebsdsolve.hdf5_export import write_emsphinx

class Exports(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory(prefix='zebsdsolve-hdf5-')
        cls.out = Path(cls.tmp.name)
        cls.master_paths = []
        # Synthetic EMsoft-format fixtures exercise the native importer contract;
        # this recontainerization does not establish the original NPZ crystal axes.
        with Solver() as converter:
            converter.configure(master_smooth=0)
            for folder, name in [('nickel', 'Ni'), ('gan', 'GaN')]:
                source = ROOT/f'testdata/{folder}/{name}_master_20kV.npz'
                converter.add_phase(source)
                hemispheres = converter.master(len(cls.master_paths))
                with np.load(source) as npz:
                    metadata = json.loads(npz['meta_json'].tobytes())
                cell = metadata['cell']
                lattice = [cell[k] for k in ['a_angstrom', 'b_angstrom', 'c_angstrom', 'alpha_deg', 'beta_deg', 'gamma_deg']]
                target = cls.out/f'{name}_emsoft_fixture.h5'
                with h5py.File(target, 'w') as f:
                    f.attrs['TestFixture'] = 'Synthetic EMsoft container; not a verified NPZ-axis conversion'
                    f.create_dataset('EMData/EBSDmaster/mLPNH', data=hemispheres[0])
                    f.create_dataset('EMData/EBSDmaster/mLPSH', data=hemispheres[1])
                    f.create_dataset('CrystalData/LatticeParameters', data=np.r_[np.asarray(lattice[:3])/10, lattice[3:]])
                    f.create_dataset('CrystalData/SpaceGroupNumber', data=[cell['space_group']])
                    f.create_dataset('NMLparameters/MCCLNameList/EkeV', data=[metadata['voltage_kv']])
                cls.master_paths.append(target)
        cls.s = Solver()
        cls.s.configure(static_background='none', dynamic_background='none', mask=False,
                        master_smooth=0, bandwidth=24, refine_iters=3,
                        toy_rows=2, toy_cols=3, toy_height=32, toy_width=40,
                        toy_counts=0, toy_grains=3, batch=4)
        cls.s.set_geometry(pc=[.45,.3,.6], sample_tilt_deg=70, detector_tilt_deg=0,
                           step_x_um=.2, step_y_um=.25, px_um=0)
        for master in cls.master_paths: cls.s.add_phase(master)
        cls.s.synthesize()
        cls.s.configure(roi_x=1, roi_y=0, roi_w=1, roi_h=2)
        cls.s.index()
        cls.snapshot = cls.s.export_snapshot()
        cls.baseline = cls.out/'original.h5oina'
        cls.make_oxford(cls.baseline)
        cls.original_hash = hashlib.sha256(cls.baseline.read_bytes()).hexdigest()

    @classmethod
    def tearDownClass(cls):
        cls.s.close()
        cls.tmp.cleanup()

    @classmethod
    def make_oxford(cls, path):
        with h5py.File(path,'w') as f:
            f.create_dataset('Manufacturer',data='Oxford Instruments')
            f.create_dataset('Format Version',data='8.0')
            f.attrs['Unknown root metadata']='preserved'
            g=f.create_group('1/EBSD');h=g.create_group('Header');d=g.create_group('Data')
            for key,value,unit in [('X Cells',3,'px'),('Y Cells',2,'px'),('X Step',.2,'um'),('Y Step',.25,'um'),('Pattern Width',40,'px'),('Pattern Height',32,'px')]:
                h.create_dataset(key,data=[value]).attrs['Unit']=unit
            h.create_dataset('Specimen Orientation Euler',data=[[.2,.1,.3]]).attrs['Unit']='rad'
            h.create_dataset('Detector Orientation Euler',data=[[.01,1.5,.02]]).attrs['Unit']='rad'
            h.create_dataset('Scanning Rotation Angle',data=[0.]).attrs['Unit']='rad'
            h.create_dataset('Tilt Angle',data=[np.deg2rad(70)]).attrs['Unit']='rad'
            h.create_dataset('Tilt Axis',data=[0.]).attrs['Unit']='rad'
            phase=cls.snapshot['phases'][0]
            p=h.create_group('Phases/1')
            p.create_dataset('Phase Name',data=phase['name'])
            p.create_dataset('Space Group',data=[phase['space_group']])
            p.create_dataset('Laue Group',data=[phase['laue']])
            p.create_dataset('Lattice Dimensions',data=[phase['lattice'][:3]]).attrs['Unit']='angstrom'
            p.create_dataset('Lattice Angles',data=[np.deg2rad(phase['lattice'][3:])]).attrs['Unit']='rad'
            d.create_dataset('X',data=np.tile(np.arange(3)*.2,2)).attrs['Unit']='um'
            d.create_dataset('Y',data=np.repeat(np.arange(2)*.25,3)).attrs['Unit']='um'
            d.create_dataset('Euler',data=np.zeros((6,3),dtype='f4')).attrs['Unit']='rad'
            d.create_dataset('Phase',data=np.full(6,1,dtype='u1'))
            d.create_dataset('Error',data=np.full(6,1,dtype='u1'))
            h.create_dataset('Hit Rate',data=np.array([100],dtype='f4'))
            d.create_dataset('Mean Angular Deviation',data=np.ones(6,dtype='f4')).attrs['Unit']='rad'
            d.create_dataset('Bands',data=np.full(6,8,dtype='u1'))
            d.create_dataset('Processed Patterns',data=np.arange(6*32*40,dtype='u1').reshape(6,32,40))
            eds=f.create_group('1/EDS/Data')
            eds.create_dataset('Spectrum',data=np.zeros((6,16),dtype='i4'),compression='lzf')
            eds.create_dataset('Window Integral',data=np.arange(6,dtype='u4'))
            f['0 EDS data alias']=eds
            f['Unknown/Spectrum soft link']=h5py.SoftLink('/1/EDS/Data/Spectrum')
            f.create_dataset('1/EDS2/Data/Spectrum',data=np.zeros(6,dtype='i4'))
            external=f.create_group('1/EDS3/Data')
            external['Spectrum']=h5py.ExternalLink('absent.h5','/raw')
            f['0 External EDS alias']=external
            h.create_dataset('Processed Static Background' ,data=np.ones((32,40),dtype='u1'))
            for key,v in [('Pattern Center X',.4),('Pattern Center Y',.4),('Detector Distance',.5)]:
                d.create_dataset(key,data=np.full(6,v,dtype='f4')).attrs['Unit']='fraction'
            unknown=f.create_dataset('Unknown/Values',data=np.array([3,5,8],dtype='i2'))
            f['Unknown/Pattern alias']=d['Processed Patterns']
            f['Unknown/Pattern soft link']=h5py.SoftLink('/1/EBSD/Data/Processed Patterns')
            unknown.attrs['Untouched']='yes'
            f['Hard link']=unknown
            f['Unknown/Soft link']=h5py.SoftLink('/Unknown/Values')
            f['Unknown/External link']=h5py.ExternalLink('other.h5','/Unknown')
            f.copy(g['Data/Euler'],f.create_group('1/Data Processing/Data'),name='Euler')
            f['1/Data Processing/SharedData']=d
            f['1/Data Processing/SourcePhase']=h5py.SoftLink('/1/EBSD/Data/Phase')
            f['1/Data Processing/RelativeEuler']=h5py.SoftLink('Data/Euler')
            f['Unknown/Old processed Euler']=h5py.SoftLink('/1/Data Processing/Data/Euler')

    def oxford_solver(self, source=None, masters=None):
        s = Solver()
        self.addCleanup(s.close)
        s.configure(static_background='none', dynamic_background='none', mask=False,
                    master_smooth=0, bandwidth=24, refine_iters=3, batch=4)
        s.open(source or self.baseline)
        for master in masters or self.master_paths: s.add_phase(master)
        s.configure(roi_x=1, roi_y=0, roi_w=1, roi_h=2)
        return s

    def test_h5oina_is_the_native_writer_s(self):
        s = self.oxford_solver()
        # The acquisition's detector pose and pixel size, read as upstream reads them.
        self.assertEqual(s.geometry['px_um'], 1000*s.settings['detector_width_mm']/40)
        self.assertNotEqual(s.geometry['rot'], [0, 0, 0])
        self.assertFalse(s.has_acquisition_calibration)
        s.frame = {'axes': [2, -1, 3], 'active': False, 'crystal': 'x_astar_z_c'}
        s.index()
        target = self.out/'native.h5oina'
        s.export(target, reference=self.baseline)
        self.assertEqual(self.original_hash, hashlib.sha256(self.baseline.read_bytes()).hexdigest())
        r = s.results()
        valid = r['phase'].reshape(-1) >= 0
        with h5py.File(target) as f, h5py.File(self.baseline) as original:
            z = f['zebsdsolve']
            self.assertIn('X +y Y -x Z +z, passive, X||a* Z||c', z['Convention'].asstr()[()])
            # Upstream's /zebsdsolve: scores, convention and the acquisition's calibration;
            # the fork's snapshot extras stay in the batch .h5.
            for key in ['Candidates', 'Selected', 'SettingsJSON', 'GeometryJSON', 'ProvenanceJSON', 'PatternCentres', 'PhaseIDMap']:
                self.assertNotIn(key, z)
            for key in ['NCC', 'NMI', 'Z', 'Sweep', 'OriginalCalibration/Detector Orientation Euler', 'OriginalCalibration/Tilt Angle']:
                self.assertIn(key, z)
            np.testing.assert_array_equal(z['OriginalCalibration/Detector Orientation Euler'][()],
                                          original['1/EBSD/Header/Detector Orientation Euler'][()])
            for key in ['Specimen Orientation Euler', 'Tilt Axis', 'Scanning Rotation Angle']:
                np.testing.assert_array_equal(f['1/EBSD/Header/'+key][()], original['1/EBSD/Header/'+key][()])
            self.assertEqual(set(f['1/EBSD/Header/Phases']), {'1', '2'})
            np.testing.assert_array_equal(f['1/EBSD/Data/Phase'][()], np.where(valid, r['phase'].reshape(-1)+1, 0))
            np.testing.assert_array_equal(f['1/EBSD/Data/Error'][()], valid.astype('u1'))
            self.assertNotIn('Processed Patterns', f['1/EBSD/Data'])
            self.assertNotIn('1/Data Processing', f)
            self.assertLess(target.stat().st_size, self.baseline.stat().st_size)
        # Keywords of the former fork writer are refused, as is another file to copy.
        for kw in [{'engine_to_cs1': [1, 0, 0, 0], 'frame_provenance': 'x'}, {'phase_id_map': [1, 2]}]:
            with self.assertRaisesRegex(Error, 'solver.frame'):
                s.export(self.out/'refused.h5oina', **kw)
        other = self.out/'other-acquisition.h5oina'
        shutil.copyfile(self.baseline, other)
        with self.assertRaisesRegex(Error, 'reference'):
            s.export(self.out/'refused.h5oina', reference=other)
        self.assertFalse((self.out/'refused.h5oina').exists())

    def test_declared_monoclinic_export_header_survives_native_c1_measurement(self):
        # An asymmetric scalar sphere isolates the writer contract. Its nominal SG3
        # metadata declares C2, while the native intensity measurement keeps only C1.
        path = self.out/'declared-c2-native-c1.h5'
        sheets = np.random.default_rng(91).normal(size=(2, 33, 33)).astype(np.float32)
        with h5py.File(path, 'w') as f:
            f.create_dataset('EMData/EBSDmaster/mLPNH', data=sheets[0])
            f.create_dataset('EMData/EBSDmaster/mLPSH', data=sheets[1])
            f.create_dataset('CrystalData/LatticeParameters', data=[.35, .45, .55, 90, 105, 90])
            f.create_dataset('CrystalData/SpaceGroupNumber', data=[3])
        with Solver() as s:
            s.configure(master_smooth=0, bandwidth=16, refine_iters=1,
                        static_background='none', dynamic_background='none',
                        toy_rows=1, toy_cols=2, toy_height=24, toy_width=24, toy_counts=0)
            s.add_phase(path)
            self.assertEqual(s.phases[0]['laue'], '-1')
            s.synthesize(); s.index()
            snapshot = s.export_snapshot()
            self.assertEqual(snapshot['phases'][0]['space_group'], 3)
            self.assertEqual(snapshot['phases'][0]['laue'], 2)
            ang = self.out/'declared-c2-native-c1.ang'
            ctf = self.out/'declared-c2-native-c1.ctf'
            output = self.out/'declared-c2-native-c1-export.h5'
            s.export(ang); s.export(ctf); s.export(output)
            symmetry = next(line for line in ang.read_text().splitlines() if line.startswith('# Symmetry'))
            self.assertEqual(int(symmetry.split()[-1]), 2)
            phase = next(line for line in ctf.read_text().splitlines() if '\tdeclared-c2-native-c1\t' in line)
            self.assertEqual(phase.split('\t')[3:5], ['2', '3'])
            with h5py.File(output) as f:
                group = f['Scan 1/EBSD/Header/Phase/1']
                self.assertEqual(int(group['Symmetry'][()]), 2)
                self.assertEqual(int(group['Space Group'][()]), 3)
            # Writers preserve metadata without changing the engine's C1 setting.
            self.assertEqual(s.phases[0]['laue'], '-1')

    def test_ebsdsim_v3_crystal_frame_is_supported(self):
        s = self.oxford_solver(masters=[ROOT/'testdata/gan/GaN_master_20kV.npz'])
        s.index()
        native = s.export_snapshot()
        self.assertEqual(native['phases'][0]['master_source'], 'ebsdsim')
        self.assertEqual(native['phases'][0]['master_source_format_version'], 3)
        self.assertEqual(native['phases'][0]['master_crystal_convention'], 'X||a,Z||c*')

    def test_emsphinx_serialized_angles_and_phases_match_ang(self):
        ang=self.out/'results.ang'; h5=self.out/'results.h5'
        self.s.export(ang); self.s.export(h5)
        records = np.loadtxt(ang)
        # both stay in the engine's frame whatever convention is set
        set_ang=self.out/'results-set.ang'; set_h5=self.out/'results-set.h5'
        self.s.frame = {'axes': [2, -1, 3], 'active': False, 'crystal': 'x_astar_z_c'}
        try:
            self.s.export(set_ang); self.s.export(set_h5)
        finally:
            self.s.frame = None
        self.assertEqual(set_ang.read_bytes(), ang.read_bytes())
        with h5py.File(h5) as f, h5py.File(set_h5) as g:
            self.assertEqual(g['zebsdsolve/Frame'][()], f['zebsdsolve/Frame'][()])
            for key in ['Phi1', 'Phi', 'Phi2']:
                np.testing.assert_array_equal(g['Scan 1/EBSD/Data/'+key][()], f['Scan 1/EBSD/Data/'+key][()])
        with h5py.File(h5) as f:
            data = f['Scan 1/EBSD/Data']
            valid = np.asarray(self.snapshot['results']['phase']) >= 0
            np.testing.assert_allclose(records[valid, :3],
                                      np.column_stack([data[key][()] for key in ['Phi1','Phi','Phi2']])[valid],
                                      atol=5.1e-6, rtol=0)
            np.testing.assert_array_equal(records[~valid, :3], np.full((int((~valid).sum()), 3), 12.56637))
            # ANG uses one-based IDs for multiphase exports and zero for unindexed.
            phase = np.asarray(self.snapshot['results']['phase'])
            np.testing.assert_array_equal(records[:, 7], np.where(phase < 0, 0, phase+1))
            np.testing.assert_array_equal(data['Phase'][()], np.where(phase < 0, 255, phase))
            np.testing.assert_allclose(records[:, 3], np.tile(np.arange(3)*.2, 2), atol=1e-6)
            np.testing.assert_allclose(records[:, 4], np.repeat(np.arange(2)*.25, 3), atol=1e-6)
        s=self.snapshot; n=6; c=s['candidates']; cp=np.asarray(c['sweep']).reshape(2,n)
        self.assertEqual(cp.shape,(2,n))
        self.assertTrue(np.all(cp[:,[1,4]]>=0))
        self.assertTrue(np.all(cp[:,[0,2,3,5]]==-1))
        with h5py.File(h5) as f:
            p=f['Scan 2/EBSD/Data/Phase'][()]
            chosen=np.asarray(s['results']['phase'])
            self.assertTrue(np.all(p[[1,4]]!=chosen[[1,4]]))
            for cell in [1,4]:
                phase=int(p[cell]); i=phase*n+cell
                expected=np.asarray(c['euler']).reshape(2,n,3)[phase,cell]
                actual=[f['Scan 2/EBSD/Data/'+key][cell] for key in ['Phi1','Phi','Phi2']]
                self.assertTrue(np.array_equal(expected,actual))
                self.assertEqual(float(f['Scan 2/EBSD/Data/CI'][cell]),c['ncc'][i])

    def test_computed_solutions_survive_missing_quality_and_unaccepted_sweep(self):
        s = deepcopy(self.snapshot)
        cell = 1
        phase = int(s['results']['phase'][cell]); other = 1-phase
        s['results']['sweep'][cell] = -1
        s['results']['ncc'][cell] = None
        s['results']['nmi'][cell] = -10
        s['results']['z'][cell] = None
        for key in ('ncc', 'nmi', 'z'): s['candidates'][key][other*6+cell] = None
        h5 = self.out/'missing-quality.h5'
        write_emsphinx(h5, s)
        with h5py.File(h5) as f:
            self.assertEqual(f['Scan 1/EBSD/Data/Phase'][cell], phase)
            self.assertEqual(f['Scan 1/EBSD/Data/Sweep'][cell], -1)
            self.assertTrue(np.isnan(f['Scan 1/EBSD/Data/CI'][cell]))
            self.assertEqual(f['Scan 2/EBSD/Data/Phase'][cell], other)
            self.assertTrue(np.isnan(f['zebsdsolve/Selected/ncc'][cell]))
            self.assertTrue(np.isnan(f['zebsdsolve/Candidates/ncc'][other,cell]))

    def test_all_attempted_candidates_export_without_selected_phase(self):
        s = deepcopy(self.snapshot)
        s['results']['phase'][1] = -1
        target = self.out/'candidates-without-selected.h5'
        write_emsphinx(target, s)
        with h5py.File(target) as f:
            self.assertEqual(f['Scan 1/EBSD/Data/Phase'][1], 255)
            self.assertEqual(set([int(f['Scan 2/EBSD/Data/Phase'][1]), int(f['Scan 3/EBSD/Data/Phase'][1])]), {0,1})
            self.assertTrue(np.all(f['zebsdsolve/Selected/quaternions'][1] == 0))
        # The same rule applies to a sole retained phase candidate.
        s['phases'] = s['phases'][:1]
        s['candidates'] = {key: 1 if key == 'phase_count' else value[:6*(4 if key == 'quaternions' else 3 if key == 'euler' else 1)] for key,value in s['candidates'].items()}
        write_emsphinx(target, s)
        with h5py.File(target) as f: self.assertEqual(f['Scan 2/EBSD/Data/Phase'][1], 0)

    def test_unresolved_frame_and_source_overwrite_fail_before_write(self):
        # Patterns made in memory are no Oxford acquisition to copy.
        target=self.out/'blocked.h5oina'
        with self.assertRaisesRegex(Error, 'NotAnOxfordAcquisition'): self.s.export(target)
        self.assertFalse(target.exists())
        s = self.oxford_solver()
        s.index()
        with self.assertRaisesRegex(Error, 'replace an open source file'):
            s.export(self.baseline)
        self.assertEqual(self.original_hash,hashlib.sha256(self.baseline.read_bytes()).hexdigest())

    def test_acquisition_phases_are_replaced_by_masters(self):
        import shutil
        source=self.out/'sparse.h5oina';target=self.out/'sparse-output.h5oina'
        shutil.copyfile(self.baseline,source)
        with h5py.File(source,'r+') as f:
            phases=f['1/EBSD/Header/Phases']
            f.move('1/EBSD/Header/Phases/1','1/EBSD/Header/Phases/7')
            f['1/EBSD/Data/Phase'][...]=7
            # AZtec's Ti-Hex: no master matches it (space group 0)
            ti=phases.create_group('3'); ti.create_dataset('Phase Name',data='Ti-Hex')
            ti.create_dataset('Space Group',data=[0]); ti.create_dataset('Laue Group',data=[9])
            ti.create_dataset('Lattice Dimensions',data=[[2.954,2.954,4.729]]).attrs['Unit']='angstrom'
            ti.create_dataset('Lattice Angles',data=[np.deg2rad([90,90,120])]).attrs['Unit']='rad'
            gan=self.snapshot['phases'][1]; g=phases.create_group('9')
            g.create_dataset('Space Group',data=[gan['space_group']]); g.create_dataset('Laue Group',data=[gan['laue']])
            g.create_dataset('Lattice Dimensions',data=[gan['lattice'][:3]]).attrs['Unit']='angstrom'
            g.create_dataset('Lattice Angles',data=[np.deg2rad(gan['lattice'][3:])]).attrs['Unit']='rad'
        s = self.oxford_solver(source)
        s.frame = {'axes': [2, -1, 3], 'active': False, 'crystal': 'x_astar_z_c'}
        s.index()
        phase = s.results()['phase'].reshape(-1)
        valid = phase >= 0
        s.export(target)
        with h5py.File(target) as f:
            self.assertEqual(set(f['1/EBSD/Header/Phases']),{'1','2'})
            for pid,p in enumerate(self.snapshot['phases'],1):
                self.assertEqual(f[f'1/EBSD/Header/Phases/{pid}/Phase Name'].asstr()[0],p['name'])
            values=f['1/EBSD/Data/Phase'][()]
            self.assertTrue(np.all(values[~valid]==0))
            np.testing.assert_array_equal(values[valid],phase[valid]+1)

    def test_z_frozen_context_and_latest_roi_export(self):
        old=self.s.export_snapshot()
        moved=list(old['geometry']['pc']);moved[0]+=.1
        self.s.set_geometry(pc=moved)
        self.s.configure(phase_by='ncc')
        frozen=self.s.export_snapshot()
        self.assertEqual(frozen['geometry'],old['geometry'])
        self.assertEqual(frozen['settings'],old['settings'])
        self.assertEqual(frozen['pattern_centres'],old['pattern_centres'])
        self.s.configure(roi_x=0,roi_y=0,roi_w=1,roi_h=1)
        self.s.index()
        latest = self.s.export_snapshot()
        self.assertEqual(latest['geometry']['pc'], moved)
        self.assertGreaterEqual(latest['results']['phase'][0], 0)
        self.assertEqual(latest['results']['phase'][1:], [-1] * 5)
        self.s.configure(roi_x=0,roi_y=0,roi_w=0,roi_h=0)
        self.s.index()
        self.assertEqual(self.s.export_snapshot()['geometry']['pc'],moved)

    def test_plane_snapshot_uses_frozen_pc_and_resets_on_source_change(self):
        from zebsdsolve._native import Geometry
        import ctypes
        self.assertEqual((ctypes.sizeof(Geometry), Geometry.plane_kind.offset, Geometry.plane.offset), (192, 88, 96))
        s = self.oxford_solver()
        px = s.geometry['px_um']
        s.set_geometry(rot=[.002, -.003, .001])
        self.assertEqual(s.geometry['px_um'], px)
        P = np.array([[.001,.002,.4],[.003,.004,.2],[.005,.006,.5],[0,0,1.]])
        s.set_geometry(plane_kind='affine', plane=P)
        self.assertTrue(np.array_equal(s.geometry['plane'], P))
        centre_pc = (P @ [1., .5, 1.])[:3].tolist()
        self.assertEqual(s.geometry['pc'], centre_pc)
        s.index()
        frozen = s.export_snapshot()
        self.assertEqual(frozen['geometry']['pc'], centre_pc)
        target = self.out/'frozen-plane.h5'
        s.export(target)
        with h5py.File(target, 'r') as f:
            self.assertTrue(np.array_equal(f['zebsdsolve/PatternCentres'][()], np.asarray(frozen['pattern_centres']).reshape(6,3)))
            self.assertIn('Bruker', f['zebsdsolve/PatternCentres'].attrs['Convention'])
        expected = np.array([P @ [c,r,1.] for r in range(2) for c in range(3)])[:,:3]
        self.assertTrue(np.allclose(np.asarray(frozen['pattern_centres']).reshape(-1,3), expected, atol=1e-12))
        s.set_geometry(plane_kind='none', pc=[.2,.3,.4])
        self.assertEqual(s.export_snapshot(), frozen)
        s.set_geometry(plane_kind='affine', plane=P)
        s.set_patterns(np.zeros((2,3,32,40), dtype=np.float32))
        self.assertEqual(s.geometry['plane_kind'], 'none')
        s.set_geometry(plane_kind='affine', plane=P)
        s.open(self.baseline)
        self.assertEqual(s.geometry['plane_kind'], 'none')
        self.assertEqual(s.geometry['px_um'], px)

    def test_native_pattern_centres_are_stored_and_validated(self):
        target = self.out/'ordinary-native-pcs.h5'
        write_emsphinx(target, self.snapshot)
        with h5py.File(target, 'r') as f:
            self.assertTrue(np.array_equal(f['zebsdsolve/PatternCentres'][()], np.asarray(self.snapshot['pattern_centres']).reshape(6,3)))
        for invalid in [[0,0,0], [float('nan')]*18]:
            bad = deepcopy(self.snapshot)
            bad['pattern_centres'] = invalid
            with self.assertRaisesRegex(ValueError, 'pattern_centres'):
                write_emsphinx(self.out/'invalid-native-pcs.h5', bad)
            self.assertFalse((self.out/'invalid-native-pcs.h5').exists())

    def test_high_level_plane_kind_routes_to_fit_unless_matrix_is_given(self):
        from zebsdsolve.api import _open
        class Recorder:
            def __init__(self): self.settings = {}; self.geometry = {}
            def configure(self, **kwargs): self.settings.update(kwargs)
            def set_patterns(self, scan): pass
            def set_geometry(self, **kwargs): self.geometry.update(kwargs)
        setting = Recorder()
        _open(setting, np.zeros((1,1,4,4)), [], {'plane_kind': 'projective'})
        self.assertEqual(setting.settings, {'plane_kind': 'projective'})
        self.assertEqual(setting.geometry, {})
        P = np.array([[.001,.002,.4],[.003,.004,.2],[.005,.006,.5],[0,0,1.]])
        geometry = Recorder()
        _open(geometry, np.zeros((1,1,4,4)), [], {'plane_kind': 'projective', 'plane': P})
        self.assertEqual(geometry.settings, {})
        self.assertEqual(geometry.geometry['plane_kind'], 'projective')
        self.assertTrue(np.array_equal(geometry.geometry['plane'], P))

    def test_synthesis_preserves_effective_geometry(self):
        P = np.array([[.001,.002,.4],[.003,.004,.2],[.005,.006,.5],[0,0,1.]])
        for oxford, plane in [(False, False), (False, True), (True, False), (True, True)]:
            with self.subTest(oxford=oxford, plane=plane), Solver() as s:
                s.configure(static_background='none', dynamic_background='none', master_smooth=0,
                            toy_rows=2, toy_cols=3, toy_height=32, toy_width=40,
                            toy_counts=0, toy_contrast=1, toy_background_sigma=0,
                            toy_blank=0, toy_spread_deg=0, bandwidth=16, refine_iters=1)
                if oxford:
                    s.open(self.baseline)
                s.add_phase(self.master_paths[0])
                s.set_geometry(rot=[.002,-.003,.001], plane_kind='affine' if plane else 'none', plane=P)
                before = s.geometry
                # (an Oxford scan gives its pixel size; patterns in memory take the detector width's)
                self.assertEqual(before['px_um'], 1000*s.settings['detector_width_mm']/40 if oxford else 0)
                truth = s.synthesize()
                expected = deepcopy(before)
                expected['px_um'] = 1000*s.settings['detector_width_mm']/40
                if plane:
                    expected['pc'] = (P @ [1., .5, 1.])[:3].tolist()
                self.assertEqual(truth['geometry'], expected)
                self.assertEqual(s.geometry, expected)
                qs = truth['quaternions'].reshape(-1,4)
                sim = s.simulate(qs, cells=np.arange(6), full=True)
                raw = np.array([s.pattern(c, processed=False, full=True) for c in range(6)])
                expected_raw = (sim-sim.min())/(np.mean(sim, dtype=np.float64)-sim.min())
                self.assertTrue(np.allclose(raw, expected_raw, rtol=2e-6, atol=2e-6))
                # Both internal pattern replacements must retain the pose and plane,
                # so replay with the same seed reproduces the same quaternions and pixels.
                again = s.synthesize()
                self.assertTrue(np.array_equal(again['quaternions'], truth['quaternions']))
                self.assertTrue(np.array_equal(raw, [s.pattern(c, processed=False, full=True) for c in range(6)]))
                s.index()
                snapshot = s.export_snapshot()
                wire_geometry = dict(expected, plane_kind=int(plane), plane=P.ravel().tolist(), _pad=0)
                self.assertEqual(snapshot['geometry'], wire_geometry)
                self.assertNotIn('calibration', snapshot)
                from zebsdsolve._native import PlaneResult
                report = s._plane_result(PlaneResult())
                self.assertIn('sample_tilt_deg', report['said'])

    def test_native_simulation_and_npz_reload_preserve_crystal_convention(self):
        with Solver() as s:
            s.configure(sim_halfw=8, sim_rank=2, sim_bin_kev=100,
                        static_background='none', dynamic_background='none',
                        master_smooth=0, bandwidth=16, refine_iters=1)
            s.set_crystal(ROOT/'web/app/cif/Ni.cif')
            result = s.simulate_master()
            self.assertEqual(result['failed'], 0)
            s.add_simulated_phase('native Ni')
            direct = s.master(0)
            path = self.out/'native-ni.npz'
            s.save_simulation(path)
            s.add_phase(path)
            self.assertTrue(np.allclose(direct, s.master(1), atol=1e-6))
            s.set_patterns(np.arange(32*40, dtype=np.float32).reshape(1,1,32,40))
            s.index()
            phases = s.export_snapshot()['phases']
            for p in phases:
                self.assertEqual(p['master_source'], 'zebsdsolve')
                self.assertEqual(p['master_crystal_convention'], 'X||a,Z||c*')
            self.assertEqual(phases[1]['master_source_format_version'], 3)

    def test_mask_auto_switch_and_override(self):
        edax=self.out/'edax.h5'
        with h5py.File(edax,'w') as f:
            h=f.create_group('Scan 1/EBSD/Header')
            for key,v in [('nRows',2),('nColumns',3),('Pattern Height',32),('Pattern Width',40)]: h.create_dataset(key,data=[v])
            f.create_dataset('Scan 1/EBSD/Data/Pattern',data=np.zeros((6,32,40),dtype='u1'))
        with Solver() as s:
            s.open(self.baseline); self.assertFalse(s.settings['mask'])
            s.open(edax); self.assertTrue(s.settings['mask'])
            s.configure(mask=False); s.open(edax); self.assertFalse(s.settings['mask'])
            s.configure(mask=True); s.open(self.baseline); self.assertTrue(s.settings['mask'])

if __name__=='__main__': unittest.main(verbosity=2)
