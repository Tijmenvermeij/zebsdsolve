"""Blur/gain image helpers, metadata and the fail-closed cases of the projection fit."""
from pathlib import Path
import sys
import unittest
import numpy as np
from scipy.ndimage import convolve1d
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'python'))
from zebsdsolve import Solver


def transform(image, theta):
    sigma,logrho,power,ay,ax,dy,dx=np.asarray(theta,dtype=np.float64)
    image=np.asarray(image,np.float64)
    if sigma>0:
        radius=int(np.ceil(3*sigma));xx=np.arange(-radius,radius+1,dtype=float)
        kernel=np.exp(-xx*xx/(2*sigma*sigma))
        for axis in (-1,-2):
            image=convolve1d(image,kernel,axis=axis,mode='constant')/convolve1d(np.ones_like(image),kernel,axis=axis,mode='constant')
    h,w=image.shape[-2:];y,x=np.indices((h,w),dtype=float)
    radius=np.sqrt(((y-h/2-dy*h)/(ay*h/2))**2+((x-w/2-dx*w)/(ax*w/2))**2)
    shape=np.maximum(1-radius,0)**power;delta=np.expm1(logrho)
    return (1+delta*shape)*image


def unit(image,mask=None):
    image=np.asarray(image,np.float64)
    keep=np.ones(image.shape[-2:],bool)
    if mask is not None:
        y,x=np.indices(keep.shape);keep=(y-mask[0])**2+(x-mask[1])**2<=mask[2]**2
    out=np.where(keep,image-image[...,keep].mean(axis=-1)[...,None,None],0)
    norm=np.sqrt(np.sum(out*out,axis=(-1,-2),keepdims=True))
    return np.divide(out,norm,out=np.zeros_like(out),where=norm>1e-14)


class BlurGainMetadata(unittest.TestCase):
    def test_optimizer_metadata(self):
        solver=Solver.__new__(Solver)
        theta=np.array([[0,0,1,1,1,0,0]],np.float32)
        m=solver._blur_gain_metadata(True,theta)['blur_gain_optimizer']
        self.assertEqual((m['version'],m['max_evaluations'],m['singleton_max_evaluations']),(2,104,96))
        self.assertEqual(m['log_rho_polish_steps'],[.04375,.021875,.0109375,.00546875])
        self.assertEqual(solver._blur_gain_metadata(False,None),{'blur_gain':False})


class BlurGainProjectionFit(unittest.TestCase):
    def setUp(self):
        self.s=Solver();self.addCleanup(self.s.close)

    def test_identity_and_flat_fail_closed_and_collective_rank(self):
        rng=np.random.default_rng(802)
        a=rng.normal(size=(4,1,15,19)).astype(np.float32)
        y=np.einsum('knhw,k->nhw',a,[.7,.5,.3,.2])
        old=self.s.fit_overlap_projections(y,a)
        new=self.s.fit_overlap_projections(y,a,blur_gain=True)
        np.testing.assert_array_equal(new['blur_gain_theta'],[[0,0,1,1,1,0,0]])
        np.testing.assert_allclose(new['sse'],old['sse'],atol=1e-10)
        for field in ('amplitudes','residual'):
            np.testing.assert_allclose(new[field],old[field],atol=2e-6)
        flat=self.s.fit_overlap_projections(np.full((1,15,19),17,np.float32),a,blur_gain=True)
        self.assertTrue(flat['flat'][0]);self.assertEqual(flat['sse'][0],0)
        invalid=self.s.fit_overlap_projections(y,np.ones_like(a),blur_gain=True)
        self.assertFalse(invalid['objective_valid'][0]);self.assertTrue(np.isnan(invalid['sse'][0]))
        # Duplicate and collective rank deficiency must not be concealed by a nuisance fit.
        for aa in (a[[0,0]],np.concatenate([a[:2],(a[:1]+a[1:2])],axis=0)):
            r=self.s.fit_overlap_projections(y,aa,blur_gain=True)
            self.assertFalse(r['objective_valid'][0]);self.assertTrue(np.isnan(r['amplitudes']).all())
        duplicate=self.s.fit_overlap_projections(-a[0],a[[0,0]],blur_gain=True)
        self.assertAlmostEqual(float(duplicate['component_correlation'][0]),1,delta=2e-6)
        self.assertEqual(float(duplicate['relative_gram_condition'][0]),0)
        np.testing.assert_allclose(duplicate['single_sse'][0],[1,1],atol=3e-6)
        self.assertAlmostEqual(float(duplicate['best_single_sse'][0]),1,delta=3e-6)

    def test_zero_composite_has_no_ncc(self):
        a=np.tile(np.array([-1,-1,1,1],np.float32),(4,1))[None]
        for enabled in (False,True):
            r=self.s.fit_overlap_projections(-a,a[None],blur_gain=enabled)
            np.testing.assert_array_equal(r['amplitudes'],0)
            self.assertTrue(r['objective_valid'][0])
            self.assertAlmostEqual(float(r['sse'][0]),1,delta=2e-6)
            self.assertTrue(np.isnan(r['mixture_ncc'][0]))

if __name__=='__main__':unittest.main()
