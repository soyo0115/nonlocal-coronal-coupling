"""Offline constrained-transport injection for uniform KHARMA RHDF archives."""

import argparse
import json
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory

import h5py
import numpy as np
from scipy.fft import dctn, idctn

import ks_metric as km
from agn_corona.pilot_states import native_mks_faces


GAS=('prims.rho','prims.u','prims.uvec')
TOL=1.e-12


def block_slice(location,shape,component):
    extent=list(shape)
    extent[2-component]+=1
    offset=np.asarray(location[::-1])*shape
    return tuple(slice(x,x+n) for x,n in zip(offset,extent,strict=True)), tuple(slice(0,n) for n in extent)


def global_faces(h):
    grid=native_mks_faces(h)
    location=h['LogicalLocations'][...]
    data=h['cons.fB']
    shape=h['prims.rho'].shape[1:]
    if data.shape!=(len(location),3,*(n+1 for n in shape)) or data.dtype!=np.float64:
        raise ValueError('non-native B_CT layout')
    if int(h['Info'].attrs.get('IncludesGhost',0)):
        raise ValueError('only interior B_CT restart dumps are supported')
    nz,ny,nx=(len(a)-1 for a in grid[::-1])
    fields=[np.full(s,np.nan) for s in ((nz,ny,nx+1),(nz,ny+1,nx),(nz+1,ny,nx))]
    for i,m in enumerate(location):
        for d,a in enumerate(fields):
            target,source=block_slice(m,shape,d)
            f=data[(i,d,*source)]
            taken=np.isfinite(a[target])
            if not np.isfinite(f).all() or np.any(abs(a[target][taken]-f[taken])>TOL/64.):
                raise ValueError('inconsistent shared native faces')
            a[target]=f
    if any(not np.isfinite(a).all() for a in fields) or not np.allclose(fields[2][0],fields[2][-1],rtol=0.,atol=TOL/64.):
        raise ValueError('incomplete faces or nonperiodic azimuth')
    return tuple(fields),grid


def divergence(f,spacing):
    return sum(np.diff(x,axis=2-i)/spacing[i] for i,x in enumerate(f))


def solenoidal_faces(fields,spacing):
    """Remove the discrete divergence without changing normal boundary flux."""
    dx,dy,dz=spacing
    rhs=divergence(fields,spacing)
    nz,ny,nx=rhs.shape
    eig=np.zeros_like(rhs)
    eig-=4.*np.sin(np.pi*np.arange(nx)/(2.*nx))[None,None,:]**2/dx**2
    eig-=4.*np.sin(np.pi*np.arange(ny)/(2.*ny))[None,:,None]**2/dy**2
    eig-=4.*np.sin(np.pi*np.arange(nz)/nz)[:,None,None]**2/dz**2
    coeff=np.fft.fft(dctn(rhs,axes=(1,2),norm='ortho'),axis=0)
    coeff=np.divide(coeff,eig,out=np.zeros_like(coeff),where=eig!=0.)
    p=idctn(np.fft.ifft(coeff,axis=0).real,axes=(1,2),norm='ortho')
    gx,gy,gz=(np.zeros_like(a) for a in fields)
    gx[:,:,1:-1]=np.diff(p,axis=2)/dx
    gy[:,1:-1,:]=np.diff(p,axis=1)/dy
    gz[1:-1]=np.diff(p,axis=0)/dz
    gz[0]=gz[-1]=(p[0]-p[-1])/dz
    return tuple(a-b for a,b in zip(fields,(gx,gy,gz),strict=True))


def split(fields,spacing):
    """Flux-space projection of a raw phi-only component; exact complementary split."""
    tor=(np.zeros_like(fields[0]),np.zeros_like(fields[1]),fields[2].copy())
    az=solenoidal_faces(tor,spacing)
    pol=tuple(a-b for a,b in zip(fields,az,strict=True))
    if max(np.max(abs(divergence(k,spacing))) for k in (az,pol))>=TOL:
        raise ValueError('solenoidal decomposition diverges')
    return pol,az


def energy_removal(base,grid,spacing,dose,spin=.5,hslope=.3):
    """Phi-independent toroidal removal matched in a declared shell magnetic-energy norm."""
    if not np.isfinite(dose) or dose<=0.:
        raise ValueError('a measured positive shell energy dose is required')
    x,y,_=(.5*(f[1:]+f[:-1]) for f in grid)
    r,th=np.meshgrid(np.exp(x),np.pi*y+.5*(1.-hslope)*np.sin(2.*np.pi*y))
    jac=np.pi*(1.+(1.-hslope)*np.cos(2.*np.pi*y))[:,None]
    g=km.ks_metric_terms(r,th,spin)
    gdet=(r*r+spin**2*np.cos(th)**2)*np.sin(th)*r*jac
    w=np.where((r>=6.)&(r<8.),np.sin(.5*np.pi*(r-6.))**2,0.)
    f3=np.broadcast_to(np.mean(base[2][:-1],axis=0)*w,base[2].shape).copy()
    mode=(np.zeros_like(base[0]),np.zeros_like(base[1]),f3)
    def normal(f):
        u=np.array([.5*(f[0][:,:,1:]+f[0][:,:,:-1])*r,
                    .5*(f[1][:,1:]+f[1][:,:-1])*jac,.5*(f[2][1:]+f[2][:-1])])
        return np.asarray(km.orthonormal_spatial_vector(*(u*g['alpha']/gdet),r,th,a=spin))
    vol=gdet/g['alpha']*np.prod(spacing)
    b,p=normal(base),normal(mode)
    linear=float(np.sum(np.sum(b*p,axis=0)*vol))
    quadratic=float(.5*np.sum(np.sum(p*p,axis=0)*vol))
    disc=linear**2-4.*quadratic*dose
    if linear<=0. or quadratic<=0. or disc<0.:
        raise ValueError('the selected toroidal support cannot remove the matched energy')
    amp=2.*dose/(linear+np.sqrt(disc))
    realized=amp*linear-amp**2*quadratic
    if not np.isclose(realized,dose,atol=0.,rtol=1.e-12):
        raise ValueError('toroidal energy match failed')
    return tuple(-amp*a for a in mode),dict(removed_energy=realized,scale=amp)


def install(control, driven, dest, mode, dose=None, scale=1.):
    if dest.exists():
        raise FileExistsError(dest)
    with h5py.File(control) as c,h5py.File(driven) as s:
        if any(c['Info'].attrs[k]!=s['Info'].attrs[k] for k in ('Time','NCycle')):
            raise ValueError('injection requires equal switch-off clocks and cycles')
        a,grid=global_faces(c)
        b,other=global_faces(s)
        if any(not np.array_equal(g,f) for g,f in zip(grid,other,strict=True)):
            raise ValueError('different CT grids')
    spacing=tuple(float(np.diff(q).mean()) for q in grid)
    if any(not np.allclose(np.diff(q),d,rtol=1.e-11,atol=0.) for q,d in zip(grid,spacing,strict=True)):
        raise ValueError('projection requires uniform logical coordinates')
    delta=tuple(y-x for x,y in zip(a,b,strict=True))
    info={}
    if mode=='removal':
        delta,info=energy_removal(a,grid,spacing,dose)
    elif mode in ('poloidal','toroidal'):
        delta=split(delta,spacing)[('poloidal','toroidal').index(mode)]
    elif mode!='full':
        raise ValueError('unknown seed mode')
    target=tuple(x+scale*y for x,y in zip(a,delta,strict=True))
    dmax=write_faces(control,dest,target,spacing)
    return dict(mode=mode,multiplier=scale,max_div_b=dmax,gas_unchanged=True,**info,
        scope='Offline native-flux change; KHARMA PostInitialize reconstructs primitives.B and total U. A native zero-step qualification is required before D2.')


def write_faces(control,dest,target,spacing):
    if dest.exists():
        raise FileExistsError(dest)
    dmax=float(np.max(abs(divergence(target,spacing))))
    if not np.isfinite(dmax) or dmax>=TOL:
        raise ValueError(f'modified restart MaxDivB={dmax:g} above limit')
    with TemporaryDirectory(prefix='.ct-',dir=dest.parent) as d:
        stage=Path(d)/dest.name
        shutil.copyfile(control,stage)
        with h5py.File(stage,'r+') as h:
            location=h['LogicalLocations'][...]
            shape=h['prims.rho'].shape[1:]
            for i,m in enumerate(location):
                for j,src in enumerate(target):
                    sl,dsl=block_slice(m,shape,j)
                    h['cons.fB'][(i,j,*dsl)]=src[sl]
        with h5py.File(control) as c,h5py.File(stage) as s:
            if any(not np.array_equal(c[k][...],s[k][...]) for k in GAS):
                raise ValueError('offline injection changed the material primitive state')
            packed,_=global_faces(s)
            if any(not np.array_equal(f,v) for f,v in zip(packed,target,strict=True)):
                raise ValueError('written CT arrays do not reproduce the injection')
        stage.replace(dest)
    return dmax


if __name__=='__main__':
    arg=argparse.ArgumentParser(description=__doc__)
    for name in ('control','driven','dest'):
        arg.add_argument(name,type=Path)
    arg.add_argument('mode',choices=('full','poloidal','toroidal','removal'))
    arg.add_argument('--dose',type=float)
    arg.add_argument('--scale',type=float,default=1.)
    a=arg.parse_args()
    print(json.dumps(install(a.control,a.driven,a.dest,a.mode,a.dose,a.scale),allow_nan=False))
