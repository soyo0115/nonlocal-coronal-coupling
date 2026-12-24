"""Assemble Athena++ per-meshblock VTK dumps on a global fixed grid.

Two-dimensional data retain the historical ``(r, theta)`` array layout.
Three-dimensional data are assembled as ``(r, theta, phi)`` arrays rather
than silently selecting one azimuthal slab. Every global cell must be covered
exactly once.
"""

import glob
import os
import re
import sys

import numpy as np

# Reader shipped with this Athena++ source tree.
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.abspath(os.path.join(SCRIPT_DIR, "..", ".."))
sys.path.insert(0, os.path.join(REPO_ROOT, "vis", "python"))
import athena_read  # noqa: E402


def _centers(faces):
    return 0.5 * (faces[:-1] + faces[1:])


def _coordinate_key(value):
    """Return a stable key for a block-boundary coordinate."""
    return round(float(value), 12)


def _global_axis(face_sets):
    """Build one global face array and block-start offset table."""
    starts = sorted(face_sets)
    if not starts:
        raise ValueError("cannot assemble an empty coordinate axis")
    faces = np.concatenate([face_sets[start][:-1] for start in starts]
                           + [face_sets[starts[-1]][-1:]])
    offsets = {}
    offset = 0
    for start in starts:
        offsets[start] = offset
        offset += face_sets[start].size - 1
    if np.any(np.diff(faces) <= 0.0):
        raise ValueError("assembled coordinate faces are not strictly increasing")
    return faces, offsets


def list_dumps(run_dir, prefix, output_id="out2"):
    """Return sorted list of available dump indices for meshblock 0."""
    pat = os.path.join(
        run_dir, "%s.block0.%s.*.vtk" % (prefix, output_id))
    idx = []
    for f in glob.glob(pat):
        tag = f.split(".%s." % output_id)[-1].split(".vtk")[0]
        try:
            idx.append(int(tag))
        except ValueError:
            pass
    return sorted(idx)


def discover_block_files(run_dir, prefix, dump, output_id="out2"):
    """Return block files in numerical block order for one dump."""
    pattern = os.path.join(
        run_dir, "%s.block*.%s.%05d.vtk" % (prefix, output_id, dump))
    indexed = []
    for path in glob.glob(pattern):
        match = re.search(r"\.block(\d+)\.%s\." % re.escape(output_id), path)
        if match is not None:
            indexed.append((int(match.group(1)), path))
    if indexed:
        indexed.sort()
        ids = [item[0] for item in indexed]
        if ids != list(range(len(ids))):
            raise ValueError("meshblock IDs are not contiguous: %s" % ids)
        return [item[1] for item in indexed]

    serial = os.path.join(
        run_dir, "%s.%s.%05d.vtk" % (prefix, output_id, dump))
    if os.path.isfile(serial):
        return [serial]
    raise IOError("no VTK blocks found for dump %d with pattern %s" %
                  (dump, pattern))


def read_vtk_time(path):
    """Read the physical time from an Athena++ VTK header."""
    with open(path, "rb") as stream:
        stream.readline()
        header = stream.readline()
    match = re.search(rb"time=([+\-0-9.eE]+)", header)
    if match is None:
        raise ValueError("VTK header has no time field: %s" % path)
    return float(match.group(1))


def load_snapshot(run_dir, prefix, dump, nblocks=None, output_id="out2",
                  required_fields=None):
    """Load one dump and stitch all meshblocks onto the global fixed grid.

    Returns
    -------
    dict with:
        r, theta, phi : 1D cell-centre coordinate arrays
        R, TH, PH     : coordinate meshgrids
        fields        : 2D ``(nr, ntheta)`` arrays when ``nphi == 1`` and 3D
                        ``(nr, ntheta, nphi)`` arrays otherwise
    """
    if nblocks is None:
        block_files = discover_block_files(run_dir, prefix, dump, output_id)
    else:
        block_files = [os.path.join(
            run_dir, "%s.block%d.%s.%05d.vtk" %
            (prefix, block, output_id, dump)) for block in range(nblocks)]

    snapshot_time = read_vtk_time(block_files[0])

    # First pass: collect block extents to build the global face arrays.
    r_faces_set = {}
    th_faces_set = {}
    ph_faces_set = {}
    blocks = []
    for fname in block_files:
        xf, yf, zf, data = athena_read.vtk(fname)
        blocks.append((xf, yf, zf, data))
        r_faces_set[_coordinate_key(xf[0])] = xf
        th_faces_set[_coordinate_key(yf[0])] = yf
        ph_faces_set[_coordinate_key(zf[0])] = zf

    # Blocks are contiguous, so the shared trailing face is retained only for
    # the final coordinate segment on each axis.
    r_faces, r_start_to_i = _global_axis(r_faces_set)
    th_faces, th_start_to_j = _global_axis(th_faces_set)
    phi_face_sizes = {faces.size for faces in ph_faces_set.values()}
    if phi_face_sizes == {1}:
        # Athena++ writes a collapsed VTK coordinate (DIMENSIONS ... ... 1)
        # but still stores one cell-data slab for a 2-D mesh.
        if len(ph_faces_set) != 1:
            raise ValueError("2D VTK blocks disagree on collapsed phi coordinate")
        ph_faces = next(iter(ph_faces_set.values())).copy()
        ph_start_to_k = {next(iter(ph_faces_set)): 0}
        phi = ph_faces.copy()
    else:
        if 1 in phi_face_sizes:
            raise ValueError("mixed collapsed and finite phi VTK blocks")
        ph_faces, ph_start_to_k = _global_axis(ph_faces_set)
        phi = _centers(ph_faces)
    r = _centers(r_faces)
    theta = _centers(th_faces)
    nr, nth, nph = r.size, theta.size, phi.size

    first_data = blocks[0][3]
    scalar_keys = [
        key for key, value in first_data.items()
        if np.asarray(value).ndim == 3]
    vector_keys = [
        key for key, value in first_data.items()
        if np.asarray(value).ndim == 4 and np.asarray(value).shape[-1] == 3]
    required = ({"rho", "press", "gamma", "pmag", "Jsq", "Qohm", "vel", "Bcc"}
                if required_fields is None else set(required_fields))
    missing = required.difference(first_data)
    if missing:
        raise KeyError("VTK dump is missing required fields: %s" % sorted(missing))
    global_shape = (nr, nth, nph)
    fields = {key: np.full(global_shape, np.nan) for key in scalar_keys}
    for key in vector_keys:
        for comp in range(1, 4):
            fields["%s%d" % (key, comp)] = np.full(global_shape, np.nan)

    coverage = np.zeros(global_shape, dtype=np.uint8)
    for xf, yf, zf, data in blocks:
        i0 = r_start_to_i[_coordinate_key(xf[0])]
        j0 = th_start_to_j[_coordinate_key(yf[0])]
        k0 = ph_start_to_k[_coordinate_key(zf[0])]
        nr_b = xf.size - 1
        nth_b = yf.size - 1
        nph_b = max(zf.size - 1, 1)
        region = np.s_[i0:i0 + nr_b, j0:j0 + nth_b, k0:k0 + nph_b]
        if np.any(coverage[region] != 0):
            raise ValueError("overlapping VTK meshblocks in assembled snapshot")
        coverage[region] = 1
        expected_scalar_shape = (nph_b, nth_b, nr_b)
        for key in scalar_keys:
            arr = np.asarray(data[key])
            if arr.shape != expected_scalar_shape:
                raise ValueError("field %s has shape %s, expected %s" %
                                 (key, arr.shape, expected_scalar_shape))
            fields[key][region] = np.transpose(arr, (2, 1, 0))
        for key in vector_keys:
            arr = np.asarray(data[key])
            expected_vector_shape = expected_scalar_shape + (3,)
            if arr.shape != expected_vector_shape:
                raise ValueError("field %s has shape %s, expected %s" %
                                 (key, arr.shape, expected_vector_shape))
            for comp in range(3):
                fields["%s%d" % (key, comp + 1)][region] = np.transpose(
                    arr[:, :, :, comp], (2, 1, 0))

    if np.any(coverage != 1):
        raise ValueError("VTK meshblocks do not cover the assembled global grid")

    if nph == 1:
        fields = {key: value[:, :, 0] for key, value in fields.items()}
        R, TH = np.meshgrid(r, theta, indexing="ij")
        PH = np.full_like(R, phi[0])
        spatial_dimensions = 2
    else:
        R, TH, PH = np.meshgrid(r, theta, phi, indexing="ij")
        spatial_dimensions = 3
    phi_periodic = (
        nph > 1
        and np.isclose(ph_faces[-1] - ph_faces[0], 2.0 * np.pi,
                       rtol=1.0e-6, atol=1.0e-6))
    return dict(r=r, theta=theta, phi=phi, r_faces=r_faces,
                th_faces=th_faces, ph_faces=ph_faces, R=R, TH=TH, PH=PH,
                fields=fields, nr=nr, nth=nth, nphi=nph,
                spatial_dimensions=spatial_dimensions,
                phi_periodic=phi_periodic, nblocks=len(block_files),
                output_id=output_id, time=snapshot_time)
