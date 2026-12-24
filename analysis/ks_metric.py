"""Kerr-Schild spherical metric utilities for the plasmoid-kinematics pipeline.

Athena++ was configured with ``--coord=kerr-schild`` (M = 1, a = 0.5) for the
G3 M87 runs analysed here.  The relevant coordinates are the spherical
Kerr-Schild coordinates (t, r, theta, phi).  This module provides:

* the spatial 3-metric g_ij, the lapse alpha and the shift beta^i (ADM form),
* conversion of the Athena++ primitive 3-velocity (the "Lorentz-boosted"
  coordinate velocity ``uu^i`` stored as ``vel1/2/3``) into the physical
  (normal-observer / tetrad) 3-velocity beta^i_hat, its magnitude beta and the
  Lorentz factor W = gamma,
* the fluid-frame magnetic invariant b^2 used as a weight, including the
  independent electric field when it is available, and the local Alfven speed.

Physics care (past mistakes to avoid): all vector norms use the KS spatial
3-metric g_ij, never a flat-space norm.  The Lorentz factor comes from the
metric normalisation W^2 = 1 + g_ij uu^i uu^j, and the physical speed is
beta = sqrt(1 - 1/W^2) < 1 by construction.

Reference conventions follow the Athena++ GR (Kerr-Schild) implementation, e.g.
White, Stone & Gammie (2016) and the Athena++ ``coordinates`` module.
"""

import numpy as np


def _nonnegative_up_to_roundoff(name, values, scale=None):
    """Return non-negative values, rejecting violations larger than roundoff."""
    values = np.asarray(values, dtype=float)
    if not np.all(np.isfinite(values)):
        raise ValueError("%s contains a non-finite value" % name)
    if scale is None:
        scale = np.abs(values)
    scale = np.asarray(scale, dtype=float)
    tolerance = (64.0 * np.finfo(float).eps
                 * np.maximum(np.abs(scale), np.finfo(float).tiny))
    if np.any(values < -tolerance):
        raise ValueError("%s is negative beyond floating-point roundoff" % name)
    return np.maximum(values, 0.0)


def ks_metric_terms(r, theta, a=0.5):
    """Return ADM quantities for spherical Kerr-Schild (M = 1, spin ``a``).

    Parameters
    ----------
    r, theta : ndarray
        Coordinate radius and polar angle (broadcastable).
    a : float
        Black-hole spin parameter.

    Returns
    -------
    dict with keys
        g_rr, g_thth, g_phph, g_rph : covariant spatial 3-metric components
            (g_rth = g_thph = 0 in these coordinates).
        alpha : lapse.
        beta_r : contravariant radial shift beta^r (the only non-zero shift).
        sqrt_gamma : sqrt(det(g_ij)), the spatial volume element.
    """
    r = np.asarray(r, dtype=float)
    theta = np.asarray(theta, dtype=float)
    if not np.all(np.isfinite(r)) or not np.all(np.isfinite(theta)):
        raise ValueError("Kerr-Schild coordinates must be finite")
    sin2 = np.sin(theta) ** 2
    cos2 = np.cos(theta) ** 2
    sigma = r * r + a * a * cos2
    if not np.isfinite(a) or np.any(sigma <= 0.0):
        raise ValueError("invalid Kerr-Schild spin or ring-singular coordinate")

    # 2 M r / Sigma with M = 1
    z = 2.0 * r / sigma

    g_rr = 1.0 + z
    g_thth = sigma
    g_phph = (r * r + a * a + z * a * a * sin2) * sin2
    g_rph = -a * sin2 * (1.0 + z)
    # (g_rth = g_rphi cross terms other than g_rph vanish; g_thph = 0.)

    alpha = 1.0 / np.sqrt(1.0 + z)
    beta_r = z / (1.0 + z)  # beta^r (contravariant)

    # det of the 3-metric: g = Sigma * (1 + z) * sin^2(theta) * ... ; compute
    # directly from the block structure.  With g_thth decoupled,
    # det = g_thth * (g_rr g_phph - g_rph^2).
    det = g_thth * (g_rr * g_phph - g_rph * g_rph)
    det_scale = np.abs(g_thth) * (
        np.abs(g_rr * g_phph) + np.abs(g_rph * g_rph))
    det = _nonnegative_up_to_roundoff("Kerr-Schild spatial determinant",
                                      det, det_scale)
    if not all(np.all(np.isfinite(value)) for value in
               (g_rr, g_thth, g_phph, g_rph, alpha, beta_r)):
        raise ValueError("Kerr-Schild metric contains a non-finite value")
    sqrt_gamma = np.sqrt(det)

    return dict(g_rr=g_rr, g_thth=g_thth, g_phph=g_phph, g_rph=g_rph,
                alpha=alpha, beta_r=beta_r, sqrt_gamma=sqrt_gamma, sigma=sigma)


def physical_velocity(vel1, vel2, vel3, r, theta, a=0.5):
    """Convert Athena++ primitive velocities to physical beta and W = gamma.

    Athena++ (GR) stores in ``vel1/2/3`` the components of the fluid four-velocity
    projected into the normal frame, i.e. ``uu^i = u^i + W beta^i / alpha`` which
    are exactly the "Lorentz-boosted" velocities with normalisation

        W^2 = 1 + g_ij uu^i uu^j .

    The physical (normal-observer-frame) 3-velocity is v^i_hat with magnitude
    beta = |v| = sqrt(1 - 1 / W^2).

    Returns
    -------
    beta : ndarray
        Physical speed magnitude (< 1).
    W : ndarray
        Lorentz factor gamma.
    vsq_ij : dict
        Per-component contributions g_ii (uu^i)^2 (plus cross term) so callers
        can build anisotropy ratios; keys 'rr','thth','phph','cross'.
    """
    m = ks_metric_terms(r, theta, a=a)
    uu1 = np.asarray(vel1, dtype=float)
    uu2 = np.asarray(vel2, dtype=float)
    uu3 = np.asarray(vel3, dtype=float)
    if not all(np.all(np.isfinite(value)) for value in (uu1, uu2, uu3)):
        raise ValueError("Athena primitive velocity contains a non-finite value")

    # g_ij uu^i uu^j with only g_rph as off-diagonal (r-phi) cross term.
    q_rr = m['g_rr'] * uu1 * uu1
    q_thth = m['g_thth'] * uu2 * uu2
    q_phph = m['g_phph'] * uu3 * uu3
    q_cross = 2.0 * m['g_rph'] * uu1 * uu3

    gsq = q_rr + q_thth + q_phph + q_cross
    gsq_scale = np.abs(q_rr) + np.abs(q_thth) + np.abs(q_phph) + np.abs(q_cross)
    gsq = _nonnegative_up_to_roundoff("g_ij uu^i uu^j", gsq, gsq_scale)
    W = np.sqrt(1.0 + gsq)
    beta = np.sqrt(gsq / (1.0 + gsq))

    vsq = dict(rr=q_rr, thth=q_thth, phph=q_phph, cross=q_cross)
    return beta, W, vsq


def orthonormal_spatial_vector(vec1, vec2, vec3, r, theta, a=0.5):
    """Project a contravariant spatial vector onto the local KS triad.

    Gram--Schmidt starts from the coordinate radial direction and then removes
    its projection from the azimuthal direction.  This is the same orientation
    used for the velocity and three-dimensional source perturbations.
    """
    m = ks_metric_terms(r, theta, a=a)
    value1 = np.asarray(vec1, dtype=float)
    value2 = np.asarray(vec2, dtype=float)
    value3 = np.asarray(vec3, dtype=float)
    if not all(np.all(np.isfinite(value)) for value in
               (value1, value2, value3)):
        raise ValueError("spatial vector contains a non-finite value")

    grr = m["g_rr"]
    grp = m["g_rph"]
    gpp = m["g_phph"]
    if (not np.all(np.isfinite(grr)) or not np.all(np.isfinite(grp))
            or not np.all(np.isfinite(gpp)) or np.any(grr <= 0.0)):
        raise ValueError("invalid Kerr-Schild spatial metric")
    sqrt_grr = np.sqrt(grr)
    phi_norm_sq = gpp - grp * grp / grr
    phi_norm_sq = _nonnegative_up_to_roundoff(
        "Kerr-Schild azimuthal triad norm", phi_norm_sq,
        np.abs(gpp) + np.abs(grp * grp / grr))

    radial = sqrt_grr * value1 + grp * value3 / sqrt_grr
    polar = np.sqrt(m["g_thth"]) * value2
    azimuthal = np.sqrt(phi_norm_sq) * value3
    return radial, polar, azimuthal


def orthonormal_velocity(vel1, vel2, vel3, r, theta, a=0.5):
    """Return physical velocity components in a local orthonormal (tetrad) basis.

    The normal-frame 3-velocity is v^i_hat = uu^i / W.  We express its magnitude
    per direction in an orthonormal basis so that in-plane (radial-hat) vs
    out-of-plane (theta-hat) speeds are directly comparable.

    Because the r-phi cross term couples r and phi, we build an orthonormal
    triad by Gram-Schmidt on (e_r, e_phi) and keep e_theta as g_thth^{1/2}.
    The returned components are signed. In particular, the projection onto
    e_r-hat contains both v^r and the g_rphi v^phi cross term.

    Returns
    -------
    vr_hat, vth_hat, vphi_hat : ndarray
        Orthonormal-frame velocity components (v^i_hat, physical, dimensionless).
    W : ndarray
        Lorentz factor.
    """
    _, W, _ = physical_velocity(vel1, vel2, vel3, r, theta, a=a)
    uu1, uu2, uu3 = np.asarray(vel1), np.asarray(vel2), np.asarray(vel3)

    # Normal-frame contravariant velocity v^i = uu^i / W.
    v1 = uu1 / W
    v2 = uu2 / W
    v3 = uu3 / W
    vr_hat, vth_hat, vphi_hat = orthonormal_spatial_vector(
        v1, v2, v3, r, theta, a=a)
    return vr_hat, vth_hat, vphi_hat, W


def ideal_comoving_magnetic_orthonormal(
        vel1, vel2, vel3, Bcc1, Bcc2, Bcc3, r, theta, a=0.5):
    """Return ideal-MHD magnetic components in the fluid rest frame.

    Athena++ stores ``Bcc^i = B_normal^i / alpha``.  We recover the Eulerian
    magnetic vector, project it and the velocity onto the same KS triad, and
    apply the exact local Lorentz transformation with ``E = -v x B``:

        B_com = B / W + W v (v . B) / (W + 1).

    The spatial axes are the non-rotating axes associated with that canonical
    boost.  Their squared Euclidean norm is the ideal-MHD invariant ``b^2``.
    """
    metric = ks_metric_terms(r, theta, a=a)
    vr, vtheta, vphi, W = orthonormal_velocity(
        vel1, vel2, vel3, r, theta, a=a)
    br, btheta, bphi = orthonormal_spatial_vector(
        metric["alpha"] * np.asarray(Bcc1, dtype=float),
        metric["alpha"] * np.asarray(Bcc2, dtype=float),
        metric["alpha"] * np.asarray(Bcc3, dtype=float),
        r, theta, a=a)
    dot = vr * br + vtheta * btheta + vphi * bphi
    factor = W / (W + 1.0)
    result = (
        br / W + factor * vr * dot,
        btheta / W + factor * vtheta * dot,
        bphi / W + factor * vphi * dot,
    )
    bsq = sum(component * component for component in result)
    bsq = _nonnegative_up_to_roundoff(
        "ideal comoving magnetic norm", bsq,
        sum(np.abs(component * component) for component in result))
    return result[0], result[1], result[2], bsq, W


def coordinate_rate_to_orthonormal(dr_dt, dtheta_dt, dphi_dt,
                                   r, theta, a=0.5):
    """Convert a coordinate worldline rate to Eulerian tetrad velocity.

    In ADM form the normal-observer velocity is
    ``v^i=(dx^i/dt+beta^i)/alpha``. This is the required conversion for a
    tracked centroid; the spatial line element divided by coordinate time
    omits both lapse and shift and is not a physical local speed.
    """
    m = ks_metric_terms(r, theta, a=a)
    rate_r = np.asarray(dr_dt, dtype=float)
    rate_theta = np.asarray(dtheta_dt, dtype=float)
    rate_phi = np.asarray(dphi_dt, dtype=float)
    if not all(np.all(np.isfinite(value)) for value in
               (rate_r, rate_theta, rate_phi)):
        raise ValueError("coordinate worldline rate must be finite")
    v1 = (rate_r + m["beta_r"]) / m["alpha"]
    v2 = rate_theta / m["alpha"]
    v3 = rate_phi / m["alpha"]

    sqrt_grr = np.sqrt(m["g_rr"])
    phi_norm_sq = m["g_phph"] - m["g_rph"] * m["g_rph"] / m["g_rr"]
    phi_norm_sq = _nonnegative_up_to_roundoff(
        "Kerr-Schild azimuthal triad norm", phi_norm_sq,
        np.abs(m["g_phph"]) + np.abs(m["g_rph"] * m["g_rph"] / m["g_rr"]))
    vr_hat = sqrt_grr * v1 + m["g_rph"] * v3 / sqrt_grr
    vtheta_hat = np.sqrt(m["g_thth"]) * v2
    vphi_hat = np.sqrt(phi_norm_sq) * v3
    beta_sq = vr_hat * vr_hat + vtheta_hat * vtheta_hat + vphi_hat * vphi_hat
    if (not np.all(np.isfinite(beta_sq)) or np.any(beta_sq < 0.0)
            or np.any(beta_sq >= 1.0)):
        raise ValueError("coordinate worldline is not finite and timelike")
    return vr_hat, vtheta_hat, vphi_hat, np.sqrt(beta_sq)


def lorentz_boost_velocity(vr, vtheta, vphi,
                           frame_vr, frame_vtheta, frame_vphi):
    """Transform tetrad velocities into an arbitrarily moving local frame.

    All inputs are physical components in the same orthonormal tetrad.  The
    frame velocity is measured in the original tetrad, and the returned
    velocity is measured in that frame.  This is the exact special-relativistic
    velocity transform applied locally; no component is dropped or subtracted
    Galileanly.
    """
    velocity = np.broadcast_arrays(
        np.asarray(vr, dtype=float), np.asarray(vtheta, dtype=float),
        np.asarray(vphi, dtype=float))
    # Re-broadcast both triplets together because the frame may itself be an
    # array even when the input velocity is scalar (or vice versa).
    vr, vtheta, vphi, br, bt, bp = np.broadcast_arrays(
        velocity[0], velocity[1], velocity[2],
        np.asarray(frame_vr, dtype=float),
        np.asarray(frame_vtheta, dtype=float),
        np.asarray(frame_vphi, dtype=float))
    if not all(np.all(np.isfinite(value)) for value in
               (vr, vtheta, vphi, br, bt, bp)):
        raise ValueError("Lorentz-boost velocities must be finite")

    speed_sq = vr * vr + vtheta * vtheta + vphi * vphi
    frame_sq = br * br + bt * bt + bp * bp
    if np.any(speed_sq < 0.0) or np.any(speed_sq >= 1.0):
        raise ValueError("input tetrad velocity must be subluminal")
    if np.any(frame_sq < 0.0) or np.any(frame_sq >= 1.0):
        raise ValueError("local-frame velocity must be subluminal")

    gamma_frame = 1.0 / np.sqrt(1.0 - frame_sq)
    dot = br * vr + bt * vtheta + bp * vphi
    denominator = gamma_frame * (1.0 - dot)
    if np.any(denominator <= 0.0) or not np.all(np.isfinite(denominator)):
        raise ValueError("Lorentz boost has a nonpositive denominator")

    # U'^i/U'^0 for a boost by frame velocity b.  The b=0 limit is exact:
    # coefficient=-1 multiplies an identically zero vector.
    coefficient = -gamma_frame.copy()
    nonzero = frame_sq > 0.0
    correction = np.zeros_like(coefficient)
    np.divide((gamma_frame - 1.0) * dot, frame_sq,
              out=correction, where=nonzero)
    coefficient += correction
    boosted = (
        (vr + coefficient * br) / denominator,
        (vtheta + coefficient * bt) / denominator,
        (vphi + coefficient * bp) / denominator,
    )
    boosted_sq = sum(component * component for component in boosted)
    if (not np.all(np.isfinite(boosted_sq)) or np.any(boosted_sq < 0.0)
            or np.any(boosted_sq >= 1.0)):
        raise ValueError("boosted tetrad velocity must be subluminal")
    return boosted


def lorentz_boost_electromagnetic(
        er, etheta, ephi, br, btheta, bphi,
        frame_vr, frame_vtheta, frame_vphi):
    """Transform local orthonormal electric and magnetic fields.

    The frame velocity is measured in the original orthonormal tetrad. The
    returned components use the canonical, rotation-free axes of that moving
    frame. With c = 1, the exact local special-relativistic transformation is

        E' = gamma (E + beta x B)
             - gamma^2 beta (beta . E) / (gamma + 1),
        B' = gamma (B - beta x E)
             - gamma^2 beta (beta . B) / (gamma + 1).

    This routine must receive physical tetrad fields, not Athena++'s
    lapse-scaled coordinate components.
    """
    values = np.broadcast_arrays(
        np.asarray(er, dtype=float),
        np.asarray(etheta, dtype=float),
        np.asarray(ephi, dtype=float),
        np.asarray(br, dtype=float),
        np.asarray(btheta, dtype=float),
        np.asarray(bphi, dtype=float),
        np.asarray(frame_vr, dtype=float),
        np.asarray(frame_vtheta, dtype=float),
        np.asarray(frame_vphi, dtype=float),
    )
    er, etheta, ephi, br, btheta, bphi, vr, vtheta, vphi = values
    if not all(np.all(np.isfinite(value)) for value in values):
        raise ValueError("Lorentz-boost electromagnetic fields must be finite")

    frame_sq = vr * vr + vtheta * vtheta + vphi * vphi
    if np.any(frame_sq < 0.0) or np.any(frame_sq >= 1.0):
        raise ValueError("electromagnetic-frame velocity must be subluminal")
    gamma = 1.0 / np.sqrt(1.0 - frame_sq)
    longitudinal = gamma * gamma / (gamma + 1.0)
    electric_dot = vr * er + vtheta * etheta + vphi * ephi
    magnetic_dot = vr * br + vtheta * btheta + vphi * bphi
    velocity_cross_magnetic = (
        vtheta * bphi - vphi * btheta,
        vphi * br - vr * bphi,
        vr * btheta - vtheta * br,
    )
    velocity_cross_electric = (
        vtheta * ephi - vphi * etheta,
        vphi * er - vr * ephi,
        vr * etheta - vtheta * er,
    )
    electric = (er, etheta, ephi)
    magnetic = (br, btheta, bphi)
    frame = (vr, vtheta, vphi)
    electric_boosted = tuple(
        gamma * (field + cross)
        - longitudinal * direction * electric_dot
        for field, cross, direction in zip(
            electric, velocity_cross_magnetic, frame))
    magnetic_boosted = tuple(
        gamma * (field - cross)
        - longitudinal * direction * magnetic_dot
        for field, cross, direction in zip(
            magnetic, velocity_cross_electric, frame))
    if not all(np.all(np.isfinite(value)) for value in
               electric_boosted + magnetic_boosted):
        raise ValueError("boosted electromagnetic field is not finite")
    return electric_boosted, magnetic_boosted


def electromagnetic_work(velocity, electric, magnetic, conduction, charge,
                          heat, r, theta, a=0.5):
    """Split Lorentz-force Killing work into heat and mechanical work.

    Input vectors have shape (3, ...) in the normal-observer orthonormal triad.
    ``conduction`` is the spatial part of j_perp^mu, not J^i - q v^i;
    ``charge`` is the normal-observer charge density. Orthogonality gives
    j_perp^hat0 = v.j_perp and J = j_perp + (q - v.j_perp) v.

    For f^mu = F^{mu nu} J_nu, f^hat0 = E.J and f^hat = q E + J x B.
    The stationary Killing source is -f_t = alpha f^hat0 - beta_hat.f^hat.
    Its heat part is (-u_t) Q and the remainder is -f_perp,t. Integrate
    these sources with sqrt(-g) d^3x dt, not proper spatial volume alone.
    Neither signed mechanical work nor total Killing work must be positive.
    """
    v, e, b, jp = map(np.asarray, (velocity, electric, magnetic, conduction))
    lorentz = 1. / np.sqrt(1. - np.sum(v*v, axis=0))
    jp0 = np.sum(v*jp, axis=0)
    current = jp + (charge-jp0)*v
    force = charge*e + np.cross(current, b, axisa=0, axisb=0, axisc=0)
    power = np.sum(e*current, axis=0)
    metric = ks_metric_terms(r, theta, a=a)
    shift_r = np.sqrt(metric["g_rr"])*metric["beta_r"]
    killing = metric["alpha"]*power - shift_r*force[0]
    minus_u_t = lorentz*(metric["alpha"] - shift_r*v[0])
    heat_killing = minus_u_t*heat
    return dict(killing_work=killing, killing_heat=heat_killing,
                mechanical_work=killing-heat_killing,
                heat_from_force=lorentz*(power-np.sum(v*force, axis=0)))


def killing_energy_density(rho, pressure, vr, vtheta, vphi,
                           er, etheta, ephi, br, btheta, bphi,
                           r, theta, a=0.5, gamma_ad=4.0 / 3.0):
    """Return -T^0_t and rho u^0, to integrate with sqrt(-g) d^3x.

    Vector components are physical normal-observer triad components. For a
    stationary metric, -T^0_t = U - beta_hat.S/alpha, not the Eulerian energy
    U alone. The fluid contribution includes rest mass. No ideal-E closure
    is imposed on the Maxwell contribution.
    """
    metric = ks_metric_terms(r, theta, a=a)
    velocity_sq = vr * vr + vtheta * vtheta + vphi * vphi
    if np.any(velocity_sq >= 1.) or gamma_ad <= 1.:
        raise ValueError("invalid velocity or adiabatic index")
    lorentz = 1. / np.sqrt(1. - velocity_sq)
    fluid_factor = (rho + gamma_ad / (gamma_ad - 1.) * pressure) * lorentz ** 2
    shift_over_lapse = (np.sqrt(metric["g_rr"]) * metric["beta_r"]
                        / metric["alpha"])
    fluid = fluid_factor - pressure - shift_over_lapse * fluid_factor * vr
    em = (0.5 * (er * er + etheta * etheta + ephi * ephi
                 + br * br + btheta * btheta + bphi * bphi)
          - shift_over_lapse * (etheta * bphi - ephi * btheta))
    mass = rho * lorentz / metric["alpha"]
    thermal = (gamma_ad / (gamma_ad-1.) * pressure * lorentz**2
               * (1.-shift_over_lapse*vr) - pressure)
    cold_excess = rho*lorentz**2*(1.-shift_over_lapse*vr) - mass
    return dict(fluid=fluid, em=em, total=fluid + em,
                mass=mass, fluid_thermal=thermal, fluid_cold_excess=cold_excess)


def radial_energy_flux(rho, pressure, vr, vtheta, vphi,
                       er, etheta, ephi, br, btheta, bphi,
                       r, theta, a=0.5, gamma_ad=4.0 / 3.0):
    """Return radial rest-mass and Killing-energy fluxes.

    All velocity and electromagnetic components are measured by the local
    normal observer in the orthonormal triad used by this module. The total
    stress tensor is the sum of a perfect-fluid tensor and the full Maxwell
    tensor, so this relation applies to both ideal-MHD data and independently
    evolved electric fields. The returned energy flux is ``T^r_t``; outward
    positive energy transport is therefore ``-T^r_t``.
    """
    arrays = np.broadcast_arrays(*[
        np.asarray(value, dtype=float) for value in
        (rho, pressure, vr, vtheta, vphi, er, etheta, ephi,
         br, btheta, bphi, r, theta)])
    (rho, pressure, vr, vtheta, vphi, er, etheta, ephi,
     br, btheta, bphi, r, theta) = arrays
    if (not all(np.all(np.isfinite(value)) for value in arrays)
            or np.any(rho <= 0.0) or np.any(pressure < 0.0)
            or not np.isfinite(gamma_ad) or gamma_ad <= 1.0):
        raise ValueError("radial-energy state lies outside its physical domain")
    velocity_sq = vr * vr + vtheta * vtheta + vphi * vphi
    if np.any(velocity_sq < 0.0) or np.any(velocity_sq >= 1.0):
        raise ValueError("radial-energy velocity must be subluminal")

    metric = ks_metric_terms(r, theta, a=a)
    lorentz = 1.0 / np.sqrt(1.0 - velocity_sq)
    rho_h = rho + gamma_ad / (gamma_ad - 1.0) * pressure
    fluid_factor = rho_h * lorentz * lorentz
    electromagnetic_energy = 0.5 * (
        er * er + etheta * etheta + ephi * ephi
        + br * br + btheta * btheta + bphi * bphi)
    poynting_r = etheta * bphi - ephi * btheta
    poynting_phi = er * btheta - etheta * br

    fluid_t00 = fluid_factor - pressure
    fluid_t0r = fluid_factor * vr
    fluid_t0phi = fluid_factor * vphi
    fluid_trr = fluid_factor * vr * vr + pressure
    fluid_tphi_r = fluid_factor * vphi * vr
    t00 = fluid_t00 + electromagnetic_energy
    t0r = fluid_t0r + poynting_r
    t0phi = fluid_t0phi + poynting_phi
    trr = fluid_trr + electromagnetic_energy - er * er - br * br
    tphi_r = fluid_tphi_r - ephi * er - bphi * br

    alpha = metric["alpha"]
    shift_r_hat = np.sqrt(metric["g_rr"]) * metric["beta_r"]
    phi_norm = np.sqrt(_nonnegative_up_to_roundoff(
        "Kerr-Schild azimuthal triad norm",
        metric["g_phph"] - metric["g_rph"] ** 2 / metric["g_rr"],
        np.abs(metric["g_phph"])
        + np.abs(metric["g_rph"] ** 2 / metric["g_rr"])))
    normal_r = -metric["beta_r"] / alpha
    radial_basis_r = 1.0 / np.sqrt(metric["g_rr"])
    azimuthal_basis_r = (
        -metric["g_rph"] / (metric["g_rr"] * phi_norm))

    def transform_energy_flux(local_t00, local_t0r, local_t0phi,
                              local_trr, local_tphi_r):
        flux_hat_0 = -alpha * local_t00 + shift_r_hat * local_t0r
        flux_hat_r = -alpha * local_t0r + shift_r_hat * local_trr
        flux_hat_phi = (
            -alpha * local_t0phi + shift_r_hat * local_tphi_r)
        return (normal_r * flux_hat_0
                + radial_basis_r * flux_hat_r
                + azimuthal_basis_r * flux_hat_phi)

    energy_flux = transform_energy_flux(t00, t0r, t0phi, trr, tphi_r)
    fluid_energy_flux = transform_energy_flux(
        fluid_t00, fluid_t0r, fluid_t0phi, fluid_trr, fluid_tphi_r)
    electromagnetic_energy_flux = energy_flux - fluid_energy_flux
    u_r_contravariant = lorentz * (
        normal_r + radial_basis_r * vr + azimuthal_basis_r * vphi)
    mass_flux = rho * u_r_contravariant
    # The ideal-gas fluid tensor splits exactly into rho u^mu u_nu and
    # thermal enthalpy u^mu u_nu + p delta^mu_nu. Cold excess retains binding
    # and bulk kinetic energy after subtracting the conserved rest-mass flux.
    minus_u_t = lorentz*(alpha-shift_r_hat*vr)
    thermal_flux = gamma_ad/(gamma_ad-1.)*pressure*u_r_contravariant*minus_u_t
    cold_excess_flux = mass_flux*(minus_u_t-1.)
    specific_energy = np.divide(
        -energy_flux, mass_flux,
        out=np.full_like(energy_flux, np.nan), where=mass_flux != 0.0)
    return {
        "mass_flux": mass_flux,
        "energy_flux": energy_flux,
        "outward_energy_flux": -energy_flux,
        "fluid_energy_flux": fluid_energy_flux,
        "outward_fluid_energy_flux": -fluid_energy_flux,
        "outward_thermal_energy_flux": thermal_flux,
        "outward_cold_excess_energy_flux": cold_excess_flux,
        "electromagnetic_energy_flux": electromagnetic_energy_flux,
        "outward_electromagnetic_energy_flux": (
            -electromagnetic_energy_flux),
        "specific_energy": specific_energy,
        "bernoulli_mhd": specific_energy - 1.0,
    }


def summarize_outward_energy_flux(mass_flux, outward_energy_flux, weights):
    """Summarize radial energy per rest-mass flux over one candidate."""
    mass, energy, weights = np.broadcast_arrays(
        np.asarray(mass_flux, dtype=float),
        np.asarray(outward_energy_flux, dtype=float),
        np.asarray(weights, dtype=float))
    if (not all(np.all(np.isfinite(value)) for value in
                (mass, energy, weights))
            or np.any(weights <= 0.0)):
        raise ValueError("outward-flux summary inputs must be finite")
    output = {
        "coordinate_outward_fraction": 0.0,
        "outward_mass_flux_mean": float("nan"),
        "outward_energy_flux_mean": float("nan"),
        "specific_energy_outward": float("nan"),
        "bernoulli_outward": float("nan"),
        "unbound_mass_flux_fraction": float("nan"),
    }
    outward = mass > 0.0
    output["coordinate_outward_fraction"] = float(
        np.sum(weights[outward]) / np.sum(weights))
    if not np.any(outward):
        return output
    selected_weights = weights[outward]
    weighted_mass = mass[outward] * selected_weights
    total_mass = float(np.sum(weighted_mass))
    if total_mass <= 0.0:
        return output
    weighted_energy = energy[outward] * selected_weights
    specific_energy = float(np.sum(weighted_energy) / total_mass)
    output.update(
        outward_mass_flux_mean=float(np.average(
            mass[outward], weights=selected_weights)),
        outward_energy_flux_mean=float(np.average(
            energy[outward], weights=selected_weights)),
        specific_energy_outward=specific_energy,
        bernoulli_outward=specific_energy - 1.0,
        unbound_mass_flux_fraction=float(np.sum(
            weighted_mass[energy[outward] > mass[outward]]) / total_mass),
    )
    return output


def bsq_physical(vel1, vel2, vel3, Bcc1, Bcc2, Bcc3, r, theta, a=0.5,
                 Ecc1=None, Ecc2=None, Ecc3=None):
    """Comoving magnetic energy density b^2 = b^mu b_mu (fluid frame).

    Athena++ stores ``Bcc^i = B_normal^i / alpha`` and, on the covariant path,
    ``Ecc^i = E_normal^i / alpha``.  If all three electric components are
    supplied, this routine evaluates the general electromagnetic identity

        b^2 = (alpha W)^2 [ |B - v x E|^2 - (B . v)^2 ] .

    If no electric component is supplied, the function preserves the classic
    Athena++/stiff-limit ideal-MHD identity

        b^2 = ( B^2 + (B . v)^2 ) / W^2 ... (normal-frame form)

    Here B^2 = g_ij B^i B^j and B.v = g_ij B^i uu^j (with uu the boosted vel).
    The no-E fallback is therefore backward compatible but must not be used for
    a non-ideal full-E snapshot.
    """
    m = ks_metric_terms(r, theta, a=a)
    B1 = np.asarray(Bcc1, dtype=float)
    B2 = np.asarray(Bcc2, dtype=float)
    B3 = np.asarray(Bcc3, dtype=float)
    uu1 = np.asarray(vel1, dtype=float)
    uu2 = np.asarray(vel2, dtype=float)
    uu3 = np.asarray(vel3, dtype=float)
    if not all(np.all(np.isfinite(value)) for value in (B1, B2, B3)):
        raise ValueError("Athena magnetic field contains a non-finite value")
    _, W, _ = physical_velocity(vel1, vel2, vel3, r, theta, a=a)

    Bsq_scaled = (
        m['g_rr'] * B1 * B1 + m['g_thth'] * B2 * B2
        + m['g_phph'] * B3 * B3
        + 2.0 * m['g_rph'] * B1 * B3)
    Bdotu_scaled = (
        m['g_rr'] * B1 * uu1 + m['g_thth'] * B2 * uu2
        + m['g_phph'] * B3 * uu3
        + m['g_rph'] * (B1 * uu3 + B3 * uu1))
    alpha_sq = m['alpha'] * m['alpha']
    Bsq = alpha_sq * Bsq_scaled
    Bsq = _nonnegative_up_to_roundoff(
        "Eulerian magnetic norm", Bsq,
        alpha_sq * (np.abs(m['g_rr'] * B1 * B1)
                    + np.abs(m['g_thth'] * B2 * B2)
                    + np.abs(m['g_phph'] * B3 * B3)
                    + np.abs(2.0 * m['g_rph'] * B1 * B3)))
    electric = (Ecc1, Ecc2, Ecc3)
    if any(component is not None for component in electric):
        if not all(component is not None for component in electric):
            raise ValueError("full-E magnetic invariant requires Ecc1, Ecc2, and Ecc3")
        E1, E2, E3 = (np.asarray(component, dtype=float) for component in electric)
        if not all(np.all(np.isfinite(value)) for value in (E1, E2, E3)):
            raise ValueError("Athena electric field contains a non-finite value")

        v1 = uu1 / W
        v2 = uu2 / W
        v3 = uu3 / W
        v1_cov = m['g_rr'] * v1 + m['g_rph'] * v3
        v2_cov = m['g_thth'] * v2
        v3_cov = m['g_rph'] * v1 + m['g_phph'] * v3
        e1_cov = m['g_rr'] * E1 + m['g_rph'] * E3
        e2_cov = m['g_thth'] * E2
        e3_cov = m['g_rph'] * E1 + m['g_phph'] * E3
        sqrt_gamma = m['sqrt_gamma']
        vx_e1 = (v2_cov * e3_cov - v3_cov * e2_cov) / sqrt_gamma
        vx_e2 = (v3_cov * e1_cov - v1_cov * e3_cov) / sqrt_gamma
        vx_e3 = (v1_cov * e2_cov - v2_cov * e1_cov) / sqrt_gamma
        m1 = B1 - vx_e1
        m2 = B2 - vx_e2
        m3 = B3 - vx_e3
        m_sq_terms = (m['g_rr'] * m1 * m1,
                      m['g_thth'] * m2 * m2,
                      m['g_phph'] * m3 * m3,
                      2.0 * m['g_rph'] * m1 * m3)
        m_sq = sum(m_sq_terms)
        b_dot_v = ((m['g_rr'] * B1 + m['g_rph'] * B3) * v1
                   + m['g_thth'] * B2 * v2
                   + (m['g_rph'] * B1 + m['g_phph'] * B3) * v3)
        bsq_scale = alpha_sq * W * W * (
            sum(np.abs(term) for term in m_sq_terms) + b_dot_v * b_dot_v)
        bsq = alpha_sq * W * W * (m_sq - b_dot_v * b_dot_v)
    else:
        bsq = alpha_sq * (Bsq_scaled + Bdotu_scaled * Bdotu_scaled) / (W * W)
        bsq_scale = (alpha_sq
                     * (np.abs(Bsq_scaled) + Bdotu_scaled * Bdotu_scaled)
                     / (W * W))
    bsq = _nonnegative_up_to_roundoff("comoving magnetic norm", bsq, bsq_scale)
    return bsq, Bsq, W


def alfven_speed(bsq, rho, press, gamma_ad=4.0 / 3.0):
    """Relativistic Alfven speed v_A = sqrt(b^2 / (rho h + b^2)).

    h = 1 + gamma/(gamma-1) * p/rho is the specific enthalpy.  Returns v_A < 1.
    """
    bsq = _nonnegative_up_to_roundoff("comoving magnetic norm", bsq)
    rho = np.asarray(rho, dtype=float)
    press = np.asarray(press, dtype=float)
    if (not np.all(np.isfinite(rho)) or not np.all(np.isfinite(press))
            or np.any(rho <= 0.0) or np.any(press < 0.0)):
        raise ValueError("Alfven speed requires finite rho>0 and pressure>=0")
    if not np.isfinite(gamma_ad) or gamma_ad <= 1.0:
        raise ValueError("Alfven speed requires a finite gamma_ad > 1")
    h = 1.0 + gamma_ad / (gamma_ad - 1.0) * press / rho
    denom = rho * h + bsq
    if not np.all(np.isfinite(denom)) or np.any(denom <= 0.0):
        raise ValueError("invalid relativistic Alfven denominator")
    ratio = bsq / denom
    if np.any(ratio < 0.0) or np.any(ratio >= 1.0):
        raise ValueError("relativistic Alfven speed is outside [0,1)")
    vA = np.sqrt(ratio)
    return vA
