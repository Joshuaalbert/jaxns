import dataclasses
from typing import NamedTuple

import jax
import numpy as np
from jax import numpy as jnp
from jax import vmap
from jax._src.scipy.special import gammaln

from jaxns.mixed_precision import mp_policy
from jaxns.optional import import_matplotlib
from jaxns.pytree import PureDataclassPytree
from jaxns.sampling.gmm import GaussianMixture
from jaxns.types import BoolArray, FloatArray, IntArray, UType


class EllipsoidParams(NamedTuple):
    mu: FloatArray  # [K, D] Ellipsoids centres
    radii: FloatArray  # [K, D] Ellsipoids radii
    rotation: FloatArray  # [K, D, D] Ellipsoids rotation matrices


@dataclasses.dataclass(slots=True, frozen=True)
class SamplerData(PureDataclassPytree):
    """Legacy pickle schema for reading v3 states saved with fitted GMM directions."""

    mixture: GaussianMixture
    centres: FloatArray  # [K, D]
    radii: FloatArray  # [K, D]
    rotations: FloatArray  # [K, D, D]
    log_volumes: FloatArray  # [K] covariance ellipsoid volumes at radius one
    log_L_at_mean: FloatArray  # [K] fitted component likelihood at its mean
    valid: BoolArray  # [K]
    enabled: BoolArray  # [] whether fitted directions may be selected
    iso_prob: FloatArray  # [] independent isotropic safety probability
    num_samples: IntArray  # [] samples used by the last successful update
    num_updates: IntArray  # [] successful updates
    num_directions: IntArray  # [] directions used by completed chains
    num_isotropic: IntArray  # [] used isotropic directions


SamplerData.register_pytree()


def log_ellipsoid_volume(radii):
    D = radii.shape[0]
    return mp_policy.cast_to_measure(
        jnp.log(2.) - jnp.log(D) + 0.5 * D * jnp.log(jnp.pi) - gammaln(0.5 * D) + jnp.sum(jnp.log(radii)))


def bounding_ellipsoid(points: UType, mask: FloatArray) -> tuple[FloatArray, FloatArray]:
    """
    Use empirical mean and covariance as approximation to bounding ellipse.

    Args:
        points: [N, D] points to fit ellipsoids to
        mask: [N] mask of which points to consider

    Returns:
        mu, cov
    """
    mu = jnp.average(points, weights=mask, axis=0)
    dx = points - mu
    cov = jnp.average(dx[:, :, None] * dx[:, None, :], weights=mask, axis=0)
    return mp_policy.cast_to_measure(mu), mp_policy.cast_to_measure(cov)


def covariance_to_rotational(cov: jax.Array) -> tuple[jax.Array, jax.Array]:
    """
    (x - mu)^T inv(cov) (x - mu) = (x - mu)^T J @ J.T (x - mu)

    where J.T is composed of un-rotation and un-scaling:

    J.T = diag(1/radii) @ rotation.T <==> J = rotation @ diag(1/radii)

    Now since, cov = U @ diag(s) @ V.H we have

    J @ J.T = inv(U @ diag(s) @ V.H) = V @ diag(1/s) @ U.H

    ==> J.T = diag(1/sqrt(s)) @ U.H
    ==> radii = sqrt(s), rotation = U

    Args:
        cov:

    Returns:
        radii, rotation
    """
    u, s, _ = jnp.linalg.svd(cov)
    radii_min = jnp.finfo(s.dtype).eps
    radii = jnp.maximum(jnp.sqrt(s), radii_min)
    rotation = u
    return radii, rotation


def ellipsoid_params(points: UType, mask: FloatArray) -> EllipsoidParams:
    """
    If the ellipsoid is defined by

    (x - mu)^T C (x - mu) = 1

    where C = L @ L.T and L = diag(1/radii) @ rotation.T

    then this returns the mu, radius and rotation matrices of the ellipsoid.

    Args:
        points: [N, D] points to fit ellipsoids to
        mask: [N] mask of which points to consider

    Returns:
        mu [D], radii [D] rotation [D,D]
    """
    # get ellipsoid mean and covariance
    mu, Sigma = bounding_ellipsoid(points=points, mask=mask)
    radii, rotation = covariance_to_rotational(Sigma)

    # Compute scale factor for radii to enclose all points.
    # for all i (points[i] - mu) @ inv(Sigma) / scale**2 @ (points[i] - mu) <= 1
    # for all i (points[i] - mu) @ (L @ L.T) @ (points[i] - mu) <= scale**2
    rho = vmap(lambda x: maha_ellipsoid(x=x, mu=mu, radii=radii, rotation=rotation))(points)

    rho_max = jnp.max(jnp.where(mask, rho, jnp.zeros((), rho.dtype)))
    radii *= jnp.sqrt(rho_max)

    return EllipsoidParams(mu=mu, radii=radii, rotation=rotation)


def ellipsoid_to_circle(point: FloatArray, mu: FloatArray, radii: FloatArray, rotation: FloatArray) -> FloatArray:
    """
    Apply a linear map that would turn an ellipsoid into a sphere.
    Args:
        point: [D] point to transform
        mu: [D] center of ellipse
        radii: [D] radii of ellipse
        rotation: [D,D] rotation matrix of ellipse

    Returns:
        a transformed point of shape [D]
    """
    return jnp.diag(jnp.reciprocal(radii)) @ rotation.T @ (point - mu)


def circle_to_ellipsoid(point: FloatArray, mu: FloatArray, radii: FloatArray, rotation: FloatArray) -> FloatArray:
    """
    Apple a linear map that would turn a sphere into an ellipsoid

    Args:
        point: [D] point to transform
        mu: [D] center of ellipse
        radii: [D] radii of ellipse
        rotation: [D,D] rotation matrix of ellipse

    Returns:
        a transformed point of shape [D]
    """
    return mu + (rotation @ jnp.diag(radii) @ point)


def maha_ellipsoid(x: FloatArray, mu: FloatArray, radii: FloatArray, rotation: FloatArray) -> FloatArray:
    """
    Compute the Mahalanobis distance.

    Args:
        x: point [D]
        mu: center of ellipse [D]
        radii: radii of ellipse [D]
        rotation: rotation matrix [D, D]

    Returns:
        The Mahalanobis distance of `x` to `mu`.
    """
    u_circ = ellipsoid_to_circle(x, mu, radii, rotation)
    return u_circ @ u_circ


def point_in_ellipsoid(x: FloatArray, mu: FloatArray, radii: FloatArray, rotation: FloatArray) -> BoolArray:
    """
    Determine if a given point is inside a closed ellipse.

    Args:
        x: point [D]
        mu: center of ellipse [D]
        radii: radii of ellipse [D]
        rotation: rotation matrix [D, D]

    Returns:
        True iff x is inside the closed ellipse
    """
    # maha can be slightly bigger than 1, e.g.  maha=1.0000000000000004
    # jax.debug.print("maha={maha}",maha=maha_ellipsoid(x, mu, radii, rotation))
    return jnp.less_equal(maha_ellipsoid(x, mu, radii, rotation), jnp.asarray(1. + 1e-10, x.dtype))


def plot_ellipses(params: EllipsoidParams, show: bool = True):
    """
    Plots ellipses.

    Args:
        params: ellipsoid parameters to plot
        show: whether to show figure
    """
    plt = import_matplotlib()
    theta = jnp.linspace(0., 2 * jnp.pi, 100)
    circle = jnp.stack([jnp.cos(theta), jnp.sin(theta)], axis=1)
    for mu, radii, rotation in zip(params.mu, params.radii, params.rotation):
        ellipse = vmap(
            circle_to_ellipsoid,
            in_axes=(0, None, None, None),
        )(circle, mu, radii, rotation)
        plt.plot(ellipse[:, 0], ellipse[:, 1], c=np.random.uniform(size=3))
    if show:
        plt.show()
