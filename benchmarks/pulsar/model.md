# A local model for a pulsar triple

[Run the experiment](README.md) · [Measured results](results.md)

The synthetic source contains a 1.4 solar mass neutron star, a 0.6 solar mass
white dwarf and a spinning 10,000 solar mass black hole. A radio beam sweeps
the line of sight once per pulsar rotation. The observations summarize those
sweeps in three radio bands. The 29-dimensional inference assumes that an
earlier observation has already localized the system.

## Parameters and units

[system.py](system.py) specifies every injected value, prior width, observing
epoch and noise scale. Preparation writes the exact values in sampling units
to the companion priors CSV. All 29 discovery errors are independent Gaussian
variables in the following coordinates.

| Count | Coordinates |
| ---: | --- |
| 3 | Redshifted masses of the neutron star, white dwarf and black hole |
| 6 | Inner redshifted period, eccentricity, inclination, relative node, argument of periapsis and mean anomaly |
| 5 | Outer redshifted period, eccentricity, inclination, argument of periapsis and mean anomaly |
| 3 | Cartesian components of the dimensionless black-hole spin |
| 3 | Redshifted pulsar frequency, spin tilt and azimuth |
| 3 | Log white dwarf rotation period in source seconds, spin tilt and azimuth |
| 4 | Initial pulse phase, redshifted frequency derivative, magnetic inclination and log beam width in degrees |
| 2 | Redshift and dispersion measure |

The outer ascending node fixes the sky reference axis. Tilts are measured from
the sightline. Angles in the prior are in degrees. With $a=1+z$ we use
$m_z=am$, $P_z=aP$, $\nu_z=\nu/a$ and $\dot\nu_z=\dot\nu/a^2$. The external
redshift measurement is $0.0100\pm0.0001$. The uncertainty in redshift transfers
directly into source masses. The viewer converts draws into source units.

The prior means are perturbed from the injection using seed 3157, except for
the redshift centered on the external measurement. Gaussian tails are unbounded.
The scales make unphysical regions negligible here. Broadening this problem
to a discovery search would require physical bounds, additional count modes
and a new validation of the timing approximation.

## Three moving bodies

We initialize two Kepler orbits in Jacobi coordinates, the stellar separation
and the position of the binary centre relative to the black hole.
[integrate.py](integrate.py) converts them to barycentric positions and canonical
momenta with Newtonian initial velocities. The initial periods label these states.
The relativistic orbits can have different periods.

[reference.py](reference.py) gives the Hamiltonian $H$ in geometric units
$G=c=1$. It includes Newtonian gravity, the first post-Newtonian correction
and leading spin–orbit coupling. For each body $i$ we evolve

$$
\dot{\mathbf x}_i = \partial_{\mathbf p_i}H,\qquad
\dot{\mathbf p}_i = -\partial_{\mathbf x_i}H,\qquad
\dot{\mathbf S}_i = (\partial_{\mathbf S_i}H)\times\mathbf S_i.
$$

All three spins precess and the black hole recoils. The first post-Newtonian
term contains the square of the summed companion potential,
$U_i=\sum_{j\ne i}m_j/r_{ij}$, including products between the two companions.
For the orbital and spin conventions see [Lousto and Nakano](https://arxiv.org/abs/0710.5542),
[Galaviz](https://arxiv.org/abs/1108.4485) and
[Hartung and Steinhoff](https://arxiv.org/abs/1011.1179).

The numerical implementation uses seconds and light-seconds. It adopts
$c=299792458$ m/s, $G=6.67430\times10^{-11}$ in SI units and
$GM_\odot=1.3271244\times10^{20}$ m³/s². The assumed neutron star moment of
inertia is $1.3\times10^{38}$ kg m². The white dwarf has radius
$8.7\times10^6$ m and inertia $0.2mR^2$. Stellar angular momentum is
$2\pi I/P$. The black-hole magnitude is $\chi Gm^2/c$. Spin-down affects the
pulse clock only. Geometric spin angular momenta scale as $a^2$.

[force.cpp](force.cpp) evaluates the analytical derivatives and integrates
forward and backward from the initial epoch with the 12-stage eighth-order
DOP853 formula. Each interval is subdivided to bound the step size. The
[unit test](../../cicd/tests/test_pulsar_benchmark.py) compares the forces
with automatic differentiation of the Hamiltonian. This weak-field example
omits higher post-Newtonian orders, radiation reaction, spin–spin coupling,
finite-size effects and gravitational lensing.

## How an orbit predicts a measurement

The receiver is inertial along the positive $z$ axis, with no Solar System
potential or motion. The clock accumulates
$d\tau/dt=1-v^2/2-U_{\rm NS}$, with the star's self-gravity absorbed into its
clock parameters. A reference meridian precesses with its spin. Aberration
changes the line of sight in the star's rest frame. Its longitude relative to
that meridian gives the rotation phase of closest approach, in turns. Its
polar angle $\beta$ and the magnetic tilt $\alpha$ determine the Gaussian beam
peak $\exp[-(\beta-\alpha)^2/(2\sigma^2)]$ and approximate width
$\sigma/\sqrt{\sin\alpha\sin\beta}$.

The geometric delay and each companion's monopole Shapiro delay are measured
relative to time zero. [timing.py](timing.py) takes one Newton step in emission
time to match the fixed arrival schedule. Across this small correction it
uses unit clock slope and the line-of-sight speed for the delay derivative.
We subtract a nominal ephemeris at $F=100/1.01$ Hz before comparing phases to
keep the small timing differences in float64.

Plasma introduces a frequency-dependent delay. The residual after correcting
for a nominal dispersion measure of 100 pc cm⁻³ is
$4.148808\times10^{-3}(\mathrm{DM}-100)/f^2$ seconds for $f$ in GHz.
Multiplying by $F$ gives the phase shift in turns. The bands help distinguish
this shift from an achromatic clock error. See
[Pennucci, Demorest and Ransom](https://arxiv.org/abs/1402.1672) for wideband
timing. Here the dispersion measure stays constant.

## Likelihood and validation

Campaigns A and B have 24 visits each over about two weeks, centred 120 source
days apart. Each visit gives three phases at 0.8, 1.4 and 2.0 GHz, a normalized
peak and a width. The independent Gaussian errors are 0.03 turns per phase,
0.018 in peak and 0.006 radians in width. We assume pulses have already been
detected and timed. We omit raw voltage data, selection effects and correlated
noise. Campaign C contains nine withheld visits around day 207.

Each fitted campaign has internally connected phases. A has a reference
pulse. B has one unknown integer offset shared by all its 72 phases.
For phase residuals $r$ and normalized Gaussian densities $g_s$,
[model.py](model.py) computes the phase factor

$$
\prod_{i\in A,f}g_{0.03}(r_{if})
\sum_{k\in\mathbb Z}\prod_{i\in B,f}g_{0.03}(r_{if}-k).
$$

Only the nearest integer to the mean B residual and two neighbours on each
side contribute numerically at this noise level. The likelihood multiplies
this factor by the peak and width densities for both campaigns. It never
receives the injected count or the third campaign.

[prepare.py](prepare.py) simulates the injection with steps up to 62 s. It
fits a sparse quadratic response in standardized prior coordinates with
steps up to 104 s. It retains diagonal terms, interactions among masses,
orbital elements and black-hole spin, and selected stellar spin interactions.
The response predicts clock offset, propagation delay, longitude, viewing
angle and radial speed. An orthogonal rotation from the local prediction
Jacobian aligns the sampler axes with the response while preserving the joint
standard normal prior.

[check.py](check.py) fits Gaussian proposals to the prior and measurement
residuals for 21 nearby counts. Scrambled Sobol draws integrate the nonlinear
likelihood with the prior-to-proposal density ratio at the leading count,
its neighbours and any other competitive counts. A separate direct check
integrates the leading branch. A single proposal per count can miss a second
mode and the count search is finite.

[analyse.py](analyse.py) systematically resamples classic posterior weights,
reintegrates those systems and weights them by the direct likelihood divided
by the response likelihood. The log of the mean ratio corrects log evidence.
For normalized weights $w_i$, $1/\sum_i w_i^2$ measures weight concentration.
It cannot detect missing modes or correct poor mixing. The forecast uses
circular mean phase residuals and includes receiver noise in predictive
intervals. The direct check tests the response approximation within the
same physical and observational assumptions.
