"""Orbital mechanics and 3D circular orbit propagation (ECI frame).

Physical model:
- Two-body Keplerian circular orbits around Earth (eccentricity e = 0).
- Earth gravitational parameter: MU = 398600.4418 km^3/s^2.
- Earth mean radius: R_E = 6371.0 km.
- J2 nodal precession, atmospheric drag, and SRP are neglected over the short
  mission window (documented in methodology).
"""

from __future__ import annotations

from dataclasses import dataclass
import numpy as np

# Earth physical constants
MU: float = 398600.4418  # km^3 / s^2
R_E: float = 6371.0      # km


@dataclass(frozen=True)
class OrbitTarget:
    """Represents the chaser depot or a space-debris target on a circular orbit.

    Attributes:
        id: Integer index (0 = chaser depot, 1..n = debris targets).
        name: Human-readable label for plots and tables.
        altitude_km: Altitude above Earth's mean surface (km).
        inc_deg: Orbital inclination i (degrees).
        raan_deg: Right Ascension of the Ascending Node Omega (degrees).
        phase_deg: Initial argument of latitude u0 = omega + nu (degrees).
    """

    id: int
    name: str
    altitude_km: float
    inc_deg: float
    raan_deg: float
    phase_deg: float = 0.0

    @property
    def radius_km(self) -> float:
        """Orbital radius r = R_E + h (km)."""
        return R_E + self.altitude_km

    @property
    def speed_km_s(self) -> float:
        """Circular orbital speed v_c = sqrt(MU / r) (km/s)."""
        return float(np.sqrt(MU / self.radius_km))

    @property
    def period_s(self) -> float:
        """Orbital period T = 2*pi*sqrt(r^3 / MU) (s)."""
        return float(2.0 * np.pi * np.sqrt(self.radius_km ** 3 / MU))

    @property
    def mean_motion_rad_s(self) -> float:
        """Mean angular rate n = sqrt(MU / r^3) (rad/s)."""
        return float(np.sqrt(MU / self.radius_km ** 3))


# Realistic LEO / Sun-Synchronous Orbit (SSO) test set from ADR_QUBO.md.
# Node 0 is the chaser depot; nodes 1..5 are debris targets.
DEFAULT_CATALOG: list[OrbitTarget] = [
    OrbitTarget(0, "Chaser Depot",     780.0, 98.5, 120.0, phase_deg=0.0),
    OrbitTarget(1, "Rocket Body A",    845.0, 98.7, 121.5, phase_deg=55.0),
    OrbitTarget(2, "Defunct Sat B",    790.0, 98.4, 128.0, phase_deg=120.0),
    OrbitTarget(3, "Rocket Body C",    715.0, 98.2, 119.0, phase_deg=185.0),
    OrbitTarget(4, "Defunct Sat D",    820.0, 99.1, 125.0, phase_deg=250.0),
    OrbitTarget(5, "Fragment E",       750.0, 98.0, 122.0, phase_deg=310.0),
]


def get_catalog(n_debris: int | None = None) -> list[OrbitTarget]:
    """Return the depot + first `n_debris` targets from DEFAULT_CATALOG.

    If `n_debris` is None, returns all 6 objects (depot + 5 debris).
    """
    if n_debris is None:
        return list(DEFAULT_CATALOG)
    if not (1 <= n_debris <= len(DEFAULT_CATALOG) - 1):
        raise ValueError(f"n_debris must be between 1 and {len(DEFAULT_CATALOG) - 1}")
    return list(DEFAULT_CATALOG[: n_debris + 1])


def generate_random_catalog(
    n_debris: int,
    seed: int = 42,
    alt_range: tuple[float, float] = (700.0, 900.0),
    inc_range: tuple[float, float] = (97.5, 99.5),
    raan_range: tuple[float, float] = (115.0, 135.0),
) -> list[OrbitTarget]:
    """Generate a random LEO/SSO catalog of 1 depot + `n_debris` targets."""
    rng = np.random.default_rng(seed)
    targets = [
        OrbitTarget(
            id=0,
            name="Depot",
            altitude_km=float(rng.uniform(*alt_range)),
            inc_deg=float(rng.uniform(*inc_range)),
            raan_deg=float(rng.uniform(*raan_range)),
            phase_deg=float(rng.uniform(0.0, 360.0)),
        )
    ]
    for k in range(1, n_debris + 1):
        targets.append(
            OrbitTarget(
                id=k,
                name=f"Debris {k}",
                altitude_km=float(rng.uniform(*alt_range)),
                inc_deg=float(rng.uniform(*inc_range)),
                raan_deg=float(rng.uniform(*raan_range)),
                phase_deg=float(rng.uniform(0.0, 360.0)),
            )
        )
    return targets


def coe_to_eci(
    altitude_km: float,
    inc_deg: float,
    raan_deg: float,
    arg_lat_rad: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Convert circular orbital elements to ECI position (km) and velocity (km/s).

    For a circular orbit, the position in the orbital plane is:
        r_orb = r * [cos(u), sin(u), 0]
        v_orb = v_c * [-sin(u), cos(u), 0]
    where u is the argument of latitude (rad).

    Rotating from the orbital frame to ECI by inclination i and RAAN Omega:
        x = r * (cos(O)*cos(u) - sin(O)*sin(u)*cos(i))
        y = r * (sin(O)*cos(u) + cos(O)*sin(u)*cos(i))
        z = r * (sin(u)*sin(i))
    """
    r = R_E + altitude_km
    v_c = np.sqrt(MU / r)

    inc = np.radians(inc_deg)
    raan = np.radians(raan_deg)

    cos_o, sin_o = np.cos(raan), np.sin(raan)
    cos_i, sin_i = np.cos(inc), np.sin(inc)
    cos_u, sin_u = np.cos(arg_lat_rad), np.sin(arg_lat_rad)

    # Unit radial (r_hat) and along-track (t_hat) vectors in ECI
    r_hat = np.array([
        cos_o * cos_u - sin_o * sin_u * cos_i,
        sin_o * cos_u + cos_o * sin_u * cos_i,
        sin_u * sin_i,
    ])
    t_hat = np.array([
        -cos_o * sin_u - sin_o * cos_u * cos_i,
        -sin_o * sin_u + cos_o * cos_u * cos_i,
        cos_u * sin_i,
    ])

    return r * r_hat, v_c * t_hat


def propagate_circular_orbit(
    target: OrbitTarget,
    times_s: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Propagate a target's circular orbit over an array of times (seconds).

    Returns:
        positions: (N, 3) array of ECI positions in km.
        velocities: (N, 3) array of ECI velocities in km/s.
    """
    times_s = np.asarray(times_s, dtype=float)
    u0 = np.radians(target.phase_deg)
    n = target.mean_motion_rad_s
    u = u0 + n * times_s

    positions = np.empty((len(times_s), 3), dtype=float)
    velocities = np.empty((len(times_s), 3), dtype=float)
    for idx, u_val in enumerate(u):
        positions[idx], velocities[idx] = coe_to_eci(
            target.altitude_km, target.inc_deg, target.raan_deg, float(u_val)
        )
    return positions, velocities
