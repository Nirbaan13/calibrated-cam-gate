"""Physical constants and default orbital/regime parameters (SI units: m, s, kg)."""

from __future__ import annotations

import numpy as np

# Earth WGS-84 / EGM96 constants (SI)
MU_EARTH: float = 3.986004418e14       # m^3 / s^2
R_EARTH: float = 6_378_137.0           # m (equatorial radius)
OMEGA_EARTH: float = 7.2921150e-5      # rad / s

# Geopotential zonal & leading tesseral harmonics (EGM96)
J2: float = 1.08262668e-3
J3: float = -2.53265648e-6
J4: float = -1.61962159e-6
C22: float = 1.57453604e-6
S22: float = -9.03868073e-7

# Solar radiation pressure at 1 AU
P_SUN_1AU: float = 4.56e-6             # N / m^2

# Piecewise exponential atmosphere table (Vallado Table 8-4, 200-1000 km)
# Columns: base altitude h0 [m], base density rho0 [kg/m^3], scale height H [m]
ATMO_H0 = np.array(
    [200e3, 250e3, 300e3, 350e3, 400e3, 450e3, 500e3, 550e3, 600e3, 650e3, 700e3, 750e3, 800e3, 850e3, 900e3, 950e3, 1000e3],
    dtype=np.float64,
)
ATMO_RHO0 = np.array(
    [2.789e-10, 7.248e-11, 2.418e-11, 9.518e-12, 3.725e-12, 1.585e-12, 6.967e-13, 3.226e-13,
     1.454e-13, 6.720e-14, 3.614e-14, 2.020e-14, 1.170e-14, 7.240e-15, 5.245e-15, 3.890e-15, 3.019e-15],
    dtype=np.float64,
)
ATMO_H_SCALE = np.array(
    [37.105e3, 45.546e3, 53.628e3, 53.298e3, 58.515e3, 60.828e3, 63.822e3, 67.500e3,
     71.835e3, 78.000e3, 88.667e3, 105.000e3, 124.64e3, 150.00e3, 181.05e3, 220.00e3, 268.00e3],
    dtype=np.float64,
)

# Default spacecraft physical parameters (LEO satellite)
DEFAULT_CD: float = 2.2
DEFAULT_AREA_TO_MASS: float = 0.01     # m^2 / kg (e.g. 1 m^2, 100 kg)
DEFAULT_CR: float = 1.3                # SRP reflectivity coefficient
DEFAULT_HBR: float = 20.0              # m (combined hard-body radius)
