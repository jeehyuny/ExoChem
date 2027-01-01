"""Sulfuric acid droplets: composition, saturation vapor pressure, gas-particle exchange and settling.

A droplet takes up or gives off water until it balances the water vapor around it (water activity of the droplet =
relative humidity over liquid water).  That fixes its acid concentration, and the concentration fixes how much H2SO4
evaporates from it: warm, dry air gives concentrated acid that releases far more gas than 75 wt% acid.

Sources:

* Activities of H2SO4 and H2O in the solution, 200 to 350 K: Table 7 of Zeleznik (1991), J. Phys. Chem. Ref. Data
  20, 1157, doi:10.1063/1.555899, copied by eye from the scanned pages and checked with the Gibbs-Duhem relation.
  Linear in 1/T between the four temperatures, held constant outside them.
* Vapor pressure of pure H2SO4: Ayers et al. (1980) as corrected by Kulmala & Laaksonen (1990), doi:10.1063/1.459519, eq. 7.
* Vapor pressure of liquid water: Murphy & Koop (2005), doi:10.1256/qj.04.94, eq. 10, below 332 K.
* Mass accommodation coefficient of H2SO4 0.65: Poeschl et al. (1998), doi:10.1021/jp982809s.

Assumed, not measured here: the droplet radius (a setting), the number of seed particles, the droplet density, and the
diffusion coefficient of H2SO4 and the viscosity of the gas (both taken for air).  The curvature (Kelvin) effect is
neglected.
"""
from __future__ import annotations

import numpy as np

from ..constants import KBOLTZMANN

# Particles present before any acid condenses [cm-3].  Campbell & Deshler (2014,
# doi:10.1002/2013JD019710): 30 years of balloon profiles give mid-stratosphere
# condensation nuclei (radius > 0.003-0.01 um) that are "relatively constant with
# altitude if CN layers are excluded", with a background of 1-10 cm-3 over Laramie
# (41 N) and 10-20 cm-3 over McMurdo (78 S); 5 is mid-range for mid-latitudes.  Outside
# the layers more than half have a nonvolatile core (about 0.57 at McMurdo and 0.74 at
# Laramie, 20-24 km), which is what can be there before acid condenses.  From 1 to 10
# changes the H2SO4 gas below ~30 km by up to a few times, and hardly at all above
# 34 km.  It is an Earth value: there is no measurement for other planets.
SEED_NUMBER = 5.0
# Droplet density [kg m-3].  An assumed round value for 75-90 wt% acid in cold air;
# measurements up to 75 wt% at 220-300 K are in Myhre et al. (1998,
# doi:10.1021/je980013g).  1600 to 1850 changes the H2SO4 gas by about 15% or less.
DENSITY = 1800.0
# Fraction of H2SO4 collisions that stick.  Laboratory best fit at 303 K, lower limit
# 0.43, at most 1 (Poschl et al. 1998, doi:10.1021/jp982809s).  Over 0.43-1 the gas
# changes by up to ~2.3 times below 30 km, and hardly at all above 34 km.
ACCOMMODATION = 0.65 # Mass Accommodation Coefficient from Poschl et al. 1998, doi:10.1021/jp982809s
M_ACID, M_WATER = 98.079, 18.015     # g mol-1
_NA = 6.02214076e23
# A layer counts as raining when its water is within 1% of saturation (the condensation sink holds a saturated
# layer at or just above saturation).
RAIN_SATURATION = 0.99


def _a(text):
    return np.array(text.split(), float)


# -mu/RT of H2SO4 for mole fractions 0.02 to 1.00, and of H2O for 0.02 to 0.98, at T [K]
X = np.round(np.arange(0.02, 1.001, 0.02), 2)
_MU_ACID = {
    200.0: _a("""41.8587 39.5439 37.0405 34.5150 32.0860 29.8037 27.6821 25.7174 23.8979 22.2093
        20.6367 19.1669 17.7882 16.4912 15.2684 14.1140 13.0240 11.9957 11.0274 10.1182
        9.2678 8.4762 7.7435 7.0697 6.4547 5.8978 5.3979 4.9535 4.5621 4.2210
        3.9265 3.6743 3.4596 3.2771 3.1210 2.9852 2.8637 2.7505 2.6399 2.5271
        2.4081 2.2805 2.1438 1.9998 1.8530 1.7117 1.5872 1.4942 1.4457 1.4243"""),
    250.0: _a("""32.9346 30.4925 28.2674 26.1953 24.2733 22.4945 20.8473 19.3183 17.8945 16.5640
        15.3162 14.1423 13.0354 11.9896 11.0006 10.0652 9.1810 8.3466 7.5609 6.8234
        6.1338 5.4919 4.8975 4.3505 3.8505 3.3968 2.9887 2.6247 2.3034 2.0227
        1.7802 1.5733 1.3986 1.2529 1.1324 1.0331 .9510 .8820 .8223 .7680
        .7159 .6634 .6085 .5506 .4903 .4297 .3728 .3252 .2921 .2666"""),
    298.15: _a("""26.9503 24.6971 22.8056 21.1057 19.5520 18.1207 16.7947 15.5605 14.4070 13.3252
        12.3075 11.3480 10.4419 9.5854 8.7757 8.0106 7.2885 6.6082 5.9690 5.3700
        4.8110 4.2915 3.8109 3.3689 2.9648 2.5979 2.2671 1.9712 1.7090 1.4786
        1.2782 1.1056 .9585 .8344 .7305 .6439 .5718 .5112 .4591 .4130
        .3701 .3286 .2866 .2431 .1980 .1520 .1068 .0655 .0309 .0000"""),
    350.0: _a("""22.6005 20.5641 18.8995 17.4401 16.1355 14.9564 13.8816 12.8938 11.9794 11.1271
        10.3279 9.5748 8.8622 8.1860 7.5431 6.9315 6.3498 5.7971 5.2731 4.7778
        4.3113 3.8740 3.4661 3.0879 2.7396 2.4212 2.1325 1.8731 1.6423 1.4391
        1.2624 1.1105 .9818 .8741 .7853 .7127 .6540 .6063 .5669 .5333
        .5030 .4737 .4438 .4120 .3779 .3417 .3050 .2701 .2393 .2085"""),
}
_MU_WATER = {
    200.0: _a(""".8906 .9627 1.0947 1.2848 1.5249 1.8067 2.1235 2.4700 2.8424 3.2383
        3.6562 4.0950 4.5544 5.0340 5.5334 6.0519 6.5886 7.1422 7.7108 8.2920
        8.8828 9.4798 10.0791 10.6764 11.2671 11.8465 12.4099 12.9528 13.4713 13.9618
        14.4222 14.8512 15.2496 15.6199 15.9672 16.2994 16.6279 16.9677 17.3382 17.7633
        18.2714 18.8955 19.6722 20.6391 21.8299 23.2637 24.9208 26.6870 28.2256"""),
    250.0: _a(""".1951 .2701 .3870 .5428 .7327 .9523 1.1983 1.4679 1.7594 2.0713
        2.4029 2.7534 3.1223 3.5090 3.9129 4.3330 4.7684 5.2176 5.6790 6.1504
        6.6295 7.1136 7.5998 8.0847 8.5649 9.0369 9.4970 9.9416 10.3673 10.7710
        11.1499 11.5021 11.8261 12.1217 12.3897 12.6326 12.8543 13.0610 13.2610 13.4652
        13.6875 13.9444 14.2560 14.6446 15.1345 15.7497 16.5090 17.4191 18.4988"""),
    298.15: _a(""".0440 .1128 .2120 .3397 .4931 .6699 .8679 1.0855 1.3217 1.5753
        1.8458 2.1323 2.4342 2.7509 3.0816 3.4253 3.7808 4.1471 4.5224 4.9052
        5.2936 5.6855 6.0785 6.4703 6.8584 7.2402 7.6131 7.9745 8.3220 8.6533
        8.9666 9.2602 9.5331 9.7849 10.0160 10.2277 10.4226 10.6044 10.7785 10.9522
        11.1347 11.3380 11.5765 11.8681 12.2345 12.7021 13.3054 14.0992 15.2470"""),
    350.0: _a(""".1511 .2131 .3003 .4099 .5387 .6842 .8447 1.0189 1.2061 1.4059
        1.6182 1.8431 2.0806 2.3307 2.5932 2.8679 3.1544 3.4520 3.7596 4.0763
        4.4004 4.7302 5.0639 5.3991 5.7337 6.0650 6.3904 6.7073 7.0131 7.3053
        7.5816 7.8399 8.0788 8.2972 8.4948 8.6721 8.8309 8.9738 9.1054 9.2318
        9.3612 9.5042 9.6741 9.8876 10.1651 10.5323 11.0233 11.6946 12.7211"""),
}
_PURE_WATER = {200.0: 0.8400, 250.0: 0.1499, 298.15: 0.0, 350.0: 0.1104}     # -mu/RT of pure water (mole fraction 0)
_T = np.array(sorted(_MU_ACID))


def water_vapor_pressure(T):
    """Saturation vapor pressure [Pa] over liquid water, supercooled or not. eqn 10.  Murphy & Koop (2005), doi:10.1256/qj.04.94."""
    T = np.asarray(T, float)
    cold = np.minimum(T, 332.0)
    murphy_koop = np.exp(54.842763 - 6763.22 / cold - 4.210 * np.log(cold) + 0.000367 * cold
                         + np.tanh(0.0415 * (cold - 218.8))
                         * (53.878 - 1331.22 / cold - 9.44523 * np.log(cold) + 0.014025 * cold))
    a = 1.0 - 373.15 / T
    hot = 101325.0 * np.exp(13.3185 * a - 1.9760 * a**2 - 0.6445 * a**3 - 0.1299 * a**4)
    return np.where(T <= 332.0, murphy_koop, hot)


def pure_acid_vapor_pressure(T):
    """Vapor pressure [Pa] of pure liquid H2SO4. eqn 7.  Ayers et al. (1980), as corrected by Kulmala & Laaksonen (1990), doi:10.1063/1.459519."""
    return 101325.0 * np.exp(-11.9521 + 10156.0 * (-1.0 / T + 1.0 / 360.0
                                                   + 0.38 / 545.0 * (1.0 + np.log(360.0 / T) - 360.0 / T)))


def _at_temperatures(table, T):
    """``(nlayer, nvalues)``: a table of values at the four temperatures, linear in 1/T."""
    u = 1.0 / np.clip(T, _T[0], _T[-1])
    values = np.array([table[t] for t in _T])
    return np.stack([np.interp(u, 1.0 / _T[::-1], column[::-1]) for column in values.T], axis=1)


def droplet_rainout(water, saturation, days: float):
    """Rain-out rate [s-1] of the droplets in every layer (layers ordered from the ground up).

    Rain forms where water condenses, and falls to the ground: droplets are removed with a lifetime of ``days``
    from the lowest layer up to the top of the lowest region of saturated water.  Saturation higher up, above a dry
    gap (mesospheric clouds), does not count.  No saturated layer, or ``days`` = 0: no rain.

    ``water`` and ``saturation`` are the H2O density and its saturation density [cm-3].
    """
    water = np.asarray(water, float)
    rain = np.zeros(water.shape)
    wet = (water > 0) & (water >= RAIN_SATURATION * np.asarray(saturation, float))
    if days > 0 and wet.any():
        base = int(np.argmax(wet))
        dry = np.flatnonzero(~wet[base:])
        top = base + int(dry[0]) if dry.size else water.size
        rain[:top] = 1.0 / (days * 86400.0)
    return rain


class Droplets:
    """Sulfuric acid droplets on a fixed temperature and pressure profile (``T`` [K], ``P`` [Pa])."""

    def __init__(self, T, P, radius: float):
        self.T, self.P, self.radius = np.asarray(T, float), np.asarray(P, float), float(radius)
        water = _at_temperatures({t: np.concatenate([[_PURE_WATER[t]], _MU_WATER[t]]) for t in _T}, self.T)
        self._ln_aw = water[:, :1] - water                       # ln(water activity), mole fraction 0 to 0.98
        acid = _at_temperatures(_MU_ACID, self.T)
        self._ln_acid = acid[:, -1:] - acid                      # ln(acid activity), mole fraction 0.02 to 1
        self._x_water = np.concatenate([[0.0], X[:-1]])

    def composition(self, water_activity):
        """(H2SO4 mole fraction, ln of the H2SO4 activity) of the droplets in every layer."""
        ln = np.log(np.clip(water_activity, 1e-12, 1.0))
        x = np.array([np.interp(v, row[::-1], self._x_water[::-1]) for v, row in zip(ln, self._ln_aw)])
        ln_acid = np.array([np.interp(v, X, row) for v, row in zip(x, self._ln_acid)])
        return x, ln_acid

    def state(self, n_water):
        """For water vapor densities ``n_water`` [cm-3], per layer:

        ``saturation`` [cm-3] H2SO4 density in balance with the droplets, ``per_particle`` molecules of H2SO4 in
        one droplet, and ``weight_fraction`` of acid.
        """
        kT = KBOLTZMANN * self.T
        x, ln_acid = self.composition(np.asarray(n_water) * 1e6 * kT / water_vapor_pressure(self.T))
        saturation = np.minimum(pure_acid_vapor_pressure(self.T) * np.exp(ln_acid) / kT * 1e-6, 1e30)
        w = M_ACID * x / (M_ACID * x + M_WATER * (1.0 - x))
        per_particle = 4.0 / 3.0 * np.pi * self.radius**3 * DENSITY * np.maximum(w, 0.05) / (M_ACID * 1e-3) * _NA
        return saturation, per_particle, w

    def water_per_acid(self, n_water):
        """Water molecules dissolved per H2SO4 in the droplets, (1 - x) / x, for water vapor ``n_water`` [cm-3].

        The droplet is always in balance with the vapor around it.  Below the driest humidity of the table the
        water goes to zero with the humidity; x is held above 0.02 where the air is close to saturated.
        """
        humidity = np.asarray(n_water) * 1e6 * KBOLTZMANN * self.T / water_vapor_pressure(self.T)
        x = self.composition(humidity)[0]
        driest = np.exp(self._ln_aw[:, -1])
        return (1.0 - x) / np.maximum(x, 0.02) * np.minimum(1.0, humidity / driest)

    def collision_coefficient(self):
        """Gas-particle exchange rate [s-1] per particle cm-3 (kinetic to diffusive regime, Fuchs-Sutugin)."""
        speed = np.sqrt(8.0 * KBOLTZMANN * self.T / (np.pi * M_ACID * 1e-3 / _NA))
        diffusion = 0.09e-4 * (101325.0 / self.P) * (self.T / 298.0) ** 1.75            # m2 s-1
        knudsen = 3.0 * diffusion / speed / self.radius
        a = 4.0 / (3.0 * ACCOMMODATION)
        fuchs = (1.0 + knudsen) / (1.0 + (a + 0.377) * knudsen + a * knudsen**2)
        return 4.0 * np.pi * self.radius * diffusion * fuchs * 1e6

    def settling_velocity(self, gravity):
        """Fall speed [cm s-1] for ``gravity`` [m s-2] (Stokes with the Cunningham correction)."""
        viscosity = 1.716e-5 * (self.T / 273.0) ** 1.5 * 384.0 / (self.T + 111.0)
        knudsen = KBOLTZMANN * self.T / (np.sqrt(2.0) * np.pi * 3.64e-10**2 * self.P) / self.radius
        slip = 1.0 + knudsen * (1.257 + 0.4 * np.exp(-1.1 / knudsen))
        return 2.0 / 9.0 * self.radius**2 * DENSITY * gravity / viscosity * slip * 100.0
