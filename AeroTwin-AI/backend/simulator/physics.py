"""
physics.py — Atmospheric model and thermal utility functions.

Provides stateless, pure functions for:
- ISA (International Standard Atmosphere) calculations
- Engine power correction with altitude
- First-order thermal lag modeling

All functions are independent of engine/UAV state and easily unit-tested.

Reference: ICAO Standard Atmosphere (ISA), Doc 7488/3
"""

import math
from typing import Tuple

# ─── ISA Constants ───────────────────────────────────────────────────────────

SEA_LEVEL_TEMP_K = 288.15        # 15°C in Kelvin
SEA_LEVEL_PRESSURE_PA = 101325.0 # Pa
SEA_LEVEL_DENSITY = 1.225        # kg/m³
LAPSE_RATE = 0.0065              # K/m (temperature decrease per meter, troposphere)
GRAVITY = 9.80665                # m/s²
MOLAR_MASS_AIR = 0.0289644       # kg/mol
GAS_CONSTANT = 8.31447           # J/(mol·K)

# Derived exponent for pressure calculation
_PRESSURE_EXPONENT = (GRAVITY * MOLAR_MASS_AIR) / (GAS_CONSTANT * LAPSE_RATE)


def isa_temperature(altitude_m: float) -> float:
    """
    ISA temperature at a given altitude.

    Args:
        altitude_m: Altitude in meters (valid 0–11000m, troposphere).

    Returns:
        Temperature in Kelvin.
    """
    altitude_m = max(0.0, min(altitude_m, 11000.0))
    return SEA_LEVEL_TEMP_K - LAPSE_RATE * altitude_m


def isa_temperature_celsius(altitude_m: float) -> float:
    """ISA temperature in Celsius at given altitude."""
    return isa_temperature(altitude_m) - 273.15


def isa_pressure(altitude_m: float) -> float:
    """
    ISA atmospheric pressure at a given altitude.

    Args:
        altitude_m: Altitude in meters.

    Returns:
        Pressure in Pascals.
    """
    altitude_m = max(0.0, min(altitude_m, 11000.0))
    temp_ratio = 1.0 - (LAPSE_RATE * altitude_m) / SEA_LEVEL_TEMP_K
    return SEA_LEVEL_PRESSURE_PA * (temp_ratio ** _PRESSURE_EXPONENT)


def air_density(altitude_m: float, ambient_temp_c: float | None = None) -> float:
    """
    Air density at altitude, optionally adjusted for non-standard temperature.

    Uses ideal gas law: ρ = P / (R_specific * T)
    where R_specific = R / M_air ≈ 287.058 J/(kg·K)

    Args:
        altitude_m: Altitude in meters.
        ambient_temp_c: Actual ambient temperature in °C. If None, uses ISA.

    Returns:
        Air density in kg/m³.
    """
    pressure = isa_pressure(altitude_m)
    if ambient_temp_c is not None:
        temp_k = ambient_temp_c + 273.15
    else:
        temp_k = isa_temperature(altitude_m)
    r_specific = GAS_CONSTANT / MOLAR_MASS_AIR  # ≈ 287.058
    return pressure / (r_specific * temp_k)


def density_ratio(altitude_m: float, ambient_temp_c: float | None = None) -> float:
    """
    Ratio of air density at altitude to sea-level density (σ = ρ/ρ₀).

    Args:
        altitude_m: Altitude in meters.
        ambient_temp_c: Actual ambient temperature in °C. If None, uses ISA.

    Returns:
        Density ratio (0 to 1 typically).
    """
    return air_density(altitude_m, ambient_temp_c) / SEA_LEVEL_DENSITY


def naturally_aspirated_power_factor(altitude_m: float,
                                      ambient_temp_c: float | None = None) -> float:
    """
    Power loss factor for a naturally aspirated piston engine at altitude.

    A naturally aspirated engine loses power roughly proportional to the
    density ratio, with a small empirical correction.

    Empirical formula (Gagg-Farrar):
        P/P₀ = 1.132σ - 0.132

    where σ is the density ratio. This is more accurate than a simple
    linear approximation.

    Args:
        altitude_m: Altitude in meters.
        ambient_temp_c: Actual ambient temperature in °C.

    Returns:
        Power factor (0 to 1). At sea level ≈ 1.0.
    """
    sigma = density_ratio(altitude_m, ambient_temp_c)
    factor = 1.132 * sigma - 0.132
    return max(0.05, min(1.0, factor))  # Clamp to reasonable range


def thermal_lag(current_value: float,
                target_value: float,
                time_constant: float,
                dt: float) -> float:
    """
    First-order thermal lag model (exponential approach).

    Models how a temperature (or any slowly-responding value) approaches
    a target value with a characteristic time constant.

    T(t+dt) = T_target + (T_current - T_target) * exp(-dt / τ)

    This is equivalent to the first-order ODE: dT/dt = (T_target - T) / τ

    Args:
        current_value: Current value.
        target_value: Steady-state target value.
        time_constant: Time constant τ in seconds.
            Larger = slower response (oil temp: ~60s, CHT: ~20s, EGT: ~5s).
        dt: Time step in seconds.

    Returns:
        Updated value after dt seconds.
    """
    if time_constant <= 0:
        return target_value
    alpha = math.exp(-dt / time_constant)
    return target_value + (current_value - target_value) * alpha


def clamp(value: float, min_val: float, max_val: float) -> float:
    """Clamp a value to [min_val, max_val]."""
    return max(min_val, min(max_val, value))
