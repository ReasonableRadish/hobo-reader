import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path
from datetime import datetime

def waveMech_DispEq(d, T):
    """% waveMech_DispEq - Code written to solve (Disperion equation) 
        Determines the wavelength and celerity for a given wave height and period
        ***** Inputs ******
        d = Water Depth (m)
        T = Period (s)

        ***** Outputs *****
        c = Celerity/Wave Speed (m/s)
        L = Wave Length (m)
        k = Wave Number (1/m) (2*pi/L)
        w = Angular Frequency Omega (radians/sec)"""
    err = 10**-12 # Error tolerance
    g = 9.81 # Gravity (m/s^2)
    f = 1/T # Frequency (1/sec, hz)
    w = 2*np.pi*f # Angular Frequency Omega (radians/sec)

    def y(k):
        return w**2 - g*k*np.tanh(k*d)
    
    # Define wave number boundaries to give boundaries for solution
    k1 = 0
    k2 = 1
    y2 = y(k2)

    while y2 > 0:
        # When k = 0, y = omega^2 (positive), the value of y2 should be negative to define bound
        k2 = 2*k2
        y2 = y(k2)

    km = (k2+k1)/2
    ym = y(km)

    while abs(ym) > err:
        y1 = y(k1)
        y2 = y(k2)
        
        if y1 < 0 and y2 > 0:
            if ym > 0:
                k2 = km
            else:
                k1 = km
        elif y1 > 0 and y2 < 0:
            if ym > 0:
                k1 = km
            else:
                k2 = km
        
        else:
            print("Error converging on solution:")
        
        km = (k1+k2)/2
        ym = y(km)

    k = km          # Wave Number (k) (1/m)
    L = 2*np.pi/k   # Wave Length (m)
    c = L/T         # Wave speed/celerity (m/s)

    return c, L, k, w

def linear_p_to_eta(pressure_psi):
    """% linear_p_to_eta - Code written to solve (Linear Wave Theory) 
        Converts pressure to surface displacement using linear wave theory
        ***** Inputs ******
        pressure_pa = Pressure (list, psi)

        ***** Outputs *****
        d = Probe Depth (m)
        eta = Surface Displacement (eta, m)"""
    rho = 1025.0          # seawater density [kg/m^3]
    g = 9.81              # gravity [m/s^2]
    
    atmo_pressure = np.mean(pressure_psi[0:50])
    print(f"Atmospheric Pressure is {atmo_pressure} psi") ## Should be 14.696
    pressure_pa = (pressure_psi - atmo_pressure) * 6894.75729 

    p_avg = np.mean(pressure_pa)
    d = p_avg/(rho*g) # Average depth of pressure sensor
    print(f"Average depth is {d}-meters")
    p_minus_avg = pressure_pa - p_avg # Normalized pressure
    eta = p_minus_avg / (rho * g)
    return d, eta, pressure_pa


def linear_p_to_eta(pressure_pa, rho=1025.0, g=9.81, atmo_pa=101325.0, use_local_atmo=False, atmo_n=50):
    """
    Simplified: convert absolute pressure time series (Pa) to surface elevation (m).
    Inputs:
      pressure_pa : 1D array of absolute pressure [Pa]
      rho         : water density [kg/m^3] (default 1025)
      g           : gravity [m/s^2] (default 9.81)
      atmo_pa     : atmospheric pressure [Pa] (default 101325). If use_local_atmo True,
                    the mean of the first atmo_n samples is used instead.
      use_local_atmo : if True, compute atmospheric offset from first atmo_n samples
      atmo_n      : number of samples to use when computing local atmospheric offset
    Returns:
      d           : estimated sensor depth below still-water level [m]
      eta         : surface displacement time series [m]
      p_hydro     : hydrostatic-corrected pressure time series (pressure_pa - atmo_pa) [Pa]
    """
    p = np.asarray(pressure_pa, dtype=float)
    if use_local_atmo:
        atmo = float(np.mean(p[:max(1, min(len(p), atmo_n))]))
    else:
        atmo = float(atmo_pa)

    p_hydro = p - atmo
    p_mean_hydro = np.mean(p_hydro)
    if p_mean_hydro <= 0:
        raise ValueError("Mean hydrostatic pressure <= 0; check atmo_pa or input pressure units.")

    d = p_mean_hydro / (rho * g)                 # sensor depth (m)
    p_minus_mean = p - np.mean(p)                # fluctuations about mean absolute pressure
    eta = p_minus_mean / (rho * g)               # linear conversion to surface elevation (m)

    return d, eta, p_hydro
# ...existing code...