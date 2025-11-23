import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path
from datetime import datetime
from pressure_functions import waveMech_DispEq, linear_p_to_eta

# ---------------- USER INPUTS ----------------
data_folder = Path(r"Z:\Private\bhalvorson\Pressure Sensor")  # folder containing csv files
rho = 1025.0          # seawater density [kg/m^3]
g = 9.81              # gravity [m/s^2]
z = -3.0              # sensor elevation below surface [m, negative downward]
start_time = None#datetime(2025,10,3,17,55)     # e.g. "2025-01-01 12:00:00" or None
end_time   = None#datetime(2025,10,3,18,45)     # e.g. "2025-01-01 13:00:00" or None
start_idx, end_idx = None, None   # alternative index-based limits

time_col = "Time"
pressure_col = "Pressure_psi"
# ---------------------------------------------


# Get all CSV files in folder
csv_files = list(data_folder.glob("*.csv"))
if not csv_files:
    raise FileNotFoundError("No CSV files found in folder")

for csv_file in csv_files:
    df = pd.read_csv(csv_file)
    df[time_col] = pd.to_datetime(df[time_col])
    df = df.sort_values(time_col)
    df[time_col] = pd.date_range(start=df[time_col][0], periods=len(df), freq="s")

    # Optional trimming
    if start_time and end_time:
        mask = (df[time_col] >= start_time) & (df[time_col] <= end_time)
        df = df.loc[mask]
    elif start_idx is not None or end_idx is not None:
        df = df.iloc[start_idx:end_idx]

    p_psi = df[pressure_col].to_numpy()
    t = df[time_col]

    # Convert pressure → displacement
    d, eta, p = linear_p_to_eta(p_psi)

    # ---------------- Plot 1: Time Series ----------------
    fig, (ax1, ax2) = plt.subplots(nrows=2,ncols=1,figsize=(10,5))
    print(f"Avg P = {np.mean(p)}")
    ax1.plot(t, p, color='tab:blue', label="Pressure [Pa]")
    ax2.plot(t, eta, color='tab:orange', label="Displacement [m]")
    ax1.set_xlabel(time_col)
    ax1.set_ylabel("Pressure [Pa]", color='tab:blue')
    ax2.set_ylabel("Surface displacement [m]", color='tab:orange')
    ax1.set_title(f"{csv_file.name} — Pressure & Displacement")
    ax1.grid(True)
    ax2.grid(True)
    fig.tight_layout()

plt.show()
