import numpy as np
import matplotlib.pyplot as plt
from scipy import integrate

# Define constants
e = 1.602e-19  # Elementary charge (C)
D = 80 * 8.854e-12  # Dielectric constant of water times permittivity of free space (F/m)
NA = 6.022e23  # Avogadro's number (mol^-1)
kB = 1.38e-23  # Boltzmann constant (J/K)
T = 298  # Temperature (K)
a = 1e-9  # Characteristic length (1 nm)
R = 8.314  # Gas constant (J/mol·K)

# Function to compute W(x)
def W_modified(x, kappa, e=e, D=D, a=a):
    prefactor = np.exp(kappa * a) / (1 + kappa * a)
    return prefactor * (e**2 / (4 * D * x)) * np.exp(-2 * kappa * x)

# Define function for c(x)
def c_function(x, W_values, c=1.0, kB=kB, T=T):
    return c * np.exp(-W_values / (kB * T))

# Compute total deficiency of ions near the surface
def compute_A_x2(I, c=1.0):
    if I == 0:
        return 0  # A(x) = 0 if I = 0

    # Compute kappa from ionic strength
    kappa_squared = (8 * np.pi * NA * e**2 * I) / (D * kB * T)
    kappa = np.sqrt(kappa_squared)  # Debye screening parameter (1/m)

    # Perform the integration from 0 to 10 nm (10e-9 m)
    A_value, _ = integrate.quad(lambda x: c_function(x, W_modified(x, kappa), c) - c, 0, 10e-9)
    return A_value

# Load data from a TXT file
def load_data(file_path):
    data = np.loadtxt(file_path)  # Corrected file loading
    ionic_strength = data[:, 0]  # First column: Ionic Strength
    surface_tension = data[:, 1]  # Second column: Surface Tension
    return ionic_strength, surface_tension

# Function to compute theoretical surface tension values with manually set scaling factors
def theoretical_surface_tension(I, alpha, beta):
    I_scaled = alpha * I  # Scale ionic strength
    I_scaled[I_scaled == 0] = 1e-6  # Prevent division by zero

    # Compute Gamma values in vectorized form
    Gamma_values = np.array([compute_A_x2(i) for i in I_scaled])

    # Compute surface tension change using cumulative sum
    surface_tension_values = -R * T * np.cumsum(Gamma_values / I_scaled) * (I_scaled[1] - I_scaled[0])

    return beta * surface_tension_values  # Scale surface tension

# Main function
def main(file_path, alpha, beta):
    # Load experimental data
    ionic_strength, surface_tension_measured = load_data(file_path)

    # Compute fitted surface tension values with manually set alpha and beta
    fitted_surface_tension = theoretical_surface_tension(ionic_strength, alpha, beta)

    # Plot original data vs. theoretical model
    plt.figure(figsize=(8, 6))
    plt.plot(ionic_strength, surface_tension_measured, 'ro', label="Experimental Data")
    plt.plot(ionic_strength, fitted_surface_tension, 'bo', label=f"Model (alpha={alpha}, beta={beta})")
    
    plt.xlabel('Ionic Strength (M)')
    plt.ylabel('Surface Tension Change (N/m)')
    plt.xlim(0,1)
    plt.ylim(0,0.25)
    plt.title('Surface Tension vs. Ionic Strength')
    plt.legend()
    plt.grid()
    plt.show()

# Run the script with manually set alpha and beta
file_path = "NaCl_DH.txt"  # Replace with the actual file path
alpha = 0.06  # Manually set alpha
beta = 11000  # Manually set beta
main(file_path, alpha, beta)
