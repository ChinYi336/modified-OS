import numpy as np
import matplotlib.pyplot as plt
from scipy import integrate
from scipy.interpolate import interp1d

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

# Define a function to compute A with ionic strength I
def compute_A(I, c=1.0):
    if I == 0:
        return 0  # A(x) = 0 if I = 0
    
    # Compute kappa using ionic strength I
    kappa_squared = (8 * np.pi * NA * e**2 * I) / (D * kB * T)
    kappa = np.sqrt(kappa_squared)  # Debye screening parameter (1/m)

    # Perform integration up to 10 nm
    A_value, _ = integrate.quad(lambda x: c_function(x, W_modified(x, kappa), c) - c, 0, 10e-9)
    return A_value

# Define the reference ionic strength range
I_reference = np.linspace(0.01, 10, 50)

# Compute Gamma values for the reference ionic strength range
Gamma_values_reference = np.array([compute_A(I) for I in I_reference])

# Compute surface tension change for the reference ionic strength range
surface_tension_values_reference = -R * T * np.cumsum(Gamma_values_reference / I_reference) * (I_reference[1] - I_reference[0])

# Define different values of k for testing
k_values_extended = [0.05, 1]

# Create a plot for surface tension with different k values (corrected scaling)
plt.figure(figsize=(8, 6))

for k in k_values_extended:
    # Scale the x-axis values
    I_scaled = I_reference *k  # Compress or extend the figure by scaling the x-axis values

    # Plot results, ensuring the x-axis properly reflects the scaled I values
    plt.plot(I_scaled, surface_tension_values_reference, marker='o', linestyle='-', label=f'k = {k}')

# Configure plot
plt.xlabel('Ionic Strength (M)')
plt.ylabel(r'$\gamma(I)$ (N/m)')
plt.title('Surface Tension vs Ionic Strength with Corrected Scaling Behavior')
plt.legend()
plt.grid()

# Show the plot
plt.show()


