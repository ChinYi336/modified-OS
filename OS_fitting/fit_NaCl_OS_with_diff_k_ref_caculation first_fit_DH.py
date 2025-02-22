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

# Define a function to compute A(I)
def compute_A(I, c=1.0):
    if I == 0:
        return 0  # A(x) = 0 if I = 0
    
    # Compute kappa for given I
    kappa_squared = (8 * np.pi * NA * e**2 * I) / (D * kB * T)
    kappa = np.sqrt(kappa_squared)  # Debye screening parameter (1/m)

    # Perform integration up to 10 nm
    A_value, _ = integrate.quad(lambda x: c_function(x, W_modified(x, kappa), c) - c, 0, 10e-9)
    return A_value

# Define the reference ionic strength range (original)
I_reference = np.linspace(0.00001, 4, 5000)

# Compute A(I) without scaling
A_raw = np.array([compute_A(I) for I in I_reference])

# Compute surface tension at the original scale
gamma_raw = -R * T * np.cumsum(A_raw / I_reference) * (I_reference[1] - I_reference[0])

# Interpolation function for original data
interp_gamma = interp1d(I_reference, gamma_raw, fill_value="extrapolate")

# Define different k values for transformation (opposite trend effect)
k_values = [0.005, 1]  # k > 1 should now expand, k < 1 should compress

# Plot original data
plt.figure(figsize=(8, 6))

for k in k_values:
    # Apply inverse transformation: I' = I / k
    I_transformed = I_reference / k  # Correcting for opposite trend

    # Interpolate gamma values at transformed I values
    gamma_transformed = interp_gamma(I_transformed)

    # Plot results
    plt.plot(I_reference, gamma_transformed, marker='o', linestyle='-', label=f'k = {k}')

# Configure plot
plt.xlabel('Transformed Ionic Strength (M)')
plt.ylabel(r'$\gamma(I)$ (N/m)')
plt.xlim(0, 0.5)
plt.ylim(0.00088, 0.001)
plt.title('Surface Tension vs Ionic Strength with Inverse X-Axis Scaling')
plt.legend()
plt.grid()

# Show the plot
plt.show()
