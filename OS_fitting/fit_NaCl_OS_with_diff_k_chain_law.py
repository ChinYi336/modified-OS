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

# Function to compute dW/dx
def dW_dx(x, kappa, e=e, D=D, a=a):
    prefactor = np.exp(kappa * a) / (1 + kappa * a)
    term1 = -prefactor * (e**2 / (4 * D * x**2)) * np.exp(-2 * kappa * x)
    term2 = -2 * kappa * W_modified(x, kappa)  # Exponential derivative term
    return term1 + term2

# Define function for c(x)
def c_function(x, W_values, c=1.0, kB=kB, T=T):
    return c * np.exp(-W_values / (kB * T))

# Define a function to compute A with scaled ionic strength I' = k * I
def compute_A_scaled(I, k, c=1.0):
    if I == 0:
        return 0  # A(x) = 0 if I = 0
    
    # Compute kappa using scaled ionic strength I' = k * I
    I_scaled = k * I
    kappa_squared = (8 * np.pi * NA * e**2 * I_scaled) / (D * kB * T)
    kappa = np.sqrt(kappa_squared)  # Debye screening parameter (1/m)

    # Perform integration up to 10 nm, including the chain rule term dW/dx
    A_value, _ = integrate.quad(
        lambda x: (c_function(x, W_modified(x, kappa), c) - c) * abs(dW_dx(x, kappa)), 
        0, 10e-9
    )
    return A_value

# Define the reference ionic strength range for k = 1
I_reference = np.linspace(0.01, 10, 50)

# Define different values of k for testing
k_values_extended = [0.5, 0.1, 1]

# Dictionary to store the correctly transformed results
gamma_results_corrected = {}

# Create a plot for surface tension with different k values (corrected scaling)
plt.figure(figsize=(8, 6))

for k in k_values_extended:
    # Compute the scaled ionic strength values correctly
    I_scaled = I_reference * k  # Instead of dividing, we now multiply

    # Compute Gamma values using the scaled ionic strength
    Gamma_values_scaled = np.array([compute_A_scaled(I, 1.0) for I in I_scaled])  # Always use k=1 for computation

    # Compute surface tension change using correctly transformed integration
    surface_tension_values_k = -R * T * np.cumsum(Gamma_values_scaled / I_scaled) * (I_scaled[1] - I_scaled[0])

    # Store results for later verification
    gamma_results_corrected[k] = (I_scaled, surface_tension_values_k)

    # Plot results, ensuring the x-axis properly reflects the transformed I values
    plt.plot(I_scaled, surface_tension_values_k, marker='o', linestyle='-', label=f'k = {k}')

# Configure plot
plt.xlabel('Ionic Strength (M)')
plt.ylabel(r'$\gamma(I)$ (N/m)')
plt.title('Surface Tension vs Ionic Strength with Corrected Scaling Behavior')
plt.legend()
plt.grid()

# Show the plot
plt.show()

# Check key validation points again
I_targets_corrected = [2.0, 1.0, 0.5, 0.25]  # Corresponding ionic strengths

# Interpolating for different k-values
interp_results_corrected = {k: interp1d(gamma_results_corrected[k][0], gamma_results_corrected[k][1], fill_value="extrapolate") for k in k_values_extended}

# Compute γ at corresponding scaled points
gamma_target_values_corrected = {I_t: {k: interp_results_corrected[k](I_t) for k in k_values_extended} for I_t in I_targets_corrected}
