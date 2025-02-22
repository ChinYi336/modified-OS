import numpy as np
import matplotlib.pyplot as plt

# Constants
k = 1.38e-23  # Boltzmann constant (J/K)
T = 298  # Temperature in Kelvin
q = 1  # Charge parameter (dimensionless)
pi = np.pi
gamma_euler = 0.577  # Euler-Mascheroni constant

# Compute g_1
g_1 = np.log(1 + 1) + 2 * gamma_euler - 2 * 1  # g_1 calculation

# Define the function for Delta sigma
def delta_sigma(y):
    return -((k * T) / (16 * pi * q**2)) * y**2 * (np.log(y) - 0.5 + g_1)

# Generate data for plotting with x-axis as y^2
y_values = np.linspace(0.01, 2, 100)  # Avoiding zero for log issues
x_values = y_values**2  # Transforming x-axis to y^2
delta_sigma_values = delta_sigma(y_values)

# Plot the results
plt.figure(figsize=(8, 6))
plt.plot(x_values, delta_sigma_values, label=r'$\Delta\sigma$', color='b')
plt.axhline(0, color='black', linestyle='--', linewidth=0.8)
plt.xlabel(r'$y^2$ (Transformed Dimensionless Parameter)')
plt.ylabel(r'$\Delta\sigma$ (Surface Tension Change)')
plt.title(r'Variation of $\Delta\sigma$ with $y^2$')
plt.legend()
plt.grid(True)
plt.show()
