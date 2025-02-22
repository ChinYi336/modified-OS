import numpy as np
import matplotlib.pyplot as plt

# Constants
k = 1.38e-23  # Boltzmann constant (J/K)
T = 298  # Temperature in Kelvin
q = 1  # Charge parameter (dimensionless)
pi = np.pi

# Define the Euler-Mascheroni constant
gamma_euler = 0.577

# Define the function g_n
def g_n(n):
    if n == 1:
        harmonic_sum = 1  # Avoid zero division
    else:
        harmonic_sum = np.sum(1 / np.arange(1, n + 1))  # Harmonic series sum
    return np.log(n + 1) + 2 * gamma_euler - 2 * harmonic_sum

# Define the integral term inside the summation
def integral_term(y, n):
    if y == 0:
        return 0  # Avoid log issues at y=0
    factor = (2 - y) * (y**n)
    bracket_term = np.log(y) + g_n(n)
    return factor * bracket_term

# Define the summation term for Δσ
def delta_sigma_full(y, N_terms=100):
    summation = 0
    for n in range(1, N_terms + 1):
        integral_values = [integral_term(yi, n) for yi in np.linspace(0.01, y, 50)]
        integral_value = np.trapz(integral_values, np.linspace(0.01, y, 50))
        summation += (n**n / (np.math.factorial(n) ** 2)) * integral_value
    
    return -((k * T) / (16 * pi * q**2)) * summation  # Apply the negative sign

# Generate data for plotting
y_values = np.linspace(0.01, 10, 100)  # Avoiding zero for log issues
x_values = y_values**2
delta_sigma_values_full = [delta_sigma_full(y) for y in y_values]

# Plot the results
plt.figure(figsize=(8, 6))
plt.plot(x_values, delta_sigma_values_full, label=r'$\Delta\sigma$', color='b')
plt.axhline(0, color='black', linestyle='--', linewidth=0.8)
plt.xlabel(r'$y^2$ (Dimensionless Screening Parameter)')
plt.ylabel(r'$\Delta\sigma$ (Surface Tension Change)')
##plt.xlim(0,100)
plt.ylim(-10*1e-15,10*1e-22)
plt.title(r'Variation of $\Delta\sigma$ with $y$ (Full Summation)')
plt.legend()
plt.grid(True)
plt.show()
