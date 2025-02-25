# Re-import necessary libraries after execution state reset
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

# Function to compute W(x)
def W_modified(x, kappa, e=e, D=D, a=a):
    prefactor = np.exp(kappa * a) / (1 + kappa * a)
    return prefactor * (e**2 / (4 * D * x)) * np.exp(-2 * kappa * x)

# Define different ionic strengths (mol/L) for comparison
ionic_strengths = [0.01, 0.1, 1.0]  # Low, medium, and high ionic strength

# Create a plot
plt.figure(figsize=(8, 6))

# Define x values
x_values = np.linspace(1e-10, 1e-8, 500)  # From 0.1 nm to 10 nm

# Loop over different ionic strengths and plot W(x)
for I in ionic_strengths:
    # Compute kappa from ionic strength
    kappa_squared = (8 * np.pi * NA * e**2 * I) / (D * kB * T)
    kappa = np.sqrt(kappa_squared)  # Debye screening parameter (1/m)
    
    # Compute W(x)
    W_values = W_modified(x_values, kappa)

    # Plot with label
    plt.plot(x_values * 1e9, W_values, label=rf'$I={I}$ M')

# Configure plot
plt.xlabel('x (nm)')
plt.ylabel('W(x) (J)')
plt.title('Effect of Ionic Strength on $W(x)$')
plt.legend(title="Ionic Strength")
plt.grid()

# Show the plot
plt.show()

# Define function for c(x)
def c_function(x, W_values, c=1.0, kB=kB, T=T):
    return c * np.exp(-W_values / (kB * T))

# Create a plot
plt.figure(figsize=(8, 6))

# Loop over different ionic strengths and plot c(x)
for I in ionic_strengths:
    # Compute kappa from ionic strength
    kappa_squared = (8 * np.pi * NA * e**2 * I) / (D * kB * T)
    kappa = np.sqrt(kappa_squared)  # Debye screening parameter (1/m)
    
    # Compute W(x)
    W_values = W_modified(x_values, kappa)
    
    # Compute c(x)
    c_values = c_function(x_values, W_values)

    # Plot with label
    plt.plot(x_values * 1e9, c_values, label=rf'$I={I}$ M')

# Configure plot
plt.xlabel('x (nm)')
plt.ylabel('c(x)')
plt.title('Concentration Profile $c(x) = c \exp(-W(x) / k_B T)$')
plt.legend(title="Ionic Strength")
plt.grid()

# Show the plot
plt.show()


# Define a range of ionic strengths for the new plot
ionic_strength_range = np.linspace(0, 10, 50)  # From 0.001 M to 1 M

# Define a fixed distance x for evaluation
x_fixed = 1e-9  # 1 nm

# Compute c(x_fixed) for different ionic strengths
c_values_fixed_x = []

for I in ionic_strength_range:
    # Compute kappa from ionic strength
    kappa_squared = (8 * np.pi * NA * e**2 * I) / (D * kB * T)
    kappa = np.sqrt(kappa_squared)  # Debye screening parameter (1/m)
    
    # Compute W(x_fixed)
    W_fixed_x = W_modified(x_fixed, kappa)
    
    # Compute c(x_fixed)
    c_fixed_x = c_function(x_fixed, W_fixed_x)
    
    # Store result
    c_values_fixed_x.append(c_fixed_x)

# Create a new plot: c(x_fixed) vs Ionic Strength
plt.figure(figsize=(8, 6))
plt.plot(ionic_strength_range, c_values_fixed_x, marker='o', linestyle='-', label=rf'$x = {x_fixed * 1e9}$ nm')

# Configure plot
plt.xlabel('Ionic Strength (M)')
plt.ylabel('c(x)')
plt.title('Concentration at Fixed Distance vs. Ionic Strength')
plt.legend()
plt.grid()

# Show the plot
plt.show()


####### caculate total deficiency of ions near the surface


# Define a function to compute A up to x=2 nm instead of infinity
def compute_A(I, c=1.0):
    if I == 0:
        return 0  # A(x) = 0 if I = 0

    # Compute kappa from ionic strength
    kappa_squared = (8 * np.pi * NA * e**2 * I) / (D * kB * T)
    kappa = np.sqrt(kappa_squared)  # Debye screening parameter (1/m)

    # Perform the integration from 0 to 10 nm (10e-9 m)
    A_value, _ = integrate.quad(lambda x: c_function(x, W_modified(x, kappa), c) - c, 0, 10e-9)
    return A_value

# Compute A values for different ionic strengths, integrating only up to 2 nm
ionic_strength_range_new = np.linspace(0, 10, 50)  # From 0 M to 2 M

Gamma_values = [compute_A(I) for I in ionic_strength_range_new]

# Create a new plot: Gamma vs Ionic Strength (integration up to x = 2 nm)
plt.figure(figsize=(8, 6))
plt.plot(ionic_strength_range_new, Gamma_values, marker='o', linestyle='-', label=r'$\Gamma = \int_{0}^{10 nm} [c(x) - c] dx$')

# Configure plot (linear scale)
plt.xlabel('Ionic Strength (M)')
plt.ylabel(r'$\Gamma$ (Negative Adsorption)')
plt.title('Total Deficiency of Ions Near Surface vs. Ionic Strength (Integrated to 10 nm)')
plt.legend()
plt.grid()

# Show the plot
plt.show()



## caculation for surface tension
# Define constants for surface tension calculation
R = 8.314  # Gas constant (J/mol·K)
T = 298  # Temperature (K)
ionic_strength_range[0] = 1e-6  # Avoid log(0) issues

# Perform numerical integration for surface tension change Δγ
def compute_surface_tension_change(ionic_strength_range, Gamma_values):
    # Ensure no division by zero by replacing 0 with a small number
    ionic_strength_range[0] = 1e-6  # Avoid log(0) issues

    # Perform numerical integration using trapezoidal rule
    delta_gamma = -R * T * np.trapz(Gamma_values / ionic_strength_range, ionic_strength_range)

    return delta_gamma

# Compute Δγ for the ionic strength range up to 2M (finite integral)
delta_gamma = compute_surface_tension_change(ionic_strength_range_new, Gamma_values)

# Compute cumulative surface tension change for different ionic strengths
surface_tension_values = -R * T * np.cumsum(Gamma_values / ionic_strength_range_new) * (ionic_strength_range_new[1] - ionic_strength_range_new[0])

# Create a plot: Surface Tension vs Ionic Strength
plt.figure(figsize=(8, 6))
plt.plot(ionic_strength_range_new, surface_tension_values, marker='o', linestyle='-', label=r'$\Delta \gamma$')

# Configure plot
plt.xlabel('Ionic Strength (M)')
plt.ylabel(r'$\Delta \gamma$ (N/m)')
plt.title('Surface Tension Change vs. Ionic Strength')
plt.legend()
plt.grid()

# Show the plot
plt.show()

# Display computed surface tension change
delta_gamma
