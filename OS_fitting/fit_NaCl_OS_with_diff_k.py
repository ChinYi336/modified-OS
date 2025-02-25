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

def plotWx():
    # plot for W(x) with different ionic strengths
    plt.figure(figsize=(8, 6))
    x_values = np.linspace(1e-10, 1e-8, 500)  # From 0.1 nm to 10 nm
    ionic_strengths = [0.01, 0.1, 1.0]  # Low, medium, and high ionic strength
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
##plotWx()

# Define function for c(x)
def c_function(x, W_values, c=1.0, kB=kB, T=T):
    return c * np.exp(-W_values / (kB * T))

def plotCx():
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
##plotCx()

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
I_min = 0  # Minimum ionic strength (M)
I_max = 100    # Maximum ionic strength (M)
I_step = 0.2  # Fixed interval (M)

# Generate the ionic strength array with fixed intervals
I_reference = np.arange(I_min, I_max + I_step, I_step)  # Ensures last value includes I_max



# Compute Gamma values for the reference ionic strength range
Gamma_values_reference = np.array([compute_A(I) for I in I_reference])

def plot_deficiency_function():
    # Create a plot for the deficiency function
    plt.figure(figsize=(8, 6))
    plt.plot(I_reference, Gamma_values_reference, marker='o', linestyle='-')
    plt.xlabel('Ionic Strength (M)')
    plt.ylabel(r'$\Gamma(I)$')
    plt.title('Deficiency Function $\Gamma(I)$ vs Ionic Strength')
    plt.grid()
    plt.show()
##plot_deficiency_function()



# Perform numerical integration for surface tension change Δγ
def compute_surface_tension_change(I_reference, Gamma_values):
    # Ensure no division by zero by replacing 0 with a small number
    I_reference[0] = 1e-6  # Avoid log(0) issues

    # Perform numerical integration using trapezoidal rule
    delta_gamma = -R * T * np.trapz(Gamma_values / I_reference, I_reference)

    return delta_gamma

# Compute Δγ for the ionic strength range up to 2M (finite integral)
delta_gamma = compute_surface_tension_change(I_reference, Gamma_values_reference)


# Compute surface tension change for the reference ionic strength range
surface_tension_values_reference = -R * T * np.cumsum(Gamma_values_reference / I_reference) * (I_reference[1] - I_reference[0])



# Define different values of k for testing
k_values_extended = [0.03]
A_values_scaled =[2]
# Create a plot for surface tension with different k values (corrected scaling)
plt.figure(figsize=(8, 6))

# Plot unscaled surface tension values
plt.plot(I_reference, surface_tension_values_reference, marker='o', linestyle='-', label='Unscaled')

# Scale the x-axis values
I_scaled = I_reference * k_values_extended  # Compress or extend the figure by scaling the x-axis values
surface_tension_values_reference_scaled = surface_tension_values_reference*A_values_scaled
# Plot results, ensuring the x-axis properly reflects the scaled I values
plt.plot(I_scaled, surface_tension_values_reference_scaled , marker='o', linestyle='-', label=f'Scaled k = {k}', color='red')

# Configure plot
plt.xlabel('Ionic Strength (M)')
plt.xlim(0, 1)
plt.ylabel(r'$\gamma(I)$ (N/m)')
plt.title('Surface Tension vs Ionic Strength with and without Scaling')
plt.legend()
plt.grid()

# Show the plot
plt.show()

# Display computed surface tension change
delta_gamma


