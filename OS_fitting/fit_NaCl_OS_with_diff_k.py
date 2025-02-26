import numpy as np
import matplotlib.pyplot as plt
from scipy import integrate
from scipy.interpolate import interp1d
from numpy import sqrt

# Define constants
e = 1.602e-19  # Elementary charge (C)
D = 80 * 8.854e-12  # Dielectric constant of water times permittivity of free space (F/m)
NA = 6.022e23  # Avogadro's number (mol^-1)
kB = 1.38e-23  # Boltzmann constant (J/K)
T = 298  # Temperature (K)
a = 1e-9  # Characteristic length (1 nm)
R = 8.314  # Gas constant (J/mol·K)
x_values = np.linspace(1e-10, 1e-8, 500)  # From 0.1 nm to 10 nm
ionic_strengths = [0.01, 0.1, 1.0]  # Low, medium, and high ionic strength

# Function to compute W(x)
def W_modified(x, kappa, e=e, D=D, a=a):
    prefactor = np.exp(kappa * a) / (1 + kappa * a)
    return prefactor * (e**2 / (4 * D * x)) * np.exp(-2 * kappa * x)

def W_modified2(x, kappa, e=e, D=D, a=a):
    #prefactor = np.exp(kappa * a) / (1 + kappa * a)
    #return prefactor * (e**2 / (4 * D * x)) * np.exp(-2 * kappa * x)
    prefactor = np.exp(kappa * a) / (1 + kappa * a)
    W_value = prefactor * (e**2 / (4 * D * x)) * np.exp(-2 * kappa * x)
    W_value = np.where(x < 5e-9, np.inf, W_value)  # Set W(x) to infinity for x < 6 nm
    return W_value

def plotWx():
    # plot for W(x) with different ionic strengths
    plt.figure(figsize=(8, 6))

    # Loop over different ionic strengths and plot W(x)
    for I in ionic_strengths:
        # Compute kappa from ionic strength
        kappa_squared = (8 * np.pi * NA * e**2 * I) / (D * kB * T)
        kappa = np.sqrt(kappa_squared)  # Debye screening parameter (1/m)
        
        # Compute W(x)
        W_values = W_modified(x_values, kappa)
        W_values2 = W_modified2(x_values, kappa)

        # Plot with label
        plt.plot(x_values * 1e9, W_values, label=rf'$I={I}$ M')
        plt.plot(x_values * 1e9, W_values2, label=rf'$I={I}$ M2')

    # Configure plot
    plt.xlabel('x (nm)')
    plt.ylabel('W(x) (J)')
    plt.title('Effect of Ionic Strength on $W(x)$')
    plt.legend(title="Ionic Strength")
    plt.grid()
    #plotWx()
plotWx()
# Define function for c(x)
def c_function(x, kappa, W_modified=W_modified, c=1.0, kB=kB, T=T):
    W_values = W_modified(x, kappa)
    return c * np.exp(-W_values / (kB * T))

def calculate_cx(W_modified=W_modified):
    # Loop over different ionic strengths and plot c(x)
    for I in ionic_strengths:
        # Compute kappa from ionic strength
        kappa_squared = (8 * np.pi * NA * e**2 * I) / (D * kB * T)
        kappa = np.sqrt(kappa_squared)  # Debye screening parameter (1/m)
        
        # Compute c(x)
        return c_function(x_values, kappa, W_modified)

def plotCx():
    # Create a plot
    plt.figure(figsize=(8, 6))

    # Loop over different ionic strengths and plot c(x)
    c_values = calculate_cx(W_modified=W_modified)
    c_values2 = calculate_cx(W_modified=W_modified2)

    # Plot with label
    plt.plot(x_values * 1e9, c_values, label=rf'$I={I}$ M')
    plt.plot(x_values * 1e9, c_values2, label=rf'$I={I}$ M2')

    # Configure plot
    plt.xlabel('x (nm)')
    plt.ylabel('c(x)')
    plt.title('Concentration Profile $c(x) = c \exp(-W(x) / k_B T)$')
    plt.legend(title="Ionic Strength")
    plt.grid()

    # Show the plot
    plt.show()    
# plotCx()

# Define a function to compute A with ionic strength I
def compute_A(I, c=1.0, W_modified=W_modified):
    if I == 0:
        return 0  # A(x) = 0 if I = 0
    
    # Compute kappa using ionic strength I
    kappa_squared = (8 * np.pi * NA * e**2 * I) / (D * kB * T)
    kappa = np.sqrt(kappa_squared)  # Debye screening parameter (1/m)

    # Perform integration up to 10 nm
    A_value, _ = integrate.quad(lambda x: c_function(x, kappa, W_modified, c) - c, 0, 10e-9)
    return A_value

# Define the reference ionic strength range
I_min = 0  # Minimum ionic strength (M)
I_max = 200   # Maximum ionic strength (M)
I_step = 0.2  # Fixed interval (M)
# Define different values of k for testing
k_values_extended = [0.009]
A_values_scaled =[9100]

# Read experimental data from text file
exp_data = np.loadtxt('NaCl_DH_exp.txt')
I_exp = exp_data[:, 0]
surface_tension_values_exp = exp_data[:, 1] - 72.4731
error_bars = exp_data[:, 2]

def plot_deficiency_function(I_reference, Gamma_values_reference, Gamma_values_reference2):
    # Create a plot for the deficiency function
    plt.figure(figsize=(8, 6))
    plt.plot(I_reference, Gamma_values_reference, marker='o', linestyle='-')
    plt.plot(I_reference, Gamma_values_reference2, marker='o', linestyle='-')
    plt.xlabel('Ionic Strength (M)')
    plt.ylabel(r'$\Gamma(I)$')
    plt.xlim(0,10)
    plt.title('Deficiency Function $\Gamma(I)$ vs Ionic Strength')
    plt.grid()
    plt.show()



# Perform numerical integration for surface tension change Δγ
def compute_surface_tension_change(I_reference, Gamma_values):
    # Ensure no division by zero by replacing 0 with a small number
    I_reference[0] = 1e-6  # Avoid log(0) issues

    # Perform numerical integration using trapezoidal rule
    delta_gamma = -R * T * np.trapz(Gamma_values / I_reference, I_reference)

    return delta_gamma

def calculate_surface_tension_reference(I_reference, Gamma_values_reference):
    # Compute Δγ for the ionic strength range up to 2M (finite integral)
    delta_gamma = compute_surface_tension_change(I_reference, Gamma_values_reference)

    # Compute surface tension change for the reference ionic strength range
    surface_tension_values_reference = -R * T * np.cumsum(Gamma_values_reference / I_reference) * (I_reference[1] - I_reference[0])
    return delta_gamma, surface_tension_values_reference

def scale_the_x_axis_values(I_reference, surface_tension_values_reference):
    # Scale the x-axis values
    I_scaled = I_reference * k_values_extended  # Compress or extend the figure by scaling the x-axis values
    surface_tension_values_reference_scaled = surface_tension_values_reference*A_values_scaled
    surface_tension_values_reference_scaled_with_linear = surface_tension_values_reference_scaled+1.792*I_scaled

    return I_scaled, surface_tension_values_reference_scaled, surface_tension_values_reference_scaled_with_linear

def plot_surface_tension_change():
    
    # Generate the ionic strength array with fixed intervals
    I_reference = np.arange(I_min, I_max + I_step, I_step)  # Ensures last value includes I_max

    # Compute Gamma values for the reference ionic strength range
    Gamma_values_reference = np.array([compute_A(I, W_modified=W_modified) for I in I_reference])
    Gamma_values_reference2 = np.array([compute_A(I, W_modified=W_modified2) for I in I_reference])

    plot_deficiency_function(I_reference, Gamma_values_reference, Gamma_values_reference2)
    
    delta_gamma, surface_tension_values_reference = calculate_surface_tension_reference(I_reference, Gamma_values_reference)
    delta_gamma2, surface_tension_values_reference2 = calculate_surface_tension_reference(I_reference, Gamma_values_reference2)

    
    # Create a plot for surface tension with different k values (corrected scaling)
    plt.figure(figsize=(8, 6))

    # Plot unscaled surface tension values
    plt.plot(I_reference, surface_tension_values_reference, marker='o', linestyle='-', label='Unscaled')
    plt.plot(I_reference, surface_tension_values_reference2, marker='o', linestyle='-', label='Unscaled')

    scale_the_x_axis_values(I_reference, surface_tension_values_reference)

    I_scaled, surface_tension_values_reference_scaled, surface_tension_values_reference_scaled_with_linear = scale_the_x_axis_values(I_reference, surface_tension_values_reference)
    I_scaled2, surface_tension_values_reference_scaled2, surface_tension_values_reference_scaled_with_linear2 = scale_the_x_axis_values(I_reference, surface_tension_values_reference2)
    # Plot results, ensuring the x-axis properly reflects the scaled I values
    plt.plot(I_scaled, surface_tension_values_reference_scaled, marker='o', linestyle='-', label=f'Scaled k = {k_values_extended}, Scaled A ={A_values_scaled}', color='red')
    plt.plot(I_scaled2, surface_tension_values_reference_scaled2, marker='o', linestyle='-', label=f'Scaled k = {k_values_extended}, Scaled A ={A_values_scaled}', color='green')
    #plt.plot(I_scaled, surface_tension_values_reference_scaled_with_linear , linestyle='-', label=f'Scaled k = {k_values_extended}, Scaled A ={A_values_scaled}', color='red')

    # plot image charge contribution from DH equation
    x_values_Im = np.linspace(0, 1, 500)
    surface_tension_values_im = 1.967*sqrt(x_values_Im )/(1+8.561*sqrt(x_values_Im ))
    surface_tension_values_im_with_linear=1.967*sqrt(x_values_Im )/(1+8.561*sqrt(x_values_Im ))+1.792*x_values_Im
    # Plot experimental data
    plt.plot(x_values_Im, surface_tension_values_im, marker='x', linestyle='--', label='Experimental Data', color='blue')
    #plt.plot(x_values_Im, surface_tension_values_im_with_linear, linestyle='--', label='Experimental_img_linear', color='blue')

    # Configure plot
    plt.xlabel('Ionic Strength (M)')
    plt.xlim(0, 0.1)
    plt.ylim(0, 0.2)
    plt.ylabel(r'$\gamma(I)$ (N/m)')
    plt.title('Surface Tension vs Ionic Strength with and without Scaling')
    plt.legend()
    plt.grid()

    # Show the plot
    plt.show()

    # Display computed surface tension change
    delta_gamma
    delta_gamma2

    plot_with_linear(I_scaled, surface_tension_values_reference_scaled_with_linear,
                     surface_tension_values_reference_scaled_with_linear2,
                     x_values_Im, surface_tension_values_im_with_linear)


def plot_with_linear(I_scaled, surface_tension_values_reference_scaled_with_linear, 
                     surface_tension_values_reference_scaled_with_linear2,
                     x_values_Im, surface_tension_values_im_with_linear):
    plt.plot(I_scaled, surface_tension_values_reference_scaled_with_linear , linestyle='-', label=f'Scaled k = {k_values_extended}, Scaled A ={A_values_scaled}', color='red')
    plt.plot(I_scaled, surface_tension_values_reference_scaled_with_linear2 , linestyle='-', label=f'Scaled k = {k_values_extended}, Scaled A ={A_values_scaled}', color='green')
    plt.errorbar(I_exp, surface_tension_values_exp, yerr=error_bars, fmt='o', ecolor='black', elinewidth=1.5, capsize=5, capthick=1.5, label='Experimental Data', color='black')    
    plt.plot(x_values_Im, surface_tension_values_im_with_linear, linestyle='--', label='Experimental_img_linear', color='blue')

    plt.xlabel('Ionic Strength (M)')
    plt.xlim(0, 0.06)
    plt.ylim(0, 0.4)
    plt.ylabel(r'$\gamma(I)$ (N/m)')
    plt.title('Surface Tension vs Ionic Strength ')
    plt.legend()
    plt.grid()


plot_surface_tension_change()