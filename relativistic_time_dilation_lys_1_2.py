# relativistic_time_dilation_lys_1_2.py

import numpy as np
import matplotlib.pyplot as plt

# Layer 1: Geometric engine (General Theory of Relativity)
# Construction of the time-dilation tensor field around the “Gargantua” black hole.
# const and norm
c = 1 # light of speed
G = 1 # gravity const
rs = 1 # radius
# M = .5 # mass
dt_coord = .01 # const

r = np.linspace(1.1, 100, 500) # mesh

# calculate
z = np.sqrt(1 - rs / r)
dt_tau = dt_coord * z

# index nearest point
target_r = 5
idx = (np.abs(r - target_r)).argmin()


# viz of layer 1
plt.figure(figsize=(10, 6))
plt.plot(r, z, label='Coef dilation z(r)')
plt.axvline(x=1, color='r', linestyle='--', label='Event horizon (rs)')
plt.xlabel('Distance r (in units rs)')
plt.ylabel('Time pace z')
plt.title('Time distortion near Gargantua')
plt.grid(True)
plt.legend()
plt.show()


# Layer 2: Dynamic response
h = 1 # Planсk's const
w = 1 # sigma
Z = np.array([[1, 0], [0, -1]], complex) # Pauli's matrix
psi = np.array([1, 1], complex) / np.sqrt(2) # state vecctor
Hm = h * w / 2 * Z # turn around Z-axis

# func exp
def f_exp(time, psi):
    res_states = []
    res_rho = []
    res_trace = []
    gamma = .05

    for tau in time:
        exp_up = np.exp(-1j * (w / 2) * tau)
        exp_down = np.exp(1j * (w / 2) * tau)

        # evolution state
        psi_tau = np.array([psi[0] * exp_up, psi[1] * exp_down])
        res_states.append(psi_tau)

        # layer 3 and 4
        rho = np.outer(psi_tau, np.conj(psi_tau)) # add to density matrix
        m_trace = np.trace(rho) # matrix trace
        res_rho.append(rho)
        res_trace.append(m_trace)

        # noise
        decay = np.exp(-gamma * tau)
        rho[0, 1] *= decay
        rho[1, 0] *= decay

        # partitial trace
        psi_AB = (np.array([[1, 0, 0, 0]]) + np.array([[0, 0, 0, 1]])) / np.sqrt(2)
        rho_AB = np.outer(psi_AB, np.conj(psi_AB))
        tens = rho_AB.reshape(2, 2, 2, 2)
        rho_A = np.trace(tens, axis1=1, axis2=3)
    
    print(decay) # answer: 0.9995026300109277
    print(rho_A) # [[0.5 0. ] 
#                   [0.  0.5]]

    return np.array(res_states), np.array(res_rho), np.array(res_trace)

res_states, res_rho, res_trace = f_exp(dt_tau, psi)
print(res_trace[:5]) # answer: [1.+0.j 1.+0.j 1.+0.j 1.+0.j 1.+0.j]


# viz of layer 2
# 1. Extract phases from the quantum states
phases = np.angle(res_states[:, 0]) - np.angle(res_states[:, 1])

# 2. Visualization
plt.figure(figsize=(10, 6))

# Plotting the phase shift vs distance r
plt.plot(r, phases, color='cyan', linewidth=2, label='Quantum Phase Shift')

# Highlighting the Event Horizon
plt.axvline(x=rs, color='red', linestyle='--', label='Event Horizon (rs)')

# Labels and Title
plt.title('Relativistic Quantum Phase Shift near Gargantua', fontsize=14)
plt.xlabel('Distance from singularity r (in rs units)', fontsize=12)
plt.ylabel('Phase Difference (radians)', fontsize=12)

# Aesthetics
plt.grid(True, which='both', linestyle='--', alpha=0.5)
plt.legend()
plt.style.use('dark_background') # Using dark theme for a "space" feel

plt.show()