import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap

# Parameters
freq = 27.5e9               # Frequency (Hz)
c = 3e8
wavelength = c / freq
k = 2 * np.pi / wavelength

Nx, Ny = 20, 20             # RIS size
spacing = 0.35 * wavelength # Element spacing

# Feed geometry: centered on x, in +y, 30° above the surface
elev_deg = 30
elev = np.radians(elev_deg)
D = 0.25                    # Feed distance (m)

r_f = np.array([0.0, D * np.cos(elev), D * np.sin(elev)])  # Feed position
u0 = np.array([0.0, 0.0, 1.0])                             # Reflected beam (normal)

phi_on = np.pi               # ON phase (rad)
phi_off = -2 * np.pi            # OFF phase (rad)
delta_phi = 0.0            # Reference offset

# Helpers
def wrap_to_pi(a):
    return (a + np.pi) % (2*np.pi) - np.pi

def ang_dist(a, b):
    return wrap_to_pi(a - b)

# Coordinates
x_coords = np.linspace(-(Nx-1)/2, (Nx-1)/2, Nx) * spacing
y_coords = np.linspace(-(Ny-1)/2, (Ny-1)/2, Ny) * spacing

phi_cont = np.zeros((Ny, Nx))
phi_quant = np.zeros_like(phi_cont)
binary = np.zeros_like(phi_cont, dtype=int)

# Phase calculation (Eq. 1 + Eq. 2)
for iy, y in enumerate(y_coords):
    for ix, x in enumerate(x_coords):
        r_e = np.array([x, y, 0.0])
        term1 = k * np.linalg.norm(r_e - r_f)
        term2 = k * np.dot(u0, r_e)
        phi = (term1 - term2 + delta_phi) % (2 * np.pi)
        phi_cont[iy, ix] = phi

        d_on = abs(ang_dist(phi, phi_on))
        d_off = abs(ang_dist(phi, phi_off))
        if d_on <= d_off:
            phi_quant[iy, ix] = phi_on
            binary[iy, ix] = 1
        else:
            phi_quant[iy, ix] = phi_off
            binary[iy, ix] = 0

# Plots
phi_deg = np.degrees(phi_cont) % 360

plt.figure(figsize=(10,4))
ax1 = plt.subplot(1,2,1)
im1 = ax1.imshow(phi_deg, origin='lower', cmap='viridis', extent=[0, Nx, 0, Ny])
ax1.set_title('Continuous phase (deg)')
ax1.set_xlabel('x index')
ax1.set_ylabel('y index')
plt.colorbar(im1, ax=ax1, fraction=0.046, pad=0.04)

# Binary 1-bit phase map
cmap = ListedColormap(['#c0392b', '#1abc9c'])
ax2 = plt.subplot(1,2,2)
ax2.imshow(binary, origin='lower', cmap=cmap, extent=[0, Nx, 0, Ny])
ax2.set_title('1-bit phase map')
ax2.set_xlabel('x index')
ax2.set_ylabel('y index')
ax2.set_xticks([])
ax2.set_yticks([])

plt.tight_layout()
plt.show()

# ASCII pattern
print("\n□ = ON, ■ = OFF\n")
for row in binary[::-1]:
    print(''.join('□' if v==1 else '■' for v in row))

print(f"\nFeed position: {r_f} m (30° above, distance {D} m)")
print(f"ON: {binary.sum()}, OFF: {binary.size - binary.sum()} (total {binary.size})")
