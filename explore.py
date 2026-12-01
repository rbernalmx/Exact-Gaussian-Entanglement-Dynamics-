import numpy as np
from oscillator_entanglement import (ModelParameters, solve_dynamics,
    log_negativity_closed, target_entanglement, squeeze_coordinates, ermakov_invariant_x)

p = ModelParameters(epsilon=0.25, drive_nu=2.0, coupling=0.12)
T = 4*np.pi/p.drive_nu

# (1) Does chirp chi actually move E_N(T)? scan chi at a few xi
print("=== chirp effect on E_N(T), T=4pi/nu ===")
for xi in (0.7, 1.0, 1.5):
    row=[]
    for chi in (-0.4,-0.2,0.0,0.2,0.4):
        row.append(target_entanglement(p,T,xi,chirp=chi))
    print(f" xi={xi}: "+" ".join(f"{v:.4f}" for v in row), " (chi=-0.4..0.4)")

# 2D landscape min/max
xis=np.linspace(0.4,2.6,45); chis=np.linspace(-0.6,0.6,41)
Z=np.array([[target_entanglement(p,T,x,chirp=c) for x in xis] for c in chis])
print(f" 2D landscape: min={Z.min():.4f} at xi={xis[Z.min(0).argmin()]:.3f}; max={Z.max():.4f}")
print(f" at xi=1: E_N vs chi range: {Z[:,np.argmin(abs(xis-1))].min():.4f}..{Z[:,np.argmin(abs(xis-1))].max():.4f}")

# (2) angle mechanism along resonant trajectory: find time with small |r+-r-| but E_N>0
d = solve_dynamics(p,(0,30),n_points=6000,xi=1.4)
rp,tp = squeeze_coordinates(d.rho_plus,d.rhodot_plus,p.omega0)
rm,tm = squeeze_coordinates(d.rho_minus,d.rhodot_minus,p.omega0)
en = log_negativity_closed(d)
dr = np.abs(rp-rm); dth=np.abs(((tp-tm)+np.pi/2)%np.pi-np.pi/2)
# look where dr is tiny but EN sizeable
mask = (dr<0.02)&(en>0.1)
print("\n=== angle mechanism: times with |r+-r-|<0.02 but E_N>0.1 ===")
idx=np.where(mask)[0]
if len(idx):
    for i in idx[::max(1,len(idx)//6)][:6]:
        print(f" t={d.t[i]:6.2f} r+={rp[i]:.3f} r-={rm[i]:.3f} dr={dr[i]:.4f} 2dtheta={2*dth[i]:.3f} E_N={en[i]:.3f}")
else:
    print(" none found with that strict cut; loosening:")
    mask=(dr<0.05)&(en>0.2); idx=np.where(mask)[0]
    for i in idx[::max(1,len(idx)//6)][:6]:
        print(f" t={d.t[i]:6.2f} r+={rp[i]:.3f} r-={rm[i]:.3f} dr={dr[i]:.4f} 2dtheta={2*dth[i]:.3f} E_N={en[i]:.3f}")

# synthetic clean check of SU(1,1) formula: equal r, varying dtheta
print("\n=== synthetic: equal magnitude r, vary relative angle ===")
def X_su(rp,rm,dth): return 2*(np.cosh(2*rp)*np.cosh(2*rm)-np.cos(2*dth)*np.sinh(2*rp)*np.sinh(2*rm))
for dth in (0,0.25,0.5,np.pi/4,np.pi/2):
    x=X_su(0.5,0.5,dth); print(f" r+=r-=0.5, dtheta={dth:.3f}: X={x:.4f} E_N={0.5*np.arccosh(x/2):.4f}")
