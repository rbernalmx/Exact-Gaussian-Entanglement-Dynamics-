"""N-oscillator extension: common stiffness modulation, fixed coupling matrix K.
Diagonalize K once, integrate N Ermakov equations, build the physical 2N x 2N
covariance matrix, and read off pairwise logarithmic negativities from the
reduced two-mode blocks (general mixed-state formula)."""
from __future__ import annotations
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
from scipy.integrate import solve_ivp
from oscillator_entanglement import mode_covariance, log_negativity_from_covariance

OUT = Path(__file__).resolve().parents[1] / "figures"

def omega_sq(t, omega0=1.0, eps=0.25, nu=2.0):
    return omega0**2 * (1.0 + eps*np.sin(nu*t))

def run_chain(N=3, lam=0.12, omega0=1.0, eps=0.25, nu=2.0, xi=1.4, chirp=0.0,
              t_end=16.0, n=2000):
    # nearest-neighbour chain coupling matrix K (zero diagonal)
    K = np.zeros((N,N))
    for i in range(N-1):
        K[i,i+1]=K[i+1,i]=lam
    mu, O = np.linalg.eigh(K)          # K = O diag(mu) O^T
    # separable physical-product input: identical normal-mode data at t=0
    rho0 = xi/np.sqrt(omega0); v0 = chirp/rho0
    y0 = np.empty(2*N)
    y0[0::2]=rho0; y0[1::2]=v0
    def rhs(t,y):
        rho=y[0::2]; v=y[1::2]
        Om2 = omega_sq(t,omega0,eps,nu)+mu
        dy=np.empty_like(y); dy[0::2]=v; dy[1::2]=rho**(-3)-Om2*rho
        return dy
    ts=np.linspace(0,t_end,n)
    sol=solve_ivp(rhs,(0,t_end),y0,t_eval=ts,method="DOP853",rtol=2e-10,atol=2e-12)
    rho=sol.y[0::2]; vel=sol.y[1::2]           # shape (N, n)
    # physical CM at each time; S maps normal->physical: x_i=sum_a O_ia Q_a
    en=np.zeros((N,N,n))
    for ti in range(n):
        sig_nm=np.zeros((2*N,2*N))
        for a in range(N):
            blk=mode_covariance(rho[a,ti],vel[a,ti])   # 2x2, hbar=1
            sig_nm[2*a:2*a+2,2*a:2*a+2]=blk
        S=np.zeros((2*N,2*N))
        for i in range(N):
            for a in range(N):
                S[2*i:2*i+2,2*a:2*a+2]=O[i,a]*np.eye(2)
        sig=S@sig_nm@S.T
        for i in range(N):
            for j in range(i+1,N):
                idx=[2*i,2*i+1,2*j,2*j+1]
                sub=sig[np.ix_(idx,idx)]
                en[i,j,ti]=log_negativity_from_covariance(sub,1.0)
    return ts, en

if __name__=="__main__":
    ts,en=run_chain()
    fig,ax=plt.subplots(figsize=(7.4,4.2))
    ax.plot(ts,en[0,1],color="#1d4ed8",lw=1.6,label=r"$(1,2)$ nearest")
    ax.plot(ts,en[1,2],color="#059669",lw=1.4,ls="--",label=r"$(2,3)$ nearest")
    ax.plot(ts,en[0,2],color="#b91c1c",lw=1.4,ls=":",label=r"$(1,3)$ next-nearest")
    ax.set(xlabel=r"$\omega_0 t$",ylabel=r"pairwise $E_{\mathcal{N}}$")
    ax.grid(alpha=0.25); ax.legend(frameon=False)
    ax.set_title(r"Three-oscillator chain: pairwise entanglement ($\nu=2\omega_0$, $\xi=1.4$)")
    fig.tight_layout()
    OUT.mkdir(parents=True,exist_ok=True)
    fig.savefig(OUT/"fig_network_n3.pdf",bbox_inches="tight")
    fig.savefig(OUT/"fig_network_n3.png",dpi=220,bbox_inches="tight")
    print("max pairwise E_N: (1,2)=%.3f (2,3)=%.3f (1,3)=%.3f"%(en[0,1].max(),en[1,2].max(),en[0,2].max()))
    print("E_N(0) all pairs (should be ~0):",[f"{en[i,j,0]:.2e}" for i in range(3) for j in range(i+1,3)])
