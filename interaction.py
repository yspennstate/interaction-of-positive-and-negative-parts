"""Interaction of the positive and negative parts for smoothed square waves.

f(x) = c s(Kx) on the circle.  With a(x) the mean over theta of the negative
part of s(theta)s(theta+x), the interaction divided by the squared norm is
int_0^{pi K} a(x) dx/x / mean(s^2).  K is taken even.
"""
import numpy as np
from scipy.special import digamma
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

T = 1 << 14
th = 2*np.pi*np.arange(T)/T
FR = np.fft.fftfreq(T, 1/T)

def square():
    c = np.zeros(T, complex)
    odd = (np.abs(FR) % 2 == 1)
    c[odd] = 2/(1j*np.pi*FR[odd])
    return c

def smoothed(n):
    """Square wave convolved with the Jackson kernel of degree at most n."""
    m = n//2 + 1
    fej = np.maximum(0, 1 - np.abs(np.arange(-m+1, m))/m)
    jac = np.convolve(fej, fej)
    d = 2*(m-1)
    jac = jac/jac[d]
    c = square()
    mult = np.zeros(T)
    mult[(np.arange(-d, d+1)) % T] = jac
    return np.real(np.fft.ifft(c*mult)*T)

def ramps(n):
    """Trapezoidal wave whose ramps have width 2/n."""
    x = np.minimum(th % np.pi, np.pi - th % np.pi)
    return np.where(th < np.pi, 1, -1)*np.minimum(1, n*x)

def corr(s):
    c = np.fft.fft(s)/T
    return np.real(np.fft.ifft(np.abs(c)**2)*T)

def neg(s):
    return 0.5*(corr(np.abs(s)) - corr(s))

def ratio(s, K):
    M = K//2
    a = neg(s)[1:]
    x = th[1:]/(2*np.pi)
    w = (digamma(x + M) - digamma(x))/(2*np.pi)
    return np.sum(a*w)*(2*np.pi/T)/np.mean(s*s)

if __name__ == "__main__":
    print("log10N  n   poly      diff_poly   n   sobolev   diff_sobolev")
    rows = []
    cacheP = {n: smoothed(n) for n in range(2, 161, 2)}
    cacheS = {n: ramps(n) for n in range(1, 81)}
    ds = {n: np.sqrt(np.mean(((np.roll(s, -1) - s)*T/(2*np.pi))**2)/np.mean(s*s)) for n, s in cacheS.items()}
    for e in (2, 3, 4, 6, 8, 12, 16, 24, 32, 48):
        N = 10.0**e
        L = np.log(N)
        bp = max((ratio(s, 2*max(1, int(N/n)//2) if N < 1e15 else 2.0*np.floor(N/n/2)), n)
                 for n, s in cacheP.items() if N/n >= 2)
        bs = max((ratio(s, 2.0*np.floor(N/ds[n]/2)), n) for n, s in cacheS.items() if N/ds[n] >= 2)
        dp = bp[0] - (0.5*L - 0.5*np.log(L))
        dd = bs[0] - (0.5*L - 0.25*np.log(L))
        rows.append((e, dp, dd, bp[0] - 0.5*L, bs[0] - 0.5*L))
        print(f"{e:6d} {bp[1]:3d} {bp[0]:9.4f} {dp:10.4f} {bs[1]:4d} {bs[0]:9.4f} {dd:10.4f}")
    r = np.array(rows)
    plt.rcParams.update({"font.size": 9, "font.family": "serif", "mathtext.fontset": "cm"})

    s = cacheP[14]
    fig, ax = plt.subplots(1, 2, figsize=(6.2, 2.1))
    ax[0].plot(th, s, "k-", lw=1.1, label=r"$s$")
    ax[0].plot(th, np.abs(s), "k--", lw=0.9, label=r"$|s|$")
    ax[0].set_xticks([0, np.pi, 2*np.pi], ["0", r"$\pi$", r"$2\pi$"]); ax[0].set_xlabel(r"$\theta$")
    ax[0].legend(frameon=False, loc="lower left")
    x2 = np.concatenate([th, th + 2*np.pi]); 
    tri = np.abs((x2 + np.pi) % (2*np.pi) - np.pi)/np.pi
    ax[1].plot(x2, tri, "k:", lw=1.0, label="square wave")
    ax[1].plot(x2, np.tile(neg(s), 2), "k-", lw=1.1, label=r"$a(x)$")
    ax[1].set_xticks([0, 2*np.pi, 4*np.pi], ["0", r"$2\pi$", r"$4\pi$"]); ax[1].set_xlabel(r"$x$")
    ax[1].set_ylim(0, 1.35)
    ax[1].legend(frameon=False, loc="upper center", ncol=2)
    fig.tight_layout(); fig.savefig("figures/wave.pdf"); plt.close(fig)

    fig, ax = plt.subplots(figsize=(4.6, 2.5))
    t = np.log(np.log(10.0**r[:, 0]))
    ax.plot(t, r[:, 3], "ko-", ms=3.5, lw=0.9, label="polynomials")
    ax.plot(t, r[:, 4], "ks--", ms=3.5, lw=0.9, mfc="white", label="Sobolev ball")
    ax.set_xlabel(r"$\log\log N$"); ax.set_ylabel(r"ratio minus $\frac{1}{2}\log N$")
    ax.legend(frameon=False)
    fig.tight_layout(); fig.savefig("figures/second_term.pdf"); plt.close(fig)

    fig, ax = plt.subplots(figsize=(4.8, 2.1))
    y = np.linspace(-1, 1, 600)
    f = np.tanh(9*(y - 0.1))*(1 + 0.05*np.cos(9*y))
    ax.plot(y, f, "k-", lw=1.2); ax.plot(y, np.abs(f), "k--", lw=0.8)
    ax.plot(y, 0.93 + 0.03*y, "k:", lw=1.1); ax.axhline(0, color="k", lw=0.5)
    q = y[np.where((f > 0.93/4) & (y > 0.1))[0][0]]
    ax.plot([0.1, q], [0, 0], "k-", lw=4, solid_capstyle="butt")
    ax.text((0.1+q)/2, -0.24, r"$I$", ha="center"); ax.text(-0.72, 0.62, r"$|f|$"); ax.text(-0.72, -0.82, r"$f$")
    ax.text(0.8, 0.66, r"$u$")
    for p, lab in ((-0.35, r"$x$"), (0.55, r"$x+z$")):
        ax.plot([p, p], [-0.06, 0.06], "k-", lw=0.8); ax.text(p, -0.28, lab, ha="center")
    ax.axis("off"); fig.tight_layout(); fig.savefig("figures/transition.pdf"); plt.close(fig)
