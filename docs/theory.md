# Theoretical Background

## 1. Problem statement

The free-vibration eigenvalue problem for a non-uniform Euler-Bernoulli beam on a unit-length domain is:

$$\frac{d^2}{dx^2}\!\left[EI(x)\frac{d^2\varphi}{dx^2}\right] = \omega^2\,m(x)\,\varphi(x), \quad x \in [0,1]$$

where $EI(x)$ is the flexural rigidity, $m(x)$ the mass per unit length, $\omega^2$ the squared natural frequency (eigenvalue), and $\varphi(x)$ the mode shape (eigenfunction). The problem is self-adjoint with respect to the mass-weighted inner product $\langle f,g\rangle_m = \int_0^1 m\,f\,g\,dx$, guaranteeing real positive eigenvalues and orthogonal eigenfunctions.

---

## 2. Beam profiles

| Profile | $EI(x)$ | $m(x)$ | Analytical reference |
|---|---|---|---|
| Uniform | $1$ | $1$ | $\omega_n^2 = (n\pi)^4$ (SS); transcendental eq. (CF) |
| Tapered | $(1-0.4x)^4$ | $(1-0.4x)^2$ | FEM only ($n=150$ Hermite elements) |

The tapered profile represents a beam of constant width and linearly varying depth $h(x) \propto (1-0.4x)$, giving $EI \propto h^3$ and $m \propto h$.

---

## 3. Boundary conditions

**Simply-Supported (SS):**

$$\varphi(0)=0,\quad \varphi''(0)=0,\quad \varphi(1)=0,\quad \varphi''(1)=0$$

**Clamped-Free (CF):**

$$\varphi(0)=0,\quad \varphi'(0)=0,\quad \bigl[EI\varphi''\bigr]_{x=1}=0,\quad \frac{d}{dx}\bigl[EI\varphi''\bigr]_{x=1}=0$$

The last two (natural) boundary conditions for CF arise from the variational principle and are automatically satisfied at the minimum of the Rayleigh quotient — they require no explicit enforcement.

---

## 4. Rayleigh quotient formulation

### 4.1 Derivation

Multiplying the governing equation by $\varphi$ and integrating:

$$\int_0^1 \varphi\,\frac{d^2}{dx^2}\!\bigl[EI\varphi''\bigr]dx = \omega^2\int_0^1 m\varphi^2\,dx$$

Integrating the left side by parts twice:

$$\Bigl[\varphi\,(EI\varphi'')'\Bigr]_0^1 - \Bigl[\varphi'\,EI\varphi''\Bigr]_0^1 + \int_0^1 EI(\varphi'')^2\,dx = \omega^2\int_0^1 m\varphi^2\,dx$$

**For SS beams:** $\varphi(0)=\varphi(1)=0$ kills the first term; $EI(0)\varphi''(0)=EI(1)\varphi''(1)=0$ kills the second. Boundary terms vanish.

**For CF beams:** $\varphi(0)=0,\,\varphi'(0)=0$ kills both terms at $x=0$; the natural BCs $(EI\varphi'')'|_1=0$ and $EI(1)\varphi''(1)=0$ kill both terms at $x=1$. Boundary terms vanish.

The result is the **Euler-Bernoulli Rayleigh quotient**:

$$R[\varphi] = \frac{\displaystyle\int_0^1 EI(x)\,[\varphi''(x)]^2\,dx}{\displaystyle\int_0^1 m(x)\,\varphi^2(x)\,dx}$$

with $R[\varphi] \geq \omega_1^2$, equality holding when $\varphi = \varphi_1$.

### 4.2 Advantages over the strong form

The strong-form PDE residual loss requires:

$$\mathcal{L}_\text{SF} = \left\|\frac{d^2}{dx^2}[EI\hat\varphi''] - \omega^2 m\hat\varphi\right\|^2$$

which demands **4th-order autodiff** and requires $\omega^2$ as a trainable parameter. The Rayleigh quotient needs only **2nd-order autodiff**, eliminates $\omega^2$ as a variable (it is read off as the converged loss value), and has no trivial-solution risk.

---

## 5. Network architecture

### 5.1 Fourier feature embedding

The scalar input $x \in [0,1]$ is lifted to:

$$\boldsymbol{\gamma}(x) = \bigl[\cos(\pi x),\,\sin(\pi x),\,\cos(2\pi x),\,\sin(2\pi x),\,\ldots,\,\cos(B\pi x),\,\sin(B\pi x)\bigr] \in \mathbb{R}^{2B}$$

Frequencies $b_i = i\pi$ are chosen deterministically to match the wavenumbers of SS beam eigenfunctions $\sin(n\pi x)$. This directly addresses spectral bias by giving the MLP explicit high-frequency components up to mode $B$.

### 5.2 MLP backbone

Five hidden layers, 64 neurons each, `tanh` activation, Xavier initialisation. Input: $\boldsymbol{\gamma}(x) \in \mathbb{R}^{2B}$. Output: scalar $\mathcal{N}(x;\theta)$.

### 5.3 Hard BC ansatz

$$\tilde\varphi(x;\theta) = \Lambda(x)\cdot\mathcal{N}(x;\theta)$$

| BC | $\Lambda(x)$ | Essential BCs satisfied | Natural BCs |
|---|---|---|---|
| SS | $x(1-x)$ | $\varphi(0)=0,\;\varphi(1)=0$ | Via RQ minimisation |
| CF | $x^2$ | $\varphi(0)=0,\;\varphi'(0)=0$ | Via RQ minimisation |

---

## 6. Gram-Schmidt orthogonalisation

For mode $n$, given converged eigenfunctions $\{\varphi_1,\ldots,\varphi_{n-1}\}$:

**Step 1 — Project:**
$$c_k = \int_0^1 m(x)\,\tilde\varphi_n(x;\theta)\,\varphi_k(x)\,dx, \quad k=1,\ldots,n-1$$
$$\hat\varphi_n = \tilde\varphi_n - \sum_{k=1}^{n-1} c_k\,\varphi_k$$

**Step 2 — Normalise:**
$$Z_n = \left[\int_0^1 m(x)\,\hat\varphi_n^2\,dx\right]^{1/2}, \qquad \varphi_n = \hat\varphi_n / Z_n$$

All steps are differentiable; the gradient $\partial\mathcal{L}/\partial\theta$ flows through $Z_n$, through the projection coefficients $c_k$, and into the MLP weights. Two-pass Gram-Schmidt is used for numerical stability.

---

## 7. Loss function

After Step 2, the denominator of the Rayleigh quotient equals 1 by construction:

$$\mathcal{L}(\theta) = \int_0^1 EI(x)\,[\varphi_n''(x;\theta)]^2\,dx = R[\varphi_n(\cdot\,;\theta)]$$

This is the **only** loss term. No weights, no normalization penalty, no orthogonality penalty.

All integrals are approximated by $N_q = 200$-point Gauss-Legendre quadrature on $[0,1]$.

---

## 8. Training procedure

**Stage 1 — Adam:** 10,000 steps with cosine LR decay from $10^{-3}$ to $10^{-5}$, gradient clipping at 1.0.

**Stage 2 — L-BFGS:** Up to 3,000 iterations with strong Wolfe line search, history size 50. Polishes to high accuracy after Adam finds the basin.

**Frequency transfer:** Mode $n$ is initialised from the converged weights $\theta^*_{n-1}$ plus a small isotropic perturbation $\epsilon \sim 0.01\|\theta^*_{n-1}\|$. This leverages the fact that mode $n$ has one more oscillation than mode $n-1$, so the previous solution provides a warm start in a nearby region of parameter space.

---

## 9. Validation metrics

**Relative frequency error:**
$$\varepsilon_n^\omega = \frac{|\omega_{n,\text{pred}}^2 - \omega_{n,\text{ref}}^2|}{\omega_{n,\text{ref}}^2} \times 100\%$$

**Modal Assurance Criterion (MAC):**
$$\text{MAC}(\varphi_n^\text{pred}, \varphi_n^\text{ref}) = \frac{\left(\int_0^1 \varphi_n^\text{pred}\,\varphi_n^\text{ref}\,dx\right)^2}{\int_0^1 (\varphi_n^\text{pred})^2\,dx \cdot \int_0^1 (\varphi_n^\text{ref})^2\,dx} \in [0,1]$$

**$L^2$ relative mode error:**
$$\varepsilon_n^\varphi = \frac{\|\varphi_n^\text{pred} - \varphi_n^\text{ref}\|_{L^2}}{\|\varphi_n^\text{ref}\|_{L^2}} \times 100\%$$

Sign ambiguity is resolved by choosing the sign of $\varphi_n^\text{pred}$ that maximises the inner product with $\varphi_n^\text{ref}$.

**Publication thresholds:** $\varepsilon_n^\omega < 0.5\%$, MAC $> 0.999$, $\varepsilon_n^\varphi < 0.5\%$, correct zero-crossing count $n-1$.
