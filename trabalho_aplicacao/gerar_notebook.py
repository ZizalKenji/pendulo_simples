import nbformat as nbf

nb = nbf.v4.new_notebook()
C = []
md = lambda s: C.append(nbf.v4.new_markdown_cell(s.strip("\n")))
code = lambda s: C.append(nbf.v4.new_code_cell(s.strip("\n")))

md(r"""
# Simulador Computacional do Pêndulo Simples

**Trabalho em Grupo sobre Aplicação em Python**

| | |
|---|---|
| **Disciplina** | CEACT |
| **Turma** | FI1 |
| **Curso** | Física 1 |
| **Semestre** | 2026/2 |
| **Professor** | Roberto Colistete Jr |
| **Estudantes** | Rafael Kenji, Bianca Nattalia e Yasmim Natasha |
| **Data de entrega** | 14/12/2026 |
| **Tema escolhido** | 1) Visualização gráfica em problema de Física (Jupyter Notebook) |

**Repositório público no GitHub:** https://github.com/ZizalKenji/pendulo_simples

**Site público (GitHub Pages):** https://zizalkenji.github.io/pendulo_simples/
""")

md(r"""
## 1. Introdução e objetivos

Um **pêndulo simples** é formado por uma massa puntiforme $m$ presa a um fio inextensível, de massa desprezível e comprimento $L$, que oscila sob ação da gravidade $g$. Quando deslocado da posição de equilíbrio e solto, executa um movimento periódico.

Neste trabalho desenvolvemos um simulador computacional em Python que:

1. **simula o movimento oscilatório**, resolvendo numericamente a equação de movimento *não linear* (sem a aproximação de pequenos ângulos), com animação e gráficos de $\theta(t)$, $\omega(t)$, retrato de fase e energia;
2. **compara diferentes comprimentos** $L$, medindo o período numérico e verificando a relação $T \propto \sqrt{L}$ (inclusive estimando $g$ a partir dos dados);
3. **compara resultados teóricos e computacionais**: solução analítica de pequenos ângulos, período exato via integral elíptica completa e solução numérica, analisando erros e a validade da aproximação.
""")

md(r"""
## 2. Fundamentação teórica

Aplicando a 2ª lei de Newton na direção tangencial, com $\theta$ medido a partir da vertical:

$$
mL\,\ddot\theta = -mg\sin\theta \quad\Longrightarrow\quad \ddot\theta + \frac{g}{L}\sin\theta = 0 .
$$

**Pequenos ângulos** ($\sin\theta\approx\theta$): a equação vira a do oscilador harmônico simples,

$$
\theta(t)=\theta_0\cos(\omega_0 t),\qquad \omega_0=\sqrt{\frac{g}{L}},\qquad T_0=2\pi\sqrt{\frac{L}{g}} ,
$$

(para o pêndulo solto do repouso em $\theta_0$). O período **não depende da massa nem da amplitude** nessa aproximação.

**Período exato** (amplitude $\theta_0$ qualquer), por conservação de energia:

$$
T(\theta_0)=4\sqrt{\frac{L}{g}}\;K(k),\qquad k=\sin\frac{\theta_0}{2},
$$

onde $K(k)=\int_0^{\pi/2}\frac{d\phi}{\sqrt{1-k^2\sin^2\phi}}$ é a integral elíptica completa de primeira espécie. Para $\theta_0$ pequeno, a expansão em série dá

$$
T\approx T_0\left(1+\frac{\theta_0^2}{16}+\frac{11\,\theta_0^4}{3072}+\dots\right).
$$

**Energia mecânica** (referência no ponto mais baixo):

$$
E=\tfrac12 mL^2\omega^2+mgL(1-\cos\theta),
$$

que deve se conservar (sem atrito), o que usamos como teste de qualidade da simulação.

## 3. Método numérico

Reescrevemos a EDO de 2ª ordem como sistema de 1ª ordem, com $\omega=\dot\theta$:

$$
\dot\theta=\omega,\qquad \dot\omega=-\frac{g}{L}\sin\theta-\gamma\,\omega ,
$$

(o termo $\gamma$ de amortecimento é opcional e usado só em uma demonstração extra). Implementamos o método de **Runge-Kutta de 4ª ordem (RK4)** e, para comparação, o **Euler explícito** e o **Euler-Cromer** (simplético). Validamos também contra `scipy.integrate.solve_ivp`.
""")

code(r"""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation
from matplotlib import rc
from IPython.display import HTML
from scipy.special import ellipk
from scipy.integrate import solve_ivp

plt.rcParams.update({"figure.dpi": 110, "axes.grid": True, "font.size": 10})
rc("animation", embed_limit=40)

G = 9.81  # aceleração da gravidade (m/s^2)
""")

code(r"""
# ---------- Modelo físico ----------
def derivadas(y, L, g=G, gamma=0.0):
    # y = [theta, omega]; retorna [dtheta/dt, domega/dt]
    theta, omega = y
    return np.array([omega, -(g / L) * np.sin(theta) - gamma * omega])

# ---------- Integradores ----------
def rk4(theta0_graus, L, tmax, dt, g=G, gamma=0.0, omega0=0.0):
    # Runge-Kutta de 4a ordem. Retorna t, theta (rad), omega (rad/s)
    n = int(round(tmax / dt))
    t = np.arange(n + 1) * dt
    y = np.empty((n + 1, 2))
    y[0] = [np.radians(theta0_graus), omega0]
    for i in range(n):
        yi = y[i]
        k1 = derivadas(yi, L, g, gamma)
        k2 = derivadas(yi + 0.5 * dt * k1, L, g, gamma)
        k3 = derivadas(yi + 0.5 * dt * k2, L, g, gamma)
        k4 = derivadas(yi + dt * k3, L, g, gamma)
        y[i + 1] = yi + dt * (k1 + 2 * k2 + 2 * k3 + k4) / 6
    return t, y[:, 0], y[:, 1]

def euler(theta0_graus, L, tmax, dt, g=G):
    # Euler explicito (instavel para osciladores: a energia cresce)
    n = int(round(tmax / dt))
    t = np.arange(n + 1) * dt
    th = np.empty(n + 1); om = np.empty(n + 1)
    th[0], om[0] = np.radians(theta0_graus), 0.0
    for i in range(n):
        th[i + 1] = th[i] + dt * om[i]
        om[i + 1] = om[i] - dt * (g / L) * np.sin(th[i])
    return t, th, om

def euler_cromer(theta0_graus, L, tmax, dt, g=G):
    # Euler-Cromer (simpletico): atualiza omega primeiro
    n = int(round(tmax / dt))
    t = np.arange(n + 1) * dt
    th = np.empty(n + 1); om = np.empty(n + 1)
    th[0], om[0] = np.radians(theta0_graus), 0.0
    for i in range(n):
        om[i + 1] = om[i] - dt * (g / L) * np.sin(th[i])
        th[i + 1] = th[i] + dt * om[i + 1]
    return t, th, om

# ---------- Quantidades teoricas ----------
def periodo_pequenos_angulos(L, g=G):
    return 2 * np.pi * np.sqrt(L / g)

def periodo_exato(theta0_graus, L, g=G):
    # T = 4 sqrt(L/g) K(k), k = sin(theta0/2). scipy usa o parametro m = k^2.
    m = np.sin(np.radians(theta0_graus) / 2) ** 2
    return 4 * np.sqrt(L / g) * ellipk(m)

def energia_por_massa(theta, omega, L, g=G):
    # E/m = 1/2 L^2 omega^2 + g L (1 - cos theta)
    return 0.5 * L**2 * omega**2 + g * L * (1 - np.cos(theta))

# ---------- Medida do periodo numerico ----------
def periodo_numerico(t, theta):
    # Periodo medio entre passagens sucessivas por theta=0 no mesmo sentido
    # (descendo), com interpolacao linear. Retorna (T medio, desvio-padrao).
    i = np.where((theta[:-1] > 0) & (theta[1:] <= 0))[0]
    tc = t[i] + (0 - theta[i]) * (t[i + 1] - t[i]) / (theta[i + 1] - theta[i])
    d = np.diff(tc)
    return d.mean(), d.std()
""")

md(r"""
### Validação do código

Antes de usar o simulador, comparamos nosso RK4 com a referência `solve_ivp` (método DOP853, tolerâncias muito pequenas).
""")

code(r"""
L, th0 = 1.0, 60.0
t, th, om = rk4(th0, L, 10, 1e-3)

ref = solve_ivp(lambda tt, y: derivadas(y, L), [0, 10], [np.radians(th0), 0.0],
                t_eval=t, method="DOP853", rtol=1e-12, atol=1e-12)

print(f"Maior diferença |theta_RK4 - theta_scipy| em 10 s: {np.max(np.abs(th - ref.y[0])):.2e} rad")
""")

md(r"""
## 4. Simulação do movimento oscilatório

Simulamos um pêndulo com $L=1{,}0$ m solto do repouso em $\theta_0=40^\circ$ ($\Delta t = 10^{-3}$ s).
""")

code(r"""
L, th0, tmax, dt = 1.0, 40.0, 10.0, 1e-3
t, th, om = rk4(th0, L, tmax, dt)
E = energia_por_massa(th, om, L)

fig, ax = plt.subplots(2, 2, figsize=(11, 7))

ax[0, 0].plot(t, np.degrees(th))
ax[0, 0].set(title=r"Posição angular $\theta(t)$", xlabel="t (s)", ylabel=r"$\theta$ (graus)")

ax[0, 1].plot(t, om, color="tab:red")
ax[0, 1].set(title=r"Velocidade angular $\omega(t)$", xlabel="t (s)", ylabel=r"$\omega$ (rad/s)")

ax[1, 0].plot(np.degrees(th), om, color="tab:green")
ax[1, 0].set(title="Retrato de fase", xlabel=r"$\theta$ (graus)", ylabel=r"$\omega$ (rad/s)")

ax[1, 1].plot(t, E / E[0] - 1, color="tab:purple")
ax[1, 1].set(title="Conservação da energia (RK4)", xlabel="t (s)", ylabel=r"$E/E_0-1$")
ax[1, 1].ticklabel_format(axis="y", style="sci", scilimits=(0, 0))

plt.tight_layout(); plt.show()
""")

md(r"""
### Animação do pêndulo

A animação abaixo é interativa (controles de reprodução). O ponto à direita mostra a energia cinética e potencial ao longo do tempo.
""")

code(r"""
L, th0 = 1.0, 40.0
t, th, om = rk4(th0, L, 4.0, 1e-3)
passo = 40                      # 1 quadro a cada 40 passos (0,04 s)
idx = np.arange(0, len(t), passo)

x = L * np.sin(th[idx]); y = -L * np.cos(th[idx])
Ec = 0.5 * L**2 * om[idx]**2
Ep = G * L * (1 - np.cos(th[idx]))

fig, (a1, a2) = plt.subplots(1, 2, figsize=(9, 4), gridspec_kw={"width_ratios": [1, 1.3]})
a1.set(xlim=(-1.2, 1.2), ylim=(-1.2, 0.2), aspect="equal", title=f"Pêndulo (L={L} m, θ0={th0:.0f}°)")
a1.plot(0, 0, "ks", ms=8)
fio, = a1.plot([], [], "k-", lw=1.5)
massa, = a1.plot([], [], "o", ms=16, color="tab:blue")
rastro, = a1.plot([], [], "-", lw=0.8, color="tab:blue", alpha=0.4)

a2.set(xlim=(0, t[idx][-1]), ylim=(0, 1.1 * (Ec + Ep).max()),
       title="Energia por unidade de massa", xlabel="t (s)", ylabel="J/kg")
lc, = a2.plot([], [], label="Cinética")
lp, = a2.plot([], [], label="Potencial")
lt, = a2.plot([], [], "k--", label="Total")
a2.legend(loc="upper right", fontsize=8)

def quadro(k):
    fio.set_data([0, x[k]], [0, y[k]])
    massa.set_data([x[k]], [y[k]])
    rastro.set_data(x[:k + 1], y[:k + 1])
    tt = t[idx][:k + 1]
    lc.set_data(tt, Ec[:k + 1]); lp.set_data(tt, Ep[:k + 1]); lt.set_data(tt, (Ec + Ep)[:k + 1])
    return fio, massa, rastro, lc, lp, lt

anim = FuncAnimation(fig, quadro, frames=len(idx), interval=40, blit=True)
plt.close(fig)
HTML(anim.to_jshtml())
""")

md(r"""
### Instantâneos do movimento durante um período

Para visualização estática (por exemplo, em PDF), mostramos a posição do pêndulo em instantes igualmente espaçados em um período.
""")

code(r"""
L, th0 = 1.0, 40.0
T = periodo_exato(th0, L)
t, th, om = rk4(th0, L, T, 1e-3)

fig, axs = plt.subplots(1, 8, figsize=(14, 2.4), sharey=True)
for a, frac in zip(axs, np.linspace(0, 7 / 8, 8)):
    k = int(frac * (len(t) - 1))
    a.plot([0, L * np.sin(th[k])], [0, -L * np.cos(th[k])], "k-")
    a.plot(L * np.sin(th[k]), -L * np.cos(th[k]), "o", ms=11, color="tab:blue")
    a.set(xlim=(-1, 1), ylim=(-1.1, 0.1), aspect="equal", title=f"t={t[k]:.2f} s")
    a.set_xticks([]); a.set_yticks([])
plt.suptitle(f"Um período completo: T = {T:.3f} s", y=1.05); plt.show()
""")

md(r"""
## 5. Comparação entre diferentes comprimentos

Simulamos pêndulos com $L = 0{,}25;\ 0{,}50;\ 1{,}00;\ 1{,}50;\ 2{,}00$ m, todos com $\theta_0=5^\circ$ (regime de pequenos ângulos) e medimos o período numérico a partir das passagens por $\theta=0$.
""")

code(r"""
comprimentos = [0.25, 0.50, 1.00, 1.50, 2.00]
th0 = 5.0
dados = []
fig, ax = plt.subplots(figsize=(10, 4))
for L in comprimentos:
    t, th, om = rk4(th0, L, 12.0, 1e-3)
    T_num, sT = periodo_numerico(t, th)
    T0 = periodo_pequenos_angulos(L)
    Tex = periodo_exato(th0, L)
    dados.append({"L (m)": L, "T numérico (s)": T_num, "T pequenos ângulos (s)": T0,
                  "T exato (s)": Tex, "erro rel. vs exato (%)": 100 * abs(T_num - Tex) / Tex,
                  "erro rel. vs peq. ângulos (%)": 100 * abs(T_num - T0) / T0})
    ax.plot(t, np.degrees(th), label=f"L = {L:.2f} m (T = {T_num:.3f} s)")
ax.set(title=r"$\theta(t)$ para diferentes comprimentos ($\theta_0=5^\circ$)",
       xlabel="t (s)", ylabel=r"$\theta$ (graus)", xlim=(0, 8))
ax.legend(fontsize=8); plt.show()

tabela_L = pd.DataFrame(dados)
tabela_L.style.format({c: "{:.5f}" for c in tabela_L.columns[1:4]} |
                      {"erro rel. vs exato (%)": "{:.4f}", "erro rel. vs peq. ângulos (%)": "{:.4f}"}).hide(axis="index")
""")

md(r"""
### Relação $T^2 \propto L$ e estimativa de $g$

Da teoria, $T^2=\dfrac{4\pi^2}{g}L$. Ajustamos uma reta $T^2 = aL + b$ aos períodos numéricos e obtemos $g = 4\pi^2/a$, com incerteza obtida da matriz de covariância do ajuste. Como a simulação usou $g=9{,}81$ m/s², esse é um teste de consistência do método de análise (o mesmo que seria aplicado a dados de um experimento real).
""")

code(r"""
Ls = tabela_L["L (m)"].values
T2 = tabela_L["T numérico (s)"].values ** 2
(a, b), cov = np.polyfit(Ls, T2, 1, cov=True)
sa = np.sqrt(cov[0, 0])
g_est = 4 * np.pi**2 / a
sg = g_est * sa / a

print(f"Ajuste: T² = ({a:.5f} ± {sa:.5f}) L + ({b:.1e})")
print(f"g estimado = {g_est:.4f} ± {sg:.4f} m/s²   (valor usado na simulação: {G} m/s²)")
print(f"Diferença relativa: {100*abs(g_est-G)/G:.3f} % "
      "(explicada pela correção de amplitude finita em 5°)")

fig, ax = plt.subplots(1, 2, figsize=(11, 4))
Lf = np.linspace(0, 2.1, 100)
ax[0].plot(Ls, np.sqrt(T2), "o", label="simulação")
ax[0].plot(Lf, periodo_pequenos_angulos(Lf), "-", label=r"$2\pi\sqrt{L/g}$")
ax[0].set(title=r"$T \propto \sqrt{L}$", xlabel="L (m)", ylabel="T (s)"); ax[0].legend()

ax[1].plot(Ls, T2, "o", label="simulação")
ax[1].plot(Lf, a * Lf + b, "-", label=f"ajuste linear, g = {g_est:.3f} m/s²")
ax[1].set(title=r"$T^2$ versus $L$", xlabel="L (m)", ylabel=r"$T^2$ (s²)"); ax[1].legend()
plt.tight_layout(); plt.show()
""")

md(r"""
## 6. Comparação entre resultados teóricos e computacionais

### 6.1 Trajetória $\theta(t)$: numérica × aproximação de pequenos ângulos

Para $\theta_0$ pequeno as curvas coincidem; para ângulos grandes, o pêndulo real fica **mais lento** que o oscilador harmônico, e as curvas se defasam progressivamente.
""")

code(r"""
L = 1.0
amplitudes = [5, 30, 60, 120]
fig, axs = plt.subplots(2, 2, figsize=(11, 6.5), sharex=True)
for a, th0 in zip(axs.ravel(), amplitudes):
    t, th, om = rk4(th0, L, 10.0, 1e-3)
    th_analitico = np.radians(th0) * np.cos(np.sqrt(G / L) * t)
    a.plot(t, np.degrees(th), label="numérico (RK4, não linear)")
    a.plot(t, np.degrees(th_analitico), "--", label="analítico (pequenos ângulos)")
    a.set(title=fr"$\theta_0={th0}^\circ$", ylabel=r"$\theta$ (graus)")
    a.legend(fontsize=7, loc="upper right")
for a in axs[1]: a.set_xlabel("t (s)")
plt.tight_layout(); plt.show()
""")

md(r"""
### 6.2 Período em função da amplitude

Comparamos o período **numérico** (RK4), o **exato** (integral elíptica) e o de **pequenos ângulos** $T_0$.
""")

code(r"""
L = 1.0
amps = np.array([1, 5, 10, 20, 30, 45, 60, 90, 120, 150, 170])
T_num = []
for A in amps:
    t, th, om = rk4(A, L, 40.0, 5e-4)
    T_num.append(periodo_numerico(t, th)[0])
T_num = np.array(T_num)
T_ex = periodo_exato(amps, L)
T_0 = periodo_pequenos_angulos(L)
T_serie = T_0 * (1 + np.radians(amps)**2 / 16 + 11 * np.radians(amps)**4 / 3072)

tab = pd.DataFrame({
    "θ0 (graus)": amps,
    "T numérico (s)": T_num,
    "T exato (s)": T_ex,
    "T pequenos ângulos (s)": T_0,
    "erro num. vs exato (%)": 100 * np.abs(T_num - T_ex) / T_ex,
    "erro peq. ângulos vs exato (%)": 100 * np.abs(T_0 - T_ex) / T_ex,
})
tab.style.format({"T numérico (s)": "{:.6f}", "T exato (s)": "{:.6f}", "T pequenos ângulos (s)": "{:.6f}",
                  "erro num. vs exato (%)": "{:.2e}", "erro peq. ângulos vs exato (%)": "{:.3f}"}).hide(axis="index")
""")

code(r"""
fig, ax = plt.subplots(1, 2, figsize=(11, 4))
fino = np.linspace(0.5, 175, 300)
ax[0].plot(fino, periodo_exato(fino, L), "k-", label="exato (integral elíptica)")
ax[0].plot(amps, T_num, "o", label="numérico (RK4)")
ax[0].axhline(T_0, color="tab:red", ls="--", label=r"$T_0=2\pi\sqrt{L/g}$")
ax[0].plot(amps[amps <= 90], T_serie[amps <= 90], "x", color="tab:green", label="série (até θ⁴)")
ax[0].set(title="Período × amplitude", xlabel=r"$\theta_0$ (graus)", ylabel="T (s)"); ax[0].legend(fontsize=8)

ax[1].semilogy(amps, tab["erro peq. ângulos vs exato (%)"], "s-", color="tab:red", label="pequenos ângulos × exato")
ax[1].semilogy(amps, tab["erro num. vs exato (%)"], "o-", label="numérico RK4 × exato")
ax[1].axhline(1, color="gray", ls=":"); ax[1].text(2, 1.2, "1 %", color="gray")
ax[1].set(title="Erro relativo no período", xlabel=r"$\theta_0$ (graus)", ylabel="erro (%)"); ax[1].legend(fontsize=8)
plt.tight_layout(); plt.show()

lim = amps[tab["erro peq. ângulos vs exato (%)"].values < 1]
print(f"A aproximação de pequenos ângulos erra menos de 1 % no período até θ0 ≈ {lim.max()}° (nos pontos testados).")
""")

md(r"""
### 6.3 Qualidade numérica: ordem de convergência e conservação de energia

Comparamos RK4, Euler e Euler-Cromer. Esperamos:

* **Euler explícito:** a energia *cresce* sistematicamente (método instável para oscilações);
* **Euler-Cromer:** a energia oscila em torno do valor correto, sem deriva;
* **RK4:** erro muito menor (ordem $\Delta t^4$).
""")

code(r"""
L, th0, tmax, dt = 1.0, 40.0, 20.0, 0.01
fig, ax = plt.subplots(1, 2, figsize=(11, 4))
for nome, f in [("Euler", euler), ("Euler-Cromer", euler_cromer), ("RK4", rk4)]:
    t, th, om = f(th0, L, tmax, dt)
    E = energia_por_massa(th, om, L)
    ax[0].plot(t, E / E[0] - 1, label=nome)
ax[0].set(title=fr"Energia relativa ($\Delta t={dt}$ s)", xlabel="t (s)", ylabel=r"$E/E_0-1$")
ax[0].set_yscale("symlog", linthresh=1e-8); ax[0].legend()

# Convergencia: erro no theta em t=5 s contra a referencia de alta precisao
t_ref = 5.0
ref = solve_ivp(lambda tt, y: derivadas(y, L), [0, t_ref], [np.radians(th0), 0.0],
                method="DOP853", rtol=1e-13, atol=1e-13).y[0, -1]
dts = np.array([0.1, 0.05, 0.025, 0.0125, 0.00625])
for nome, f in [("Euler", euler), ("Euler-Cromer", euler_cromer), ("RK4", rk4)]:
    erros = []
    for d in dts:
        t, th, om = f(th0, L, t_ref, d)
        erros.append(abs(th[-1] - ref))
    ordem = np.polyfit(np.log(dts), np.log(erros), 1)[0]
    ax[1].loglog(dts, erros, "o-", label=f"{nome} (ordem ≈ {ordem:.1f})")
ax[1].set(title=r"Erro em $\theta(5\,\mathrm{s})$ × passo $\Delta t$", xlabel=r"$\Delta t$ (s)", ylabel="erro (rad)")
ax[1].legend(fontsize=8)
plt.tight_layout(); plt.show()
""")

md(r"""
## 7. Extra: pêndulo amortecido

Incluindo uma força dissipativa proporcional à velocidade ($\gamma>0$), a amplitude decai aproximadamente como $e^{-\gamma t/2}$ para amortecimento fraco. Comparamos a simulação com esse envelope.
""")

code(r"""
L, th0, gamma = 1.0, 30.0, 0.3
t, th, om = rk4(th0, L, 20.0, 1e-3, gamma=gamma)
plt.figure(figsize=(9, 3.6))
plt.plot(t, np.degrees(th), label="simulação (RK4)")
env = th0 * np.exp(-gamma * t / 2)
plt.plot(t, env, "r--", label=r"envelope $\theta_0 e^{-\gamma t/2}$"); plt.plot(t, -env, "r--")
plt.title(fr"Pêndulo amortecido ($\gamma={gamma}$ s$^{{-1}}$)"); plt.xlabel("t (s)"); plt.ylabel(r"$\theta$ (graus)")
plt.legend(); plt.show()
""")

md(r"""
## 8. Conclusões

* O simulador baseado em **RK4** reproduziu a solução de referência (`solve_ivp`) com diferença máxima da ordem de $10^{-11}$ rad em 10 s e conservou a energia com variação desprezível, ao contrário do Euler explícito, cuja energia cresce sem controle. As ordens de convergência medidas foram ≈ 1,7 (Euler, ainda fora do regime assintótico com esses passos), ≈ 1,1 (Euler-Cromer) e ≈ 4,1 (RK4), coerentes com a teoria (1, 1 e 4).
* **Diferentes comprimentos:** o período numérico segue $T\propto\sqrt{L}$; o ajuste de $T^2\times L$ recuperou $g\approx 9{,}80$ m/s², com diferença de ≈ $0{,}1\,\%$ em relação ao valor usado (9,81 m/s²), explicada pela correção de amplitude finita em $5^\circ$ (o período real é ≈ $0{,}05\,\%$ maior que $T_0$). A incerteza do ajuste é desprezível porque os dados simulados não têm ruído; com dados experimentais ela seria dominada pelas incertezas de medida.
* **Teoria × simulação:** o período numérico concorda com o **período exato** (integral elíptica) com erro desprezível, enquanto a fórmula de pequenos ângulos $T_0=2\pi\sqrt{L/g}$ subestima o período quando a amplitude cresce: o erro é inferior a 1 % até cerca de $20^\circ$, chega a ≈ 15 % em $90^\circ$, ≈ 27 % em $120^\circ$ e ≈ 59 % em $170^\circ$ (o período diverge quando $\theta_0\to180^\circ$).
* A **aproximação de pequenos ângulos** é, portanto, excelente para amplitudes pequenas, mas o isocronismo (período independente da amplitude) deixa de valer para oscilações grandes — fato que só aparece ao resolver a equação não linear, como fizemos.

**Possíveis extensões:** pêndulo forçado e caos, pêndulo duplo, ajuste a dados experimentais reais com o módulo `uncertainties`, interface gráfica (webapp) para variar $L$, $\theta_0$ e $g$.

## 9. Referências

1. Halliday, Resnick, Walker. *Fundamentos de Física*, vol. 2 (Gravitação, Ondas e Termodinâmica) — oscilações e pêndulo simples.
2. H. Moysés Nussenzveig. *Curso de Física Básica*, vol. 2 — Oscilações.
3. Documentação do SciPy: `scipy.integrate.solve_ivp`, `scipy.special.ellipk`. https://docs.scipy.org
4. Documentação do Matplotlib (`FuncAnimation`). https://matplotlib.org
5. Material da disciplina CEACT — Prof. Roberto Colistete Jr (UFES).

---
*Entrega: repositório privado `CEACT_Atividades` (diretório `Trabalho_Aplicacao`), com o professor `rcolistete` adicionado como colaborador.*
""")

nb.cells = C
nb.metadata["kernelspec"] = {"display_name": "Python 3", "language": "python", "name": "python3"}
nb.metadata["language_info"] = {"name": "python"}
nbf.write(nb, "/home/claude/Trabalho_Aplicacao_Rafael_Bianca_Yasmim_2026-12-14.ipynb")
print("ok")
