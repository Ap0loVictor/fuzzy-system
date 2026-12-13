"""
Controle da vazão de saída de uma caldeira
=========================================================================

Entradas : Temperatura T ∈ [800, 1200] °C  e  Pressão P ∈ [4, 12] atm
Saída    : Vazão V ∈ [0, 3] m³/s

Dois sistemas implementados "do zero" (somente NumPy, sem toolbox fuzzy):

  Sistema 1 – Mamdani : E = mínimo, implicação = mínimo, agregação = máximo,
                        defuzzificação = Centro de Gravidade (centroide).
  Sistema 2 – Sugeno  : ordem zero (consequentes singleton), E = mínimo,
                        saída = média ponderada pelos graus de ativação.

Ambos usam EXATAMENTE as funções de pertinência e a base de 9 regras do enunciado.

Variações para as análises (itens f, g):
  * conectivo E : 'min' (original), 'prod' (produto), 'hamacher', 'lukasiewicz'
  * defuzz. Mamdani : 'centroid' (original), 'bisector', 'mom', 'som', 'lom'
  * defuzz. Sugeno  : 'wavg' (original), 'wta' (winner-takes-all)

Uso:  python fuzzy_caldeira.py      -> gera figuras em ./figs e results.json
"""
import json
import os
import numpy as np

# ----------------------------------------------------------------------------
# 1. FUNÇÕES DE PERTINÊNCIA
# ----------------------------------------------------------------------------
def trapmf(x, a, b, c, d):
    """Trapezoidal (a,b,c,d). Aceita ombros verticais (a==b ou c==d)."""
    x = np.asarray(x, dtype=float)
    rise = (x - a) / (b - a) if b > a else np.where(x >= a, 1.0, 0.0)
    fall = (d - x) / (d - c) if d > c else np.where(x <= d, 1.0, 0.0)
    return np.clip(np.minimum(rise, fall), 0.0, 1.0)


def trimf(x, a, b, c):
    """Triangular (a,b,c) = trapezoidal com topo de largura nula."""
    return trapmf(x, a, b, b, c)


def gaussmf(x, c, sigma):
    """Gaussiana  μ(x) = exp(-(x-c)² / (2σ²))."""
    x = np.asarray(x, dtype=float)
    return np.exp(-((x - c) ** 2) / (2.0 * sigma ** 2))


# --- Temperatura -------------------------------------------------------------
T_UNIV = (800.0, 1200.0)
T_TERMS = ["Baixa", "Média", "Alta"]


def mu_temperatura(T):
    """Retorna array (N,3): pertinências Baixa, Média, Alta."""
    T = np.asarray(T, dtype=float)
    return np.stack([trapmf(T, 800, 800, 850, 900),
                     trimf(T, 850, 950, 1050),
                     trapmf(T, 1000, 1050, 1200, 1200)], axis=-1)


# --- Pressão -----------------------------------------------------------------
P_UNIV = (4.0, 12.0)
P_TERMS = ["Baixa", "Média", "Alta"]


def mu_pressao(P):
    P = np.asarray(P, dtype=float)
    return np.stack([gaussmf(P, 4, 1.0), gaussmf(P, 8, 1.5), gaussmf(P, 12, 1.0)], axis=-1)


# --- Vazão (saída) -----------------------------------------------------------
V_UNIV = (0.0, 3.0)
V_TERMS = ["Baixa", "Média-Baixa", "Média", "Média-Alta", "Alta"]
V_PARAMS = [("trap", (0.0, 0.0, 0.5, 0.8)),
            ("tri", (0.5, 0.9, 1.3)),
            ("tri", (1.0, 1.5, 2.0)),
            ("tri", (1.7, 2.2, 2.6)),
            ("trap", (2.3, 2.6, 3.0, 3.0))]


def mu_vazao_termo(k, y):
    kind, p = V_PARAMS[k]
    return trapmf(y, *p) if kind == "trap" else trimf(y, *p)


# Singletons usados pelo Sugeno: centro do núcleo (platô) de cada termo de saída
SUGENO_Z = np.array([0.25, 0.9, 1.5, 2.2, 2.8])

# ----------------------------------------------------------------------------
# 2. BASE DE REGRAS  (linha = Temperatura, coluna = Pressão, valor = termo de V)
#    índices V: 0 Baixa, 1 Média-Baixa, 2 Média, 3 Média-Alta, 4 Alta
# ----------------------------------------------------------------------------
RULES = np.array([[0, 1, 2],     # T Baixa : R1 R2 R3
                  [1, 2, 3],     # T Média : R4 R5 R6
                  [2, 3, 4]])    # T Alta  : R7 R8 R9

# ----------------------------------------------------------------------------
# 3. T-NORMAS (conectivo lógico "E")
# ----------------------------------------------------------------------------
def tnorm(name, a, b):
    if name == "min":
        return np.minimum(a, b)
    if name == "prod":
        return a * b
    if name == "hamacher":                       # t-norma paramétrica (γ = 0)
        den = a + b - a * b
        return np.where(den == 0, 0.0, a * b / np.where(den == 0, 1, den))
    if name == "lukasiewicz":                    # produto limitado
        return np.maximum(0.0, a + b - 1.0)
    raise ValueError(name)


# ----------------------------------------------------------------------------
# 4. SISTEMA FUZZY (Mamdani ou Sugeno)
# ----------------------------------------------------------------------------
class FuzzyCaldeira:
    """
    kind   : 'mamdani' | 'sugeno'
    and_op : 'min' | 'prod' | 'hamacher' | 'lukasiewicz'
    defuzz : mamdani -> centroid|bisector|mom|som|lom ; sugeno -> wavg|wta
    clip   : se True, satura as entradas ao universo de discurso (item j)
    Quando nenhuma regra dispara (soma dos graus = 0) a saída é NaN (indefinida).
    """

    def __init__(self, kind="mamdani", and_op="min", defuzz=None, clip=False, n_out=1501):
        self.kind, self.and_op, self.clip = kind, and_op, clip
        self.defuzz = defuzz or ("centroid" if kind == "mamdani" else "wavg")
        self.y = np.linspace(*V_UNIV, n_out)
        self.OUT = np.stack([mu_vazao_termo(k, self.y) for k in range(5)])  # (5, M)

    # -- passo 1/2: fuzzificação + disparo das 9 regras ------------------------
    def firing(self, T, P):
        T = np.asarray(T, float).ravel()
        P = np.asarray(P, float).ravel()
        if self.clip:
            T = np.clip(T, *T_UNIV)
            P = np.clip(P, *P_UNIV)
        mT, mP = mu_temperatura(T), mu_pressao(P)
        w = np.empty((T.size, 9))
        for r, (i, j) in enumerate([(i, j) for i in range(3) for j in range(3)]):
            w[:, r] = tnorm(self.and_op, mT[:, i], mP[:, j])
        return w                                                   # (N, 9)

    def _strength_per_output_term(self, w):
        """Agrega (máximo) os graus das regras que têm o mesmo consequente."""
        cons = RULES.ravel()
        s = np.zeros((w.shape[0], 5))
        for k in range(5):
            idx = np.where(cons == k)[0]
            s[:, k] = w[:, idx].max(axis=1)
        return s

    # -- passo 3/4: inferência + defuzzificação ---------------------------------
    def evaluate_all(self, T, P):
        """Retorna dict {método: array} com todas as defuzzificações do sistema."""
        shape = np.broadcast(np.asarray(T), np.asarray(P)).shape
        Tb = np.broadcast_to(np.asarray(T, float), shape).ravel()
        Pb = np.broadcast_to(np.asarray(P, float), shape).ravel()
        w = self.firing(Tb, Pb)
        tot_w = w.sum(axis=1)
        if self.kind == "sugeno":
            cons = SUGENO_Z[RULES.ravel()]
            with np.errstate(invalid="ignore", divide="ignore"):
                wavg = np.where(tot_w > 0, (w * cons).sum(axis=1) / tot_w, np.nan)
            wta = np.where(tot_w > 0, cons[w.argmax(axis=1)], np.nan)
            out = {"wavg": wavg, "wta": wta}
        else:
            s = self._strength_per_output_term(w)
            res = {m: np.full(Tb.size, np.nan) for m in ("centroid", "bisector", "mom", "som", "lom")}
            y = self.y
            for a in range(0, Tb.size, 400):                       # processa em blocos
                sl = slice(a, a + 400)
                # implicação (mínimo) e agregação (máximo)
                agg = np.minimum(s[sl][:, :, None], self.OUT[None]).max(axis=1)   # (n, M)
                area = agg.sum(axis=1)
                ok = area > 0
                safe = np.where(ok, area, 1.0)
                res["centroid"][sl] = np.where(ok, (agg * y).sum(axis=1) / safe, np.nan)
                cum = np.cumsum(agg, axis=1)
                idx = (cum >= 0.5 * area[:, None]).argmax(axis=1)
                res["bisector"][sl] = np.where(ok, y[idx], np.nan)
                mask = agg >= agg.max(axis=1, keepdims=True) - 1e-12
                cnt = mask.sum(axis=1)
                res["mom"][sl] = np.where(ok, (mask * y).sum(axis=1) / cnt, np.nan)
                res["som"][sl] = np.where(ok, y[mask.argmax(axis=1)], np.nan)
                res["lom"][sl] = np.where(ok, y[agg.shape[1] - 1 - mask[:, ::-1].argmax(axis=1)], np.nan)
            out = res
        return {k: v.reshape(shape) for k, v in out.items()}

    def evaluate(self, T, P):
        return self.evaluate_all(T, P)[self.defuzz]


# ----------------------------------------------------------------------------
# 5. DADOS DO ENUNCIADO
# ----------------------------------------------------------------------------
TESTES = np.array([  # T, P, Vazão desejada
    [850, 8, 1.01], [900, 4.5, 0.42], [1000, 9, 1.63], [1100, 6, 1.70], [1150, 10, 2.43],
    [880, 11, 1.47], [950, 7, 1.01], [1049, 5, 1.26], [1089, 7, 1.74], [1170, 9, 2.15]])
T_TEST, P_TEST, V_DES = TESTES[:, 0], TESTES[:, 1], TESTES[:, 2]


def erro_rel(v, ref):
    """Erro relativo percentual |v - ref| / ref · 100."""
    return np.abs(v - ref) / ref * 100.0


def grade(n):
    """Grade n×n: linhas = Temperatura, colunas = Pressão."""
    Tg, Pg = np.linspace(*T_UNIV, n), np.linspace(*P_UNIV, n)
    return Tg, Pg, *np.meshgrid(Tg, Pg, indexing="ij")


def interp_bilinear(Tg, Pg, M, t, p):
    """Interpolação linear (bilinear) na matriz M (len(Tg) × len(Pg))."""
    i = np.clip(np.searchsorted(Tg, t) - 1, 0, len(Tg) - 2)
    j = np.clip(np.searchsorted(Pg, p) - 1, 0, len(Pg) - 2)
    u = (t - Tg[i]) / (Tg[i + 1] - Tg[i])
    v = (p - Pg[j]) / (Pg[j + 1] - Pg[j])
    return (M[i, j] * (1 - u) * (1 - v) + M[i + 1, j] * u * (1 - v)
            + M[i, j + 1] * (1 - u) * v + M[i + 1, j + 1] * u * v)


def monotonia(V, T_axis, P_axis, tol=1e-6):
    """Verifica monotonicidade nos eixos T, P e na diagonal (T↑ e P↑)."""
    from scipy import ndimage
    dT, dP = np.diff(V, axis=0), np.diff(V, axis=1)
    dD = V[1:, 1:] - V[:-1, :-1]
    out = {"viol_T": int((dT < -tol).sum()), "n_T": int(dT.size), "max_queda_T": float(max(0, -dT.min())),
           "viol_P": int((dP < -tol).sum()), "n_P": int(dP.size), "max_queda_P": float(max(0, -dP.min())),
           "viol_D": int((dD < -tol).sum()), "n_D": int(dD.size), "max_queda_D": float(max(0, -dD.min())),
           "regioes": []}
    for nome, d, ax in (("T↑ (P fixa)", dT, "T"), ("P↑ (T fixa)", dP, "P")):
        lab, n = ndimage.label(d < -tol)
        for k in range(1, n + 1):
            ii, jj = np.where(lab == k)
            if ax == "T":
                t0, t1, p0, p1 = T_axis[ii.min()], T_axis[ii.max() + 1], P_axis[jj.min()], P_axis[jj.max()]
            else:
                t0, t1, p0, p1 = T_axis[ii.min()], T_axis[ii.max()], P_axis[jj.min()], P_axis[jj.max() + 1]
            out["regioes"].append({"dir": nome, "T": [float(t0), float(t1)], "P": [float(p0), float(p1)],
                                   "queda": float(-d[lab == k].min()), "celulas": int(len(ii))})
    out["regioes"].sort(key=lambda r: -r["queda"])
    out["regioes"] = out["regioes"][:6]
    return out


# ----------------------------------------------------------------------------
# 6. EXPERIMENTOS
# ----------------------------------------------------------------------------
def main():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib import cm

    os.makedirs("figs", exist_ok=True)
    R = {}
    S1 = FuzzyCaldeira("mamdani")
    S2 = FuzzyCaldeira("sugeno")
    nomes = {"S1": "Mamdani", "S2": "Sugeno"}

    # ---- funções de pertinência (figura) ----
    fig, ax = plt.subplots(1, 3, figsize=(13, 3.4))
    tt, pp, yy = np.linspace(800, 1200, 801), np.linspace(4, 12, 801), S1.y
    for k, n in enumerate(T_TERMS):
        ax[0].plot(tt, mu_temperatura(tt)[:, k], label=n)
        ax[1].plot(pp, mu_pressao(pp)[:, k], label=n)
    for k, n in enumerate(V_TERMS):
        ax[2].plot(yy, S1.OUT[k], label=n)
    for a, t, xl in zip(ax, ["Temperatura", "Pressão", "Vazão (saída)"], ["T (°C)", "P (atm)", "V (m³/s)"]):
        a.set_title(t); a.set_xlabel(xl); a.set_ylabel("Pertinência"); a.grid(alpha=.3); a.legend(fontsize=7)
    plt.tight_layout(); plt.savefig("figs/mf.png", dpi=150); plt.close()

    # ---- (a) e (b) testes ----
    v1, v2 = S1.evaluate(T_TEST, P_TEST), S2.evaluate(T_TEST, P_TEST)
    e1, e2 = erro_rel(v1, V_DES), erro_rel(v2, V_DES)
    R["a"] = {"T": T_TEST.tolist(), "P": P_TEST.tolist(), "des": V_DES.tolist(),
              "S1": v1.tolist(), "S2": v2.tolist(), "e1": e1.tolist(), "e2": e2.tolist()}
    R["b"] = {"S1": float(e1.mean()), "S2": float(e2.mean()),
              "S1_max": float(e1.max()), "S2_max": float(e2.max()),
              "S1_rmse": float(np.sqrt(((v1 - V_DES) ** 2).mean())), "S2_rmse": float(np.sqrt(((v2 - V_DES) ** 2).mean()))}
    fig, ax = plt.subplots(figsize=(7.5, 3.6))
    x = np.arange(1, 11)
    ax.plot(x, V_DES, "ko-", label="Desejada"); ax.plot(x, v1, "s--", label="Mamdani"); ax.plot(x, v2, "^--", label="Sugeno")
    ax.set_xlabel("Teste"); ax.set_ylabel("Vazão (m³/s)"); ax.set_xticks(x); ax.grid(alpha=.3); ax.legend()
    plt.tight_layout(); plt.savefig("figs/testes.png", dpi=150); plt.close()

    # ---- (c) superfícies ----
    N = 81
    Tg, Pg, TT, PP = grade(N)
    A1, A2 = S1.evaluate_all(TT, PP), S2.evaluate_all(TT, PP)
    G1, G2 = A1["centroid"], A2["wavg"]

    def plot_surface(G, titulo, arq):
        fig = plt.figure(figsize=(11, 4.4))
        a3 = fig.add_subplot(1, 2, 1, projection="3d")
        a3.plot_surface(PP, TT, G, cmap=cm.turbo, edgecolor="none", rstride=1, cstride=1)
        a3.set_xlabel("Pressão (atm)"); a3.set_ylabel("Temperatura (°C)"); a3.set_zlabel("Vazão (m³/s)")
        a3.set_title(titulo); a3.view_init(28, -125)
        a2 = fig.add_subplot(1, 2, 2)
        cs = a2.contourf(PP, TT, G, 20, cmap=cm.turbo); a2.contour(PP, TT, G, 10, colors="k", linewidths=.3)
        a2.set_xlabel("Pressão (atm)"); a2.set_ylabel("Temperatura (°C)"); a2.set_title("Curvas de nível")
        fig.colorbar(cs, ax=a2, label="Vazão (m³/s)")
        plt.tight_layout(); plt.savefig(arq, dpi=150); plt.close()

    plot_surface(G1, "Sistema 1 – Mamdani (centroide)", "figs/surf_mamdani.png")
    plot_surface(G2, "Sistema 2 – Sugeno (ordem 0)", "figs/surf_sugeno.png")
    R["c"] = {"S1_min": float(G1.min()), "S1_max": float(G1.max()), "S2_min": float(G2.min()), "S2_max": float(G2.max()),
              "dif_media": float(np.abs(G1 - G2).mean()), "dif_max": float(np.abs(G1 - G2).max())}

    # ---- (d) matriz 10×10 ----
    T10, P10, T10g, P10g = grade(10)
    M1, M2 = S1.evaluate(T10g, P10g), S2.evaluate(T10g, P10g)
    R["d"] = {"T": T10.tolist(), "P": P10.tolist(), "S1": M1.tolist(), "S2": M2.tolist()}
    np.savetxt("matriz_mamdani.csv", M1, delimiter=";", fmt="%.4f")
    np.savetxt("matriz_sugeno.csv", M2, delimiter=";", fmt="%.4f")

    # ---- (e) novas entradas por interpolação ----
    novos = np.array([[860, 8.3, 1], [1010, 8.8, 3], [1140, 9.7, 5], [940, 7.2, 7], [1080, 7.3, 9]])
    tn, pn, ref = novos[:, 0], novos[:, 1], novos[:, 2].astype(int) - 1
    R["e"] = {"T": tn.tolist(), "P": pn.tolist(), "ref": (ref + 1).tolist(),
              "a_S1": v1[ref].tolist(), "a_S2": v2[ref].tolist(),
              "i_S1": interp_bilinear(T10, P10, M1, tn, pn).tolist(), "d_S1": S1.evaluate(tn, pn).tolist(),
              "i_S2": interp_bilinear(T10, P10, M2, tn, pn).tolist(), "d_S2": S2.evaluate(tn, pn).tolist()}
    for s in ("S1", "S2"):
        R["e"]["err_" + s] = np.abs(np.array(R["e"]["i_" + s]) - np.array(R["e"]["d_" + s])).tolist()

    # ---- (f) operadores E (nos dois sistemas) ----
    ops = ["min", "prod", "hamacher", "lukasiewicz"]
    R["f"] = {}
    surf_ops = {}
    for kind, S0, G0 in (("S1", S1, G1), ("S2", S2, G2)):
        R["f"][kind] = {}
        for op in ops:
            S = FuzzyCaldeira(S0.kind, and_op=op)
            vt = S.evaluate(T_TEST, P_TEST)
            Gs = S.evaluate(TT, PP)
            surf_ops[(kind, op)] = Gs
            R["f"][kind][op] = {"tests": vt.tolist(), "err_med": float(np.nanmean(erro_rel(vt, V_DES))),
                                "n_nan_tests": int(np.isnan(vt).sum()),
                                "n_nan_grid": int(np.isnan(Gs).sum()),
                                "dif_med_vs_min": float(np.nanmean(np.abs(Gs - G0))),
                                "dif_max_vs_min": float(np.nanmax(np.abs(Gs - G0))),
                                "vmin": float(np.nanmin(Gs)), "vmax": float(np.nanmax(Gs))}
    fig, ax = plt.subplots(1, 4, figsize=(14, 3.5), sharey=True)
    for a, op in zip(ax, ops):
        Gs = surf_ops[("S1", op)]
        cs = a.contourf(PP, TT, Gs, np.linspace(0, 3, 16), cmap=cm.turbo)
        a.set_title(f"Mamdani – E = {op}"); a.set_xlabel("Pressão (atm)")
    ax[0].set_ylabel("Temperatura (°C)")
    fig.colorbar(cs, ax=ax, label="Vazão (m³/s)", shrink=.9)
    plt.savefig("figs/and_ops.png", dpi=150, bbox_inches="tight"); plt.close()

    # ---- (g) defuzzificação ----
    R["g"] = {"S1": {}, "S2": {}}
    for kind, A, G0, mets in (("S1", A1, G1, ["centroid", "bisector", "mom", "som", "lom"]),
                              ("S2", A2, G2, ["wavg", "wta"])):
        S0 = S1 if kind == "S1" else S2
        te = S0.evaluate_all(T_TEST, P_TEST)
        for m in mets:
            R["g"][kind][m] = {"tests": te[m].tolist(), "err_med": float(erro_rel(te[m], V_DES).mean()),
                               "dif_med_vs_base": float(np.abs(A[m] - G0).mean()),
                               "dif_max_vs_base": float(np.abs(A[m] - G0).max()),
                               "vmin": float(A[m].min()), "vmax": float(A[m].max())}
    fig, ax = plt.subplots(1, 2, figsize=(12, 3.8))
    i80, j_mid = np.argmin(abs(Pg - 8)), np.argmin(abs(Tg - 1000))
    for m in ["centroid", "bisector", "mom", "som", "lom"]:
        ax[0].plot(Tg, A1[m][:, i80], label=m); ax[1].plot(Pg, A1[m][j_mid, :], label=m)
    ax[0].set_xlabel("Temperatura (°C)  [P = 8 atm]"); ax[1].set_xlabel("Pressão (atm)  [T = 1000 °C]")
    for a in ax:
        a.set_ylabel("Vazão (m³/s)"); a.grid(alpha=.3); a.legend(fontsize=7)
    ax[0].set_title("Mamdani – cortes da superfície por método de defuzzificação")
    plt.tight_layout(); plt.savefig("figs/defuzz.png", dpi=150); plt.close()

    # ---- (h) monotonicidade ----
    R["h"] = {}
    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    for a, kind, G in zip(ax, ("S1", "S2"), (G1, G2)):
        R["h"][kind] = monotonia(G, Tg, Pg)
        dT = np.diff(G, axis=0); dP = np.diff(G, axis=1)
        mask = np.zeros_like(G)
        mask[:-1, :] += (dT < -1e-6); mask[:, :-1] += (dP < -1e-6)
        a.imshow(mask > 0, origin="lower", aspect="auto", extent=[4, 12, 800, 1200], cmap="Reds", vmin=0, vmax=1.5)
        a.set_title(f"{nomes[kind]} – células com queda de V"); a.set_xlabel("Pressão (atm)"); a.set_ylabel("Temperatura (°C)")
    plt.tight_layout(); plt.savefig("figs/mono.png", dpi=150); plt.close()
    R["h"]["S1_matriz"] = monotonia(M1, T10, P10); R["h"]["S2_matriz"] = monotonia(M2, T10, P10)

    # ---- (i) estabilidade ±1 % ----
    R["i"] = {}
    sistemas = {"S1": (S1, "centroid"), "S2": (S2, "wavg"), "S1_mom": (S1, "mom")}
    fig, ax = plt.subplots(1, 3, figsize=(13, 3.8), sharey=True)
    for a, (nome, (S, m)) in zip(ax, sistemas.items()):
        base = S.evaluate_all(TT, PP)[m]
        d = []
        for ft, fp in ((1.01, 1), (.99, 1), (1, 1.01), (1, .99), (1.01, 1.01), (.99, .99), (1.01, .99), (.99, 1.01)):
            d.append(np.abs(S.evaluate_all(TT * ft, PP * fp)[m] - base))
        dmax = np.nanmax(np.stack(d), axis=0)
        # testes
        tb = S.evaluate_all(T_TEST, P_TEST)[m]
        dt = np.nanmax(np.stack([np.abs(S.evaluate_all(T_TEST * ft, P_TEST * fp)[m] - tb)
                                 for ft, fp in ((1.01, 1), (.99, 1), (1, 1.01), (1, .99), (1.01, 1.01), (.99, .99), (1.01, .99), (.99, 1.01))]), axis=0)
        Mx = (M1 if nome != "S2" else M2) if nome != "S1_mom" else S.evaluate_all(T10g, P10g)["mom"]
        salto = max(np.abs(np.diff(Mx, axis=0)).max(), np.abs(np.diff(Mx, axis=1)).max())
        R["i"][nome] = {"max": float(dmax.max()), "media": float(dmax.mean()), "p99": float(np.percentile(dmax, 99)),
                        "testes_max": float(dt.max()), "testes": dt.tolist(), "salto_matriz": float(salto)}
        cs = a.contourf(PP, TT, dmax, 20, cmap="magma_r")
        a.set_title(f"{nome}: máx |ΔV| (±1 %)"); a.set_xlabel("Pressão (atm)"); fig.colorbar(cs, ax=a)
    ax[0].set_ylabel("Temperatura (°C)")
    plt.tight_layout(); plt.savefig("figs/estab.png", dpi=150); plt.close()

    # ---- (j) robustez fora do universo ----
    pts = [(780, 8), (1220, 8), (1000, 3), (1000, 13), (780, 3), (1220, 13), (800, 8), (1200, 8), (1000, 4), (1000, 12)]
    Rj = []
    Sc1, Sc2 = FuzzyCaldeira("mamdani", clip=True), FuzzyCaldeira("sugeno", clip=True)
    for t, p in pts:
        w = S1.firing(t, p)[0]
        Rj.append({"T": t, "P": p, "S1_raw": float(S1.evaluate(t, p)), "S2_raw": float(S2.evaluate(t, p)),
                   "S1_clip": float(Sc1.evaluate(t, p)), "S2_clip": float(Sc2.evaluate(t, p)),
                   "regras_ativas": int((w > 0).sum()), "soma_w": float(w.sum())})
    R["j"] = Rj

    # ---- salva ----
    def clean(o):
        if isinstance(o, dict):
            return {k: clean(v) for k, v in o.items()}
        if isinstance(o, list):
            return [clean(v) for v in o]
        if isinstance(o, float) and np.isnan(o):
            return None
        return o
    with open("results.json", "w", encoding="utf-8") as f:
        json.dump(clean(R), f, ensure_ascii=False, indent=1)
    print("OK – results.json e figs/ gerados.")


if __name__ == "__main__":
    main()
