"""Modelo bayesiano jerárquico del cambio quinquenal de la fecundidad (Medium).

Para el país c y el paso k (cinco años):
    D[c,k] = log TFR[c,k+1] - log TFR[c,k]
    D[c,k] = b0 + b1 * x + phi * D[c,k-1] (+ phi_g * Dmundo[k-1])
             + sum_j h_j * max(x - nodo_j, 0)     (curvatura según el nivel)
             + a[sub(c)] + s[sub(c)] * x          (efectos de subregión)
             + g[c]                               (deriva propia del país)
             (+ u[region(c), k])                  (choque regional del periodo)
             (+ v[k])                             (choque global del periodo)
             + e,   e ~ N(0, sigma2[grupo(x)])
con x = log TFR[c,k] (recortado al rango de entrenamiento) menos XC y
Dmundo[k-1] = media entre países de D[., k-1] (el "momento global").

`choque`: 'ninguno' | 'regional' | 'global' (regional + global).
`momento_global`: incluye phi_g.
Las simulaciones solo usan información hasta el origen K0.
"""
import numpy as np

import bayes_motor as bm

NODOS = np.log([1.5, 2.1, 3.0, 4.5])
XC = 1.2
LIM_LOG = (np.log(0.5), np.log(9.0))     # recorte físico del estado simulado
UMBRALES = (4.0, 2.1)                    # grupos de varianza: >=4, 2.1-4, <2.1


def grupo_nivel(x_log):
    t = np.exp(x_log)
    return np.where(t >= UMBRALES[0], 0, np.where(t >= UMBRALES[1], 1, 2))


class Entrada:
    """Rejilla quinquenal de log TFR y metadatos de país."""

    def __init__(self, datos, anios=bm.ANIOS):
        self.d = datos
        self.anios = anios
        self.lx = np.log(bm.en_rejilla(datos["tfr"], anios, datos))   # (C, K)
        self.C = self.lx.shape[0]
        self.R = len(datos["regiones"])
        self.S = len(datos["subregiones"])


def _caracteristicas(x, lo, hi):
    xc = np.clip(x, lo, hi)
    return xc, xc - XC, np.maximum(xc[..., None] - NODOS, 0.0)


def ajustar(ent, K0, choque="regional", momento_global=False, semillas=(11, 12),
            n_iter=1600, burn=600, thin=2, **kw):
    """Ajusta con transiciones observadas hasta el punto K0 (inclusive)."""
    assert choque in ("ninguno", "regional", "global")
    lx, C = ent.lx, ent.C
    ks = np.arange(1, K0)                       # pasos con D previo disponible
    cc, kk = np.meshgrid(np.arange(C), ks, indexing="ij")
    cc, kk = cc.ravel(), kk.ravel()
    x = lx[cc, kk]
    y = lx[cc, kk + 1] - x
    dprev = x - lx[cc, kk - 1]
    dmundo = np.diff(lx, axis=1).mean(axis=0)         # (K-1,) media entre países
    dg = dmundo[kk - 1]
    lo, hi = float(x.min()), float(x.max())
    xc, xcen, hinge = _caracteristicas(x, lo, hi)
    sub, reg = ent.d["sub"][cc], ent.d["region"][cc]
    H = len(NODOS)
    cols = [np.ones_like(x), xcen, dprev]
    bloque = [-1, -1, -1]
    if momento_global:
        cols.append(dg)
        bloque.append(-1)
    nf = len(cols)
    cols += [hinge[:, j] for j in range(H)]
    bloque += [0] * H
    cols += [(sub == s).astype(float) for s in range(ent.S)]
    bloque += [1] * ent.S
    cols += [(sub == s) * xcen for s in range(ent.S)]
    bloque += [2] * ent.S
    cols += [(cc == c).astype(float) for c in range(C)]
    bloque += [3] * C
    blk_reg = blk_glob = None
    nb = 4
    if choque in ("regional", "global"):
        blk_reg, nb = nb, nb + 1
        cols += [((reg == r) & (kk == k)).astype(float)
                 for r in range(ent.R) for k in ks]
        bloque += [blk_reg] * (ent.R * len(ks))
    if choque == "global":
        blk_glob, nb = nb, nb + 1
        cols += [(kk == k).astype(float) for k in ks]
        bloque += [blk_glob] * len(ks)
    X = np.column_stack(cols)
    grupo = grupo_nivel(x)
    cad = [bm.gibbs(y, X, np.array(bloque), grupo, n_iter=n_iter, burn=burn,
                    thin=thin, semilla=s, **kw) for s in semillas]
    pos = dict(fijo=slice(0, nf), hinge=slice(nf, nf + H))
    a0 = nf + H
    pos.update(a=slice(a0, a0 + ent.S), s=slice(a0 + ent.S, a0 + 2 * ent.S),
               g=slice(a0 + 2 * ent.S, a0 + 2 * ent.S + C))
    return dict(cadenas=cad, post=bm.juntar(cad), pos=pos, lo=lo, hi=hi,
                choque=choque, momento_global=momento_global, nf=nf,
                blk_reg=blk_reg, blk_glob=blk_glob, K0=K0, n_filas=len(y))


def media(ent, aj, x, dprev, dglob=None, sub_idx=None, g_pais=None):
    """Media del cambio para estados (D, C) de x y dprev; dglob es (D,)."""
    th = aj["post"]["theta"]
    pos = aj["pos"]
    xc, xcen, hinge = _caracteristicas(x, aj["lo"], aj["hi"])
    f = th[:, pos["fijo"]]
    mu = f[:, [0]] + f[:, [1]] * xcen + f[:, [2]] * dprev
    if aj["momento_global"]:
        mu = mu + f[:, [3]] * dglob[:, None]
    mu = mu + np.einsum("dcj,dj->dc", hinge, th[:, pos["hinge"]])
    if sub_idx is not None:
        mu = mu + th[:, pos["a"]][:, sub_idx] \
            + th[:, pos["s"]][:, sub_idx] * xcen
    if g_pais is not None:
        mu = mu + g_pais
    return mu


def simular(ent, aj, K0, n_pasos, semilla=0):
    """Predictiva posterior de log TFR en K0+1..K0+n_pasos. Devuelve (D, C, n)."""
    rng = np.random.default_rng(semilla)
    post = aj["post"]
    D = post["theta"].shape[0]
    sub, reg = ent.d["sub"], ent.d["region"]
    g_pais = post["theta"][:, aj["pos"]["g"]]
    tau_r = (np.sqrt(post["tau2"][:, aj["blk_reg"]])
             if aj["blk_reg"] is not None else None)
    tau_g = (np.sqrt(post["tau2"][:, aj["blk_glob"]])
             if aj["blk_glob"] is not None else None)
    x = np.repeat(ent.lx[None, :, K0], D, axis=0)
    dprev = np.repeat((ent.lx[:, K0] - ent.lx[:, K0 - 1])[None, :], D, axis=0)
    salida = np.empty((D, ent.C, n_pasos))
    for s in range(n_pasos):
        mu = media(ent, aj, x, dprev, dglob=dprev.mean(axis=1),
                   sub_idx=sub, g_pais=g_pais)
        if tau_r is not None:
            mu = mu + (rng.standard_normal((D, ent.R)) * tau_r[:, None])[:, reg]
        if tau_g is not None:
            mu = mu + (rng.standard_normal(D) * tau_g)[:, None]
        sig = np.sqrt(np.take_along_axis(post["sig2"], grupo_nivel(x), axis=1))
        delta = mu + sig * rng.standard_normal((D, ent.C))
        x = np.clip(x + delta, *LIM_LOG)
        dprev = delta
        salida[:, :, s] = x
    return salida
