# -*- coding: utf-8 -*-
"""L'ORACLE des recherches de maximum des plaques (lot DH, classe 7, 16/12/2026) — hors suite, lancé à la main :

    /usr/bin/python3.12 outils/oracle_plaques.py            (environ 5 min ; écrit tests/donnees/plaques_maxima_denses.json)

Ce qu'on éprouve, c'est la RECHERCHE (rdm/plaques._maximum, _maximum_ligne ; rdm/formulaire_plaques.ligne), pas la série :
celle-ci est validée contre Timoshenko & Woinowsky-Krieger par tests/test_rdm_plaques.py. La référence est donc une
LECTURE DENSE du MÊME champ (``Solution.champ``), indépendante de la recherche : 201 × 201 points, bords compris ; puis,
autour de chaque maximum local de cette lecture à 10⁻³ près du meilleur (un sommet tombé entre deux points de la lecture
y paraît plus bas qu'il n'est : de l'ordre de 10⁻⁵), une grille fine 21 × 21 sur la maille, puis une recherche EN MOTIF
(huit directions, diagonales comprises, le pas divisé par deux jusqu'à 10⁻¹² du côté de la plaque ; 17/12/2026 : la section
d'or coordonnée par coordonnée, trois tours, ne remontait pas une crête oblique — ELAA 1 × 6, Mx) ; le long d'un bord,
2 001 points puis la section d'or. Depuis le 24/12/2026, de même pour ce qui lit le moment de TORSION (``DERIVEES``) : le
moment principal, |M_xy|, le moment équivalent de von Mises, |M_x| + |M_xy| et |M_y| + |M_xy|. Les cas : ce que le moteur
admet (la charge uniforme sur toute la plaque) — les BORDS (bord libre : AAAL, AALL, LLAA ; EAEA ; EEEE…), le RAPPORT des
côtés (0,1 à 10 : plaques très allongées, champ en plateau), ν, le signe de q. Les suites ne lisent que le JSON figé ; elles
exigent que chaque maximum publié soit celui de la lecture dense à la borne écrite près (rdm/plaques.BORNE_RECHERCHE), et
que le JSON soit celui de CE fichier (son empreinte sha256).
"""
import hashlib
import json
import math
import os
import sys
import time

RACINE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, RACINE)

from rdm import formulaire_plaques as FP  # noqa: E402
from rdm import plaques as PQ  # noqa: E402

SORTIE = os.path.join(RACINE, "tests", "donnees", "plaques_maxima_denses.json")
N_DENSE = 200                   # 201 × 201 points, bords compris
N_BORD = 2000                   # 2 001 points le long d'un bord
E_ACIER, T_PLAQUE = 210000.0, 200.0

# (nom, a, b, bords x0 xa y0 yb, ν, q) — chaque bord libre a ses deux voisins appuyés (le domaine du moteur)
CAS = (
    ("AAAL 1 × 1 (le maximum sur le bord libre)", 1.0, 1.0, "AAAL", 0.3, 10.0),
    ("AAAL 1 × 2", 1.0, 2.0, "AAAL", 0.3, 10.0),
    ("AAAL 1 × 10 (bord libre long)", 1.0, 10.0, "AAAL", 0.3, 10.0),
    ("AAAL 6 × 1", 6.0, 1.0, "AAAL", 0.3, 10.0),
    ("AALL 1 × 10 (deux bords libres)", 1.0, 10.0, "AALL", 0.3, 10.0),
    ("AALL 4 × 1", 4.0, 1.0, "AALL", 0.3, 10.0),
    ("AALL 2 × 1, ν = 0", 2.0, 1.0, "AALL", 0.0, 10.0),
    ("LLAA 1 × 3", 1.0, 3.0, "LLAA", 0.3, 10.0),
    ("LLAA 2 × 1, q vers le haut", 2.0, 1.0, "LLAA", 0.3, -10.0),
    ("EAEA 1 × 1 (le maximum glisse vers le coin appuyé)", 1.0, 1.0, "EAEA", 0.3, 10.0),
    ("EAEA 1 × 4", 1.0, 4.0, "EAEA", 0.3, 10.0),
    ("EAEA 4 × 1, ν = 0,45", 4.0, 1.0, "EAEA", 0.45, 10.0),
    ("EEEE 1 × 1", 1.0, 1.0, "EEEE", 0.3, 10.0),
    ("EEEE 10 × 1 (champ en plateau)", 10.0, 1.0, "EEEE", 0.3, 10.0),
    ("EEEE 0,1 × 1 (rapport 0,1)", 0.1, 1.0, "EEEE", 0.3, 10.0),
    ("AAAA 3 × 2 (le témoin : le maximum au centre)", 3.0, 2.0, "AAAA", 0.3, 10.0),
    ("AAEE 1 × 2", 1.0, 2.0, "AAEE", 0.3, 10.0),
    ("AAAE 1 × 1, q vers le haut", 1.0, 1.0, "AAAE", 0.3, -10.0),
    ("EEAA 2 × 1", 2.0, 1.0, "EEAA", 0.3, 10.0),
    ("AEAE 3 × 1", 3.0, 1.0, "AEAE", 0.3, 10.0),
    # (relecture du 17/12/2026) des bosses en CRÊTE OBLIQUE, que l'affinage coordonnée par coordonnée ne remontait pas
    ("ELAA 1 × 6 (Mx sur une crête oblique)", 1.0, 6.0, "ELAA", 0.3, 10.0),
    ("LEAA 1 × 10 (Mx sur une crête oblique)", 1.0, 10.0, "LEAA", 0.3, 10.0),
    ("AALE 10 × 1 (My sur une crête oblique)", 10.0, 1.0, "AALE", 0.3, 10.0),
    ("AAEL 5 × 1 (My sur une crête oblique)", 5.0, 1.0, "AAEL", 0.3, 10.0),
    # (24/12/2026) trois appuis et un LONG bord libre : le moment principal gouverne, sur le bord libre puis près du coin
    ("AAAL 10 × 3 (le moment principal sur le bord libre)", 10.0, 3.0, "AAAL", 0.2, 10.0),
    ("AAAL 10 × 1 (le moment principal près du coin)", 10.0, 1.0, "AAAL", 0.3, 10.0),
)
# (24/12/2026) ce que le moteur tire du champ (M_x, M_y, M_xy), écrit ici sans rien reprendre de lui
DERIVEES = {
    "M1": lambda c: abs(c["Mx"] + c["My"]) / 2.0 + math.hypot((c["Mx"] - c["My"]) / 2.0, c["Mxy"]),
    "Mxy": lambda c: abs(c["Mxy"]),
    "vm": lambda c: math.sqrt(max(0.0, c["Mx"] ** 2 - c["Mx"] * c["My"] + c["My"] ** 2 + 3.0 * c["Mxy"] ** 2)),
    "ax": lambda c: abs(c["Mx"]) + abs(c["Mxy"]),
    "ay": lambda c: abs(c["My"]) + abs(c["Mxy"]),
}
# les fiches du formulaire qui CHERCHENT un maximum (EAEA : la flèche par une grille 7 × 7, les moments d'encastrement le
# long des deux bords encastrés) ; les autres fiches lisent des points fixes (centre, milieu d'un bord)
FICHES = (("EAEA", FP.RAPPORTS),)


def _or(f, u, v, it=60):
    """(t, f(t)) : le meilleur point lu par une section d'or sur [u ; v], les deux bouts compris (écrite ici, sans rien
    reprendre de la recherche éprouvée)."""
    k = (math.sqrt(5.0) - 1.0) / 2.0
    lus = [(f(u), u), (f(v), v)]
    c, d = v - k * (v - u), u + k * (v - u)
    fc, fd = f(c), f(d)
    lus += [(fc, c), (fd, d)]
    for _ in range(it):
        if fc >= fd:
            v, d, fd = d, c, fc
            c = v - k * (v - u)
            fc = f(c)
            lus.append((fc, c))
        else:
            u, c, fc = c, d, fd
            d = u + k * (v - u)
            fd = f(d)
            lus.append((fd, d))
    v_, t_ = max(lus)
    return t_, v_


def _motif(f, a, b, cand, hx, hy):
    """(valeur, x, y) : la recherche EN MOTIF depuis ``cand`` — huit directions (les deux axes et les deux diagonales), un
    pas qui réussit est pris, sinon le pas est divisé par deux, jusqu'à 10⁻¹² du côté de la plaque (bornée à la plaque).
    Écrite ici, indépendante de l'affinage éprouvé (rdm/plaques._affiner : des cycles de Powell)."""
    v, x, y = cand
    sx, sy = hx, hy
    while sx > 1e-12 * a or sy > 1e-12 * b:
        mieux = False
        for dx, dy in ((sx, 0.0), (-sx, 0.0), (0.0, sy), (0.0, -sy), (sx, sy), (-sx, -sy), (sx, -sy), (-sx, sy)):
            xx, yy = min(a, max(0.0, x + dx)), min(b, max(0.0, y + dy))
            vv = f(xx, yy)
            if vv > v:
                v, x, y, mieux = vv, xx, yy, True
        if not mieux:
            sx, sy = sx / 2.0, sy / 2.0
    return v, x, y


def dense_plaque(f, a, b, n=N_DENSE, G=None):
    """(valeur, x, y) du maximum de f(x, y) sur [0 ; a] × [0 ; b] : la lecture dense (``G`` si elle est déjà faite), puis
    l'affinage de chaque maximum local à 10⁻³ près du meilleur, huit au plus (grille fine 21 × 21 sur la maille, puis la
    recherche en motif)."""
    if G is None:
        G = [[f(a * i / n, b * j / n) for i in range(n + 1)] for j in range(n + 1)]
    pts = [(G[j][i], i, j) for j in range(n + 1) for i in range(n + 1)]
    vmax = max(p[0] for p in pts)
    seuil = vmax - 1e-3 * max(abs(vmax), 1e-300)
    locaux = [p for p in pts if p[0] >= seuil and all(
        p[0] >= G[jj][ii] for jj in range(max(0, p[2] - 1), min(n, p[2] + 1) + 1) for ii in range(max(0, p[1] - 1), min(n, p[1] + 1) + 1))]
    locaux.sort(key=lambda p: -p[0])
    best = (vmax, None, None)
    for v0, i0, j0 in locaux[:8]:
        hx, hy = a / n, b / n
        x0, y0 = a * i0 / n, b * j0 / n
        cand = (v0, x0, y0)
        for jj in range(21):
            for ii in range(21):
                x = min(a, max(0.0, x0 - hx + 2 * hx * ii / 20))
                y = min(b, max(0.0, y0 - hy + 2 * hy * jj / 20))
                v = f(x, y)
                if v > cand[0]:
                    cand = (v, x, y)
        cand = _motif(f, a, b, cand, hx / 10, hy / 10)
        if best[1] is None or cand[0] > best[0]:
            best = cand
    return best


def dense_ligne(g, L, n=N_BORD):
    """(valeur, s) du maximum de g sur [0 ; L] : 2 001 points, puis la section d'or autour de chaque maximum local à
    10⁻⁴ près du meilleur."""
    ss = [L * i / n for i in range(n + 1)]
    vs = [g(s) for s in ss]
    vmax = max(vs)
    seuil = vmax - 1e-4 * max(abs(vmax), 1e-300)
    best = (vmax, ss[vs.index(vmax)])
    for i in range(n + 1):
        if vs[i] >= seuil and (i == 0 or vs[i] >= vs[i - 1]) and (i == n or vs[i] >= vs[i + 1]):
            s, v = _or(g, ss[max(i - 1, 0)], ss[min(i + 1, n)])
            if v > best[0]:
                best = (v, s)
    return best


def _bords(code):
    return dict(zip(PQ.COTES, code))


def cas_plaque(nom, a, b, code, nu, q):
    t0 = time.time()
    bords = _bords(code)
    r = PQ.calculer(a, b, bords, q, E_ACIER, nu, T_PLAQUE)
    S = r["solution"]
    sg = 1.0 if q >= 0 else -1.0
    out = {"nom": nom, "a": a, "b": b, "bords": code, "nu": nu, "q": q, "E": E_ACIER, "t": T_PLAQUE}
    n = N_DENSE
    champs = [[S.champ(a * i / n, b * j / n) for i in range(n + 1)] for j in range(n + 1)]          # le champ lu une fois, pour tout
    for comp in ("w", "Mx", "My"):
        v, x, y = dense_plaque(lambda xx, yy: sg * S.champ(xx, yy)[comp], a, b, n, [[sg * c[comp] for c in li] for li in champs])
        out[comp] = {"valeur": sg * v, "x": x, "y": y}
    for comp, f in DERIVEES.items():
        v, x, y = dense_plaque(lambda xx, yy: f(S.champ(xx, yy)), a, b, n, [[f(c) for c in li] for li in champs])
        out[comp] = {"valeur": v, "x": x, "y": y}
    out["encastrements"], out["libres"] = {}, {}
    for cote in PQ.COTES:
        le_long_x = cote in ("y0", "yb")
        Lb = a if le_long_x else b
        fixe = {"x0": 0.0, "xa": a, "y0": 0.0, "yb": b}[cote]

        def pt(s, lx=le_long_x, fx=fixe):
            return (s, fx) if lx else (fx, s)
        comp = "My" if le_long_x else "Mx"
        if bords[cote] == "E":
            v, s = dense_ligne(lambda u: -sg * S.champ(*pt(u))[comp], Lb)
            out["encastrements"][cote] = {"valeur": S.champ(*pt(s))[comp], "s": s}
        elif bords[cote] == "L":
            v, s = dense_ligne(lambda u: sg * S.champ(*pt(u))["w"], Lb)
            out["libres"][cote] = {"w": S.champ(*pt(s))["w"], "s": s}
    out["duree_s"] = round(time.time() - t0, 1)
    return out


def fiche(code, rapport, nu=FP.NU_TABLE):
    """La référence d'une ligne de la table : la flèche maximale (q = D = 1) et les moments d'encastrement les plus forts
    le long des bords x = 0 et y = 0, lus densément sur le même champ que ``formulaire_plaques.ligne``."""
    a, b = 1.0, float(rapport)
    S = PQ._resoudre_plaque(a, b, FP.bords_de(code), nu)
    L = min(a, b)
    v, x, y = dense_plaque(lambda u, w_: S.champ(u, w_)["w"], a, b)
    out = {"code": code, "rapport": b, "alpha": v / L ** 4, "x_w": x, "y_w": y}
    for cote, comp, cle in (("x0", "Mx", "bx0"), ("y0", "My", "by0")):
        if code[PQ.COTES.index(cote)] == "E":
            long_x = cote in ("y0", "yb")
            Lb = a if long_x else b
            fixe = {"x0": 0.0, "xa": a, "y0": 0.0, "yb": b}[cote]

            def pt(s, lx=long_x, fx=fixe):
                return (s, fx) if lx else (fx, s)
            m, s = dense_ligne(lambda u: abs(S.champ(*pt(u))[comp]), Lb)
            out[cle] = S.champ(*pt(s))[comp] / L ** 2
            out[cle + "_s"] = s
    return out


def main():
    t0 = time.time()
    cas = []
    for c in CAS:
        cas.append(cas_plaque(*c))
        print(f"{c[0]} : w {cas[-1]['w']['valeur']:.12g} en ({cas[-1]['w']['x']:.6f} ; {cas[-1]['w']['y']:.6f}) "
              f"[{cas[-1]['duree_s']} s]")
    fiches = []
    for code, rapports in FICHES:
        for rp in rapports:
            fiches.append(fiche(code, rp))
            print(f"fiche {code} b/a = {rp:g} : α = {fiches[-1]['alpha']:.12g}")
    with open(os.path.abspath(__file__), "rb") as fh:
        empreinte = hashlib.sha256(fh.read()).hexdigest()
    out = {"genere_par": "outils/oracle_plaques.py", "empreinte_oracle_py": empreinte, "date": time.strftime("%Y-%m-%d"),
           "n_dense": N_DENSE, "n_bord": N_BORD,
           "lire": ("Les maxima de la LECTURE DENSE du champ des plaques (rdm/plaques.Solution.champ) : 201 × 201 points, bords "
                    "compris, puis l'affinage de chaque maximum local (grille fine, recherche en motif jusqu'à 10⁻¹²) ; le long "
                    "d'un bord, 2 001 points puis la section d'or. "
                    "w, Mx, My : le maximum du côté de la charge (signé comme le publie calculer) ; M1, Mxy, vm, ax, ay : le plus "
                    "grand moment principal, |M_xy|, le moment équivalent de von Mises, |M_x| + |M_xy|, |M_y| + |M_xy| ; encastrements : le moment "
                    "normal le plus fort du côté de la charge ; libres : la flèche la plus forte. fiches : la table du "
                    "formulaire qui cherche un maximum (EAEA). Référence de la RECHERCHE, pas de la série."),
           "cas": cas, "fiches": fiches, "duree_s": round(time.time() - t0, 1)}
    with open(SORTIE, "w", encoding="utf-8") as fh:
        json.dump(out, fh, ensure_ascii=False, indent=1)
        fh.write("\n")
    print("écrit :", os.path.relpath(SORTIE, RACINE), f"({out['duree_s']} s)")


if __name__ == "__main__":
    main()
