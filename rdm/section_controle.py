# -*- coding: utf-8 -*-
"""LE CONTRÔLE INDÉPENDANT renvoyé pour la note : la section recalculée par un AUTRE chemin de code, et sa convergence.

1. LE POLYGONE FIN (``polygone_fin``, ``convergence``). Chaque forme placée est remplacée par un polygone INSCRIT (n côtés
   par tour, sur une grille d'angles commune à tous les arcs d'un même cercle) ; la matière est recalculée par BANDES
   HORIZONTALES — à chaque hauteur, les intervalles de chaque forme (règle pair-impair), puis la règle de l'historique
   faite sur des intervalles (chaque pièce moins les outils qui la visent, puis la réunion) ; Simpson sur chaque bande
   comprise entre deux sommets ou deux croisements (exact pour le polygone). Ni arc exact, ni formule de Green, ni
   arrangement : seules les formes placées sont communes avec le calcul exact. Rejoué pour n = 64, 256 et 1 024 côtés
   par tour, l'écart au calcul exact décroît comme 1/n² (polygone inscrit) : la convergence se lit sur A, I et W, et
   l'extrapolation de Richardson (en n⁻², rapport 4) en donne la limite.
2. LA FORME FERMÉE quand le document décrit un cas reconnu (rdm/section_formes_fermees.py).
Unités : mm, mm², mm⁴, mm³.
"""
import math
from typing import Dict, List, Optional, Sequence, Tuple

from . import section_formes_fermees as FF
from . import section_libre as SL
from .section_formes_fermees import GRANDEURS, _ecarts

TOURS = (64, 256, 1024)                  # côtés par tour du polygone inscrit
# l'écart au calcul exact au-delà duquel le contrôle n'est pas tenu : au plus fin des polygones (relatif, sur A, I, W)
SEUIL_POLYGONE = 1e-4


# ================================================================================================ intervalles
def _union(listes: Sequence[Sequence[Tuple[float, float]]]) -> List[Tuple[float, float]]:
    out: List[Tuple[float, float]] = []
    for a, b in sorted(iv for li in listes for iv in li):
        if out and a <= out[-1][1]:
            if b > out[-1][1]:
                out[-1] = (out[-1][0], b)
        else:
            out.append((a, b))
    return out


def _moins(a: Sequence[Tuple[float, float]], b: Sequence[Tuple[float, float]]) -> List[Tuple[float, float]]:
    """a privé de b (b : intervalles triés et disjoints)."""
    out = []
    for y0, y1 in a:
        cur = y0
        for u0, u1 in b:
            if u1 <= cur or u0 >= y1:
                continue
            if u0 > cur:
                out.append((cur, u0))
            cur = max(cur, u1)
            if cur >= y1:
                break
        if cur < y1:
            out.append((cur, y1))
    return out


# ================================================================================================ 1 · polygone fin
def _anneau(contour: Sequence, n_tour: int, o: Tuple[float, float]) -> List[Tuple[float, float]]:
    """Le polygone INSCRIT d'un contour (sommets rapportés à o). Un segment garde son départ ; un arc garde ses deux bouts
    et prend, entre eux, les angles k·2π/n de son cercle (une grille COMMUNE : deux arcs du même cercle — le bord d'une
    entaille et celui de son tube — ont les mêmes cordes, sans copeau entre elles). L'angle est RAMENÉ dans le tour,
    (k mod n)·2π/n, avant le sinus et le cosinus : un arc qui passe 2π (la copie d'une entaille tournée de 270° depuis
    90°) ou qui part sous 0 donne au même point du cercle le MÊME sommet que le tube, au bit près — sinon 10⁻¹³ mm les
    séparent, et ce copeau d'aire nulle déplace la fibre extrême (W à 10⁻³ : « le contrôle ne tient pas » à tort)."""
    pas = 2.0 * math.pi / n_tour
    pts = []
    for e in contour:
        pts.append((e.a[0] - o[0], e.a[1] - o[1]))
        if not e.est_arc:
            continue
        t0, t1 = e.t0, e.t0 + e.dt
        lo, hi = min(t0, t1), max(t0, t1)
        ks = [k for k in range(int(math.floor(lo / pas)) + 1, int(math.ceil(hi / pas))) if lo + 1e-9 * pas < k * pas < hi - 1e-9 * pas]
        if e.dt < 0.0:
            ks.reverse()
        pts.extend((e.c[0] + e.r * math.cos((k % n_tour) * pas) - o[0], e.c[1] + e.r * math.sin((k % n_tour) * pas) - o[1]) for k in ks)
    return pts


def polygone_fin(modele, n_tour: int) -> Dict:
    """A, G, I_y, I_z, I_yz et les modules des quatre côtés de la matière, recalculés sur des polygones inscrits de
    ``n_tour`` côtés par tour, par bandes horizontales (voir l'en-tête). Une bande va d'un sommet au suivant ; elle est
    recoupée où deux bords de formes différentes se croisent : ses intervalles y gardent les mêmes bords, Simpson y est
    exact, et les fibres (sommets et croisements) sont celles du polygone."""
    bb = modele.arrangement.boite_modele
    o = (0.5 * (bb[0] + bb[1]), 0.5 * (bb[2] + bb[3]))
    regions: Dict[int, Tuple] = {}
    aretes = []
    evenements = set()
    for inst in modele.instances:
        r = inst["region"]
        if inst["demi_plan"] is not None:
            (qy, qz), d = inst["demi_plan"]
            regions[r] = ("demi", (qy - o[0], qz - o[1]), d)
            if abs(d[1]) < 1e-15:
                evenements.add(qz - o[1])
            continue
        regions[r] = ("poly",)
        for c in inst["contours"]:
            pts = _anneau(c, n_tour, o)
            for k in range(len(pts)):
                (y0, z0), (y1, z1) = pts[k], pts[(k + 1) % len(pts)]
                evenements.add(z0)
                if z0 != z1:
                    aretes.append((z0, z1, y0, y1, r) if z0 < z1 else (z1, z0, y1, y0, r))
    demis = [(r, reg[1], reg[2]) for r, reg in regions.items() if reg[0] == "demi" and abs(reg[2][1]) >= 1e-15]
    pieces = [(p["region"], list(p["outils"])) for p in modele.pieces]
    zs = sorted(evenements)
    aretes.sort(key=lambda a: a[0])
    actives: Dict[int, List] = {r: [] for r in regions}
    tot = [0.0] * 6
    ext = [math.inf, -math.inf, math.inf, -math.inf]

    def y_bord(a, z):
        za, zb, ya, yb = a[0], a[1], a[2], a[3]
        return ya + (z - za) * (yb - ya) / (zb - za)

    def y_demi(q, d, z):
        return q[0] + (z - q[1]) * d[0] / d[1]

    def intervalles(r, z, zm):
        reg = regions[r]
        if reg[0] == "poly":
            ys = sorted(y_bord(a, z) for a in actives[r])
            return [(ys[i], ys[i + 1]) for i in range(0, len(ys) - 1, 2)]
        (qy, qz), (dy, dz) = reg[1], reg[2]
        if abs(dz) < 1e-15:                                     # droite horizontale : à gauche de +y, z > q_z
            return [(-math.inf, math.inf)] if (zm - qz) * dy > 0.0 else []
        yb_ = y_demi(reg[1], reg[2], z)
        return [(-math.inf, yb_)] if dz > 0.0 else [(yb_, math.inf)]

    def matiere(z, zm):
        res = []
        for rp, outils in pieces:
            a = intervalles(rp, z, zm)
            if not a:
                continue
            ts = [x for x in (intervalles(t, z, zm) for t in outils) if x]
            res.append(_moins(a, _union(ts)) if ts else a)
        return _union(res)

    def f(z, zm):
        ivs = matiere(z, zm)
        a = sum(y1 - y0 for y0, y1 in ivs)
        qy = sum((y1 * y1 - y0 * y0) / 2.0 for y0, y1 in ivs)
        jyy = sum((y1 ** 3 - y0 ** 3) / 3.0 for y0, y1 in ivs)
        if ivs:
            ext[0], ext[1] = min(ext[0], ivs[0][0]), max(ext[1], ivs[-1][1])
        return (a, qy, z * a, jyy, z * z * a, z * qy)

    def croisements(za, zb):
        """Les hauteurs, dans la bande, où deux bords de formes différentes se croisent."""
        bords = [(r, y_bord(a, za), y_bord(a, zb)) for r in actives for a in actives[r]]
        bords += [(r, y_demi(q, d, za), y_demi(q, d, zb)) for r, q, d in demis]
        out = set()
        for i in range(len(bords)):
            ri, a0, a1 = bords[i]
            for j in range(i + 1, len(bords)):
                rj, b0, b1 = bords[j]
                if ri == rj:
                    continue
                d0, d1 = a0 - b0, a1 - b1
                if d0 * d1 < 0.0:
                    out.add(za + (zb - za) * d0 / (d0 - d1))
        return sorted(z for z in out if za < z < zb)

    k = 0
    for za, zb in zip(zs, zs[1:]):
        if zb <= za:
            continue
        while k < len(aretes) and aretes[k][0] <= za:
            actives[aretes[k][4]].append(aretes[k])
            k += 1
        for r in actives:
            if actives[r]:
                actives[r] = [a for a in actives[r] if a[1] > za]
        bornes = [za] + croisements(za, zb) + [zb]
        for u, v in zip(bornes, bornes[1:]):
            if v <= u:
                continue
            zm = 0.5 * (u + v)
            f0, f1, f2 = f(u, zm), f(zm, zm), f(v, zm)
            if f1[0] > 0.0:
                ext[2], ext[3] = min(ext[2], u), max(ext[3], v)
            h = (v - u) / 6.0
            for j in range(6):
                tot[j] += h * (f0[j] + 4.0 * f1[j] + f2[j])
    A, Qy, Qz, Jyy, Jzz, Jyz = tot
    if not A > 0.0:
        return {"n": n_tour, "A": 0.0}
    yg, zg = Qy / A, Qz / A
    Iy, Iz, Iyz = Jzz - A * zg * zg, Jyy - A * yg * yg, Jyz - A * yg * zg
    return {"n": n_tour, "A": A, "yG": yg + o[0], "zG": zg + o[1], "Iy": Iy, "Iz": Iz, "Iyz": Iyz,
            "Wel_y_haut": Iy / (ext[3] - zg), "Wel_y_bas": Iy / (zg - ext[2]),
            "Wel_z_droite": Iz / (ext[1] - yg), "Wel_z_gauche": Iz / (yg - ext[0]),
            "boite": [ext[0] + o[0], ext[1] + o[0], ext[2] + o[1], ext[3] + o[1]]}


def convergence(modele, exact: Dict, tours: Sequence[int] = TOURS) -> Dict:
    """Le polygone fin à plusieurs finesses, ses écarts au calcul exact, l'extrapolation de Richardson et le verdict."""
    lignes = []
    for n in tours:
        v = polygone_fin(modele, n)
        v["ecarts"] = _ecarts(v, exact)
        lignes.append(v)
    rich = None
    if len(lignes) >= 2 and lignes[-1].get("A") and lignes[-2].get("A"):
        a, b = lignes[-2], lignes[-1]
        q = (b["n"] / a["n"]) ** 2
        rich = {k: (q * b[k] - a[k]) / (q - 1.0) for k in GRANDEURS}
        rich["ecarts"] = _ecarts(rich, exact)
    dernier = lignes[-1].get("ecarts") or {}
    pire = max((e for k, e in dernier.items() if e is not None and k in ("A", "Iy", "Iz", "Wel_y_haut", "Wel_y_bas",
                                                                        "Wel_z_droite", "Wel_z_gauche")), default=None)
    decroit = all((lignes[i + 1]["ecarts"]["A"] or 0.0) <= (lignes[i]["ecarts"]["A"] or 0.0) * 1.0001 + 1e-15
                  for i in range(len(lignes) - 1)) if all(li.get("ecarts") for li in lignes) else False
    return {"methode": "polygone inscrit (n côtés par tour) et bandes horizontales, Simpson entre deux sommets ; rien de "
                       "commun avec le calcul exact que les formes placées",
            "lignes": lignes, "richardson": rich, "ecart_max": pire, "converge": bool(decroit and pire is not None and pire <= SEUIL_POLYGONE),
            "seuil": SEUIL_POLYGONE}


# ================================================================================================ le contrôle complet
def controler(document: Dict, exact: Optional[Dict] = None, tours: Sequence[int] = TOURS) -> Dict:
    """Le contrôle indépendant d'une section : {"polygone": convergence du polygone fin, "forme_fermee": le cas reconnu
    ou None, "tenu": les deux contrôles tiennent}. ``exact`` : le résultat de rdm/section_libre.calculer (recalculé s'il
    manque)."""
    if exact is None:
        exact = SL.calculer(document)
    if not exact.get("ok"):
        return {"polygone": None, "forme_fermee": None, "tenu": False, "raison": "section refusée : rien à contrôler"}
    m = SL.Modele(document)
    ref = {k: exact[k] for k in GRANDEURS}
    ref["taille"] = m.arrangement.taille
    poly = convergence(m, ref, tours)
    ff = FF.forme_fermee(document, ref)
    return {"polygone": poly, "forme_fermee": ff, "tenu": bool(poly["converge"] and (ff is None or ff["tenu"]))}
