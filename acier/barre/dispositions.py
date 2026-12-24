# -*- coding: utf-8 -*-
"""LA DISPOSITION DES CHARGES D'EXPLOITATION, travée par travée (24/12/2026 ; docs/acier/BARRES_ACIER.md § 5.8).

Une charge d'exploitation est une action LIBRE : elle se place sur la partie la plus défavorable (EN 1991-1-1, 6.2.1(1)P).
Saisie d'un bloc sur toute une barre continue ou à débord, elle n'était que présente ou absente partout.

COUPER (``couper``). Chaque charge d'exploitation (catégories A à H) est coupée aux appuis : chaque travée et chaque débord
en porte un MORCEAU, présent ou absent, dans la MÊME action — un seul γ_Q, un seul ψ₀, la même déclaration de courte durée
(combinaisons.py range les morceaux d'un cas ensemble). L'effort normal d'un cas l'accompagne dès qu'un de ses morceaux est
là. Une barre d'une seule travée, un cas qui n'en charge qu'une, une autre nature : rien n'est coupé. L'option « Q d'un
bloc » de la barre (``combinaisons["exploitation_bloc"]``, éteinte par défaut) ne coupe rien : une charge qui ne se sépare
pas ; la note l'écrit (``MOT_BLOC``).

CHERCHER (``chercher``). Les dispositions utiles se trouvent par SUPERPOSITION, sans énumérer les 2ⁿ − 1 (127 pour cinq
travées et deux débords, 16 utiles) : le plus grand M, V, R ou f d'une section porte les morceaux qui l'augmentent, et eux
seuls. Le signe de l'effet d'un morceau ne change qu'aux racines de M et de V, et de f pour la flèche — exactes
(rdm.poutres.Recherche) — : entre deux d'entre elles, la disposition défavorable est la même. Chaque disposition garde les
abscisses où elle est la plus défavorable (« ou ») : le moteur ne la vérifie que là. Les cas entiers, présents ou absents,
restent vérifiés partout.
"""
from typing import Dict, List, Sequence, Tuple

from rdm import poutres as PO

from . import combinaisons as CO
from . import statique as ST

EXPLOITATION = tuple(n for n in CO.NATURES if n.startswith("exploitation_"))
MOT_BLOC = "Charges d'exploitation d'un bloc : toutes les travées chargées ensemble, ou aucune."
TOL = 1e-9                       # m : une abscisse sur un appui (ST.appuis_x est arrondi à 10⁻⁹)
COURT = 1e-6                     # m : un intervalle plus court entre deux racines ne donne pas de disposition (ses deux voisins le bordent)


def segments(barre: Dict) -> List[Tuple[str, float, float]]:
    """Les morceaux de la barre entre ses appuis, de gauche à droite : [(nom, x1, x2 (m))] — « débord gauche », « L1 »,
    « L2 »… (« travée » quand il n'y en a qu'une), « débord droit »."""
    ax = ST.appuis_x(barre)
    bornes = sorted({0.0, round(ST.longueur(barre), 9), *ax})
    out, k = [], 0
    for u, v in zip(bornes, bornes[1:]):
        if v <= ax[0] + TOL:
            nom = "débord gauche"
        elif u >= ax[-1] - TOL and len(ax) > 1:
            nom = "débord droit"
        else:
            k += 1
            nom = "travée" if len(barre["travees"]) == 1 else f"L{k}"
        out.append((nom, u, v))
    return out


def _part(ch: Dict, u: float, v: float, dernier: bool) -> List[Dict]:
    """La part de la charge ``ch`` portée par le morceau [u, v] de la barre : [] ou ses charges. Une charge triangulaire
    coupée : sa part uniforme et sa part triangulaire. Une force ou un couple posé sur un appui revient au morceau de
    droite, sauf au bout de la barre (la règle de rdm.poutres._repartir)."""
    a = ch["a"]
    if ch["type"] in ("P", "C"):
        return [ch] if u - TOL <= a and (a < v - TOL or dernier) else []
    b = ch["b"]
    x1, x2 = max(a, u), min(b, v)
    if x2 - x1 <= TOL:
        return []
    if x1 == a and x2 == b:
        return [ch]
    ch = dict(ch, entiere=ch)                                        # (la charge entière : l'âme lit sa longueur, ame._ponctuelle)
    if ch["type"] == "q":
        return [dict(ch, a=x1, b=x2)]
    croissante = ch.get("sens", PO.SENS[0]) == PO.SENS[0]
    q1, q2 = (ch["v"] * ((x - a) if croissante else (b - x)) / (b - a) for x in (x1, x2))
    petite, grande = sorted((q1, q2), key=abs)
    return ([dict(ch, type="q", v=petite, a=x1, b=x2)] if petite else []) + [dict(ch, v=grande - petite, a=x1, b=x2)]


def couper(barre: Dict, cas: Sequence[Dict]) -> Tuple[List[Dict], List[List[int]]]:
    """(les cas de la barre, chaque charge d'exploitation coupée aux appuis ; les rangs des morceaux de chaque cas donné). Un
    MORCEAU est un cas comme un autre — le nom, la nature, la courte durée du sien — avec deux clés de plus : « cas » (le
    rang du cas dont il vient) et « morceau » (sa travée ou son débord ; None : l'effort normal du cas). Un cas qui ne se
    coupe pas est rendu tel quel."""
    segs = segments(barre)
    coupe = len(segs) > 1 and not (barre.get("combinaisons") or {}).get("exploitation_bloc")
    out, rangs = [], []
    for i, c in enumerate(cas):
        morceaux = []
        if coupe and c["nature"] in EXPLOITATION:
            for k, (nom, u, v) in enumerate(segs):
                chs = [p for ch in c.get("charges") or [] if ch.get("v") for p in _part(ch, u, v, k == len(segs) - 1)]
                if chs:
                    morceaux.append(dict(c, N=0.0, N_troncons=None, charges=chs, cas=i, morceau=nom))
        if len(morceaux) < 2:
            morceaux = [c]
        elif c.get("N") or c.get("N_troncons"):
            morceaux.append(dict(c, charges=[], cas=i, morceau=None))
        rangs.append(list(range(len(out), len(out) + len(morceaux))))
        out += morceaux
    return out, rangs


def d_un_bloc(barre: Dict) -> bool:
    """La barre a-t-elle une charge d'exploitation sur plusieurs morceaux (l'option « Q d'un bloc » y compte) ?"""
    libre = dict(barre, combinaisons=dict(barre.get("combinaisons") or {}, exploitation_bloc=False))
    return any(len(r) > 1 for r in couper(libre, barre["cas"])[1])


def reunir(ou: Sequence[Tuple[float, float]]) -> List[Tuple[float, float]]:
    """Des intervalles [(x1, x2)…] mis bout à bout : triés, ceux qui se touchent réunis."""
    out: List[Tuple[float, float]] = []
    for x1, x2 in sorted(ou):
        if out and x1 <= out[-1][1] + TOL:
            out[-1] = (out[-1][0], max(out[-1][1], x2))
        else:
            out.append((x1, x2))
    return out


def _signes_N(cas: Sequence[Dict]) -> set:
    """Les signes (+1, −1) de l'effort normal de ces cas ; les deux pour le poids propre, qui suit celui des autres
    (statique.SuitLeSens)."""
    vs = [v for c in cas for v in ([t["N"] for t in c["N_troncons"]] if c.get("N_troncons") else
                                   [c.get("N") or 0.0] + ([-(c.get("N") or 0.0)] if c.get("suit_le_sens") else []))]
    return {s for s in (1, -1) if any(s * v > 0 for v in vs)}


def chercher(barre: Dict, cas: Sequence[Dict], sols: Sequence) -> List[Dict]:
    """Les dispositions défavorables des morceaux (``couper``), par superposition — ``sols`` : la solution de chaque cas (E·I
    compris, pour la flèche) : [{"jeu" (par source permanente, combinaisons.sources : vrai, son effet va dans le sens cherché
    — γ_G,sup —, faux : γ_G,inf), "s" (les rangs des cas et des morceaux présents), "ou" ([(x1, x2)…] : là où elle est la
    plus défavorable), "fleche" (les rangs des morceaux de barre dont elle donne la plus grande flèche)}]. [] quand rien n'est coupé.

    Avec un effort normal, chaque disposition est aussi prise avec tout ce qui l'augmente (de chaque signe présent) : les
    sources permanentes et les cas entiers qui en portent — N et M se vérifient ensemble."""
    if not any("morceau" in c for c in cas):
        return []
    srcs = CO.sources(cas)
    var = [i for i, c in enumerate(cas) if c["nature"] != CO.PERMANENT]
    lots = [[sols[i] for i in src] for src in srcs] + [[sols[i]] for i in var]
    bornes, bornes_f = set(), set()                                  # là où l'effet d'un cas change de signe : sur M et V ; sur la flèche
    for ls in lots:
        R = PO.Recherche(PO.combiner([getattr(s, "sol", s) for s in ls], [1.0] * len(ls)))
        bornes.update(R.points(PO.RUPTURE, PO.RACINE_V, PO.RACINE_M))
        bornes_f.update(R.points(PO.RUPTURE, PO.RACINE_F))
    effort_normal = {c["cas"]: i for i, c in enumerate(cas) if "morceau" in c and c["morceau"] is None}      # cas → le rang de son N
    signes = _signes_N(cas)
    N_src, N_var = [_signes_N([cas[i] for i in src]) for src in srcs], {i: _signes_N([cas[i]]) for i in var if "morceau" not in cas[i]}
    out: Dict[tuple, Dict] = {}

    def noter(valeurs: Sequence[float], x1: float, x2: float, fleche=None) -> None:
        """La disposition la plus défavorable, dans chaque sens, d'une grandeur dont ``valeurs`` est l'effet de chaque source
        et de chaque cas variable, sur [x1, x2]."""
        seuil = PO.NEGLIGEABLE * max(abs(v) for v in valeurs)
        for sens in (1.0, -1.0):
            s0 = {i for i, v in zip(var, valeurs[len(srcs):]) if sens * v > seuil}
            if not s0:
                continue
            jeu0 = tuple(sens * v >= -seuil for v in valeurs[:len(srcs)])
            for sN in (None, *signes):
                s = s0 | {i for i, ns in N_var.items() if sN in ns}
                s |= {effort_normal[cas[i]["cas"]] for i in s0 if cas[i].get("cas") in effort_normal}
                jeu = tuple(j or sN in ns for j, ns in zip(jeu0, N_src))
                d = out.setdefault((jeu, tuple(sorted(s))), {"ou": [], "fleche": set()})
                if fleche is None:
                    d["ou"].append((x1, x2))
                else:
                    d["fleche"].add(fleche)

    segs = segments(barre)
    for pts, cles in ((sorted(bornes), ("M_d", "V_d")), (sorted(bornes_f), ("f",))):
        for x1, x2 in zip(pts, pts[1:]):
            if x2 - x1 <= COURT:
                continue
            x = 0.5 * (x1 + x2)
            es = [[s.evaluer(x) for s in ls] for ls in lots]
            for cle in cles:
                if es[0][0][cle] is not None:                        # (la flèche sans E·I : rien)
                    noter([sum(e[cle] for e in ls) for ls in es], x1, x2,
                          next(k for k, (_, u, v) in enumerate(segs) if u - TOL <= x <= v + TOL) if cle == "f" else None)
    for j, a in enumerate(sols[0].appuis):
        noter([sum(s.appuis[j]["R"] for s in ls) for ls in lots], a["x"], a["x"])
    return [{"jeu": jeu, "s": s, "ou": reunir(d["ou"]), "fleche": sorted(d["fleche"])} for (jeu, s), d in out.items()]
