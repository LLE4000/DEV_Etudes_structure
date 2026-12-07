# -*- coding: utf-8 -*-
"""LA FIBRE D'ORIGINE et QUI L'A ENLEVÉE : pour chaque fibre extrême de la section (rdm/section_caracteristiques.py),
où était la fibre de la matière SANS outils (la réunion des pièces pleines), de combien elle a reculé, et les outils
(trous, entailles, coupes) qui ont enlevé la matière où elle était. C'est « avant : 550 · enlevée par ② » sur le dessin
et dans la note : le W haut du CHS 1 100 × 10,2 entaillé se lit sur la fibre à 544,894 mm (8 276,31 cm³), pas sur
l'ancienne à 550 (8 199,48 cm³ : ce qu'on lirait en gardant la fibre d'origine).

    fibres[k]["origine"]     = {"point", "points", "v", "W", "ecart"}
    fibres[k]["enlevee_par"] = [{"objet", "copie"}, ...]      (vide quand la fibre n'a pas bougé)

  point, points : la fibre de la réunion des pleins (mêmes règles que la fibre finale : le point le plus près de
                  l'aplomb de G) ; v : sa distance au G FINAL le long de la direction de la fibre (mm) ; W : I / v, le
                  module qu'on lirait en gardant la fibre d'origine (mm³) ; ecart : de combien la fibre a reculé (mm,
                  ≥ 0 ; 0 quand elle n'a pas bougé).

MÉTHODE : la réunion des pleins est classée sur l'ARRANGEMENT déjà calculé (rdm/geometrie_frontiere.py : aucune arête
n'est recoupée) ; sa fibre est l'extremum exact des segments et des arcs. Qui l'a enlevée : des points d'essai sur la
fibre d'origine (le milieu de chaque segment qui la porte, et ses points extrêmes), rentrés d'un rien dans la matière
(``RENTREE_RELATIVE`` × la taille, et au plus la moitié de l'écart) ; un point d'essai ENLEVÉ (dans un plein, hors de
la matière finale) désigne les outils qui l'enlèvent de chaque pièce où il est. Unités : mm, mm³.
"""
import math
from typing import Dict, List, Sequence

from . import geometrie_plane as GP

# une fibre qui a reculé de moins de ECART_RELATIF × la taille du modèle n'a pas bougé (cent fois la tolérance de
# longueur de l'arrangement, 10⁻⁹ : un reste d'arrondi n'est pas « enlevé »)
ECART_RELATIF = 1e-7
# de combien un point d'essai est rentré dans la matière (relatif à la taille), au plus la moitié de l'écart et au
# moins dix fois la tolérance : assez pour quitter le bord des outils, pas assez pour sortir de la couche enlevée
RENTREE_RELATIVE = 1e-6


def _pres_de_G(pts: Sequence, u: Sequence[float], G: Sequence[float]):
    perp = (-u[1], u[0])
    pg = perp[0] * G[0] + perp[1] * G[1]
    return min(pts, key=lambda p: abs(perp[0] * p[0] + perp[1] * p[1] - pg))


def origines(modele, car: Dict, tol: float) -> None:
    """Pose ``origine`` et ``enlevee_par`` dans chaque fibre de ``car["fibres"]`` (voir l'en-tête). ``modele`` :
    rdm/section_libre.Modele ; ``car`` : les caractéristiques de la matière finale ; ``tol`` : la tolérance (mm)."""
    pleins = [p["region"] for p in modele.pieces]
    arr = modele.arrangement
    morceaux = [m[0] for m in arr.matiere(lambda app: any(app[r] for r in pleins))] if pleins else []
    if not morceaux:
        return
    G = (car["yG"], car["zG"])
    seuil = ECART_RELATIF * arr.taille
    for f in car["fibres"].values():
        u = f["direction"]
        m0, pts = GP.extremum(morceaux, u[0], u[1], tol)
        point = _pres_de_G(pts, u, G)
        ecart = m0 - (u[0] * f["point"][0] + u[1] * f["point"][1])
        v0 = m0 - (u[0] * G[0] + u[1] * G[1])
        inertie = car.get(f["inertie"])
        enlevee = ecart > seuil
        f["origine"] = {"point": list(point), "points": [list(p) for p in pts], "v": v0,
                        "W": inertie / v0 if inertie is not None and v0 > 0.0 else None, "ecart": ecart if enlevee else 0.0}
        f["enlevee_par"] = _auteurs(modele, morceaux, u, m0, pts, ecart, tol) if enlevee else []


def _auteurs(modele, morceaux: Sequence, u: Sequence[float], m0: float, pts: Sequence, ecart: float, tol: float) -> List[Dict]:
    """Les outils qui ont enlevé la matière de la fibre d'origine, dans l'ordre de l'historique."""
    essais: List = []
    for e in morceaux:                                   # les segments qui PORTENT la fibre : leur milieu
        if not e.est_arc and min(u[0] * e.a[0] + u[1] * e.a[1], u[0] * e.b[0] + u[1] * e.b[1]) >= m0 - tol:
            essais.append(e.milieu())
    essais.extend(pts)
    rentree = max(10.0 * tol, min(RENTREE_RELATIVE * modele.arrangement.taille, 0.5 * ecart))
    regions = modele.regions
    qui = {i["region"]: (i["rang"], i["objet"], i["copie"]) for i in modele.instances}
    matiere = modele.expression()
    vus = set()
    for p in essais:
        q = (p[0] - rentree * u[0], p[1] - rentree * u[1])
        app = [r.contient(q) for r in regions]
        if matiere(app):
            continue                                     # ce point est encore de la matière : il n'est pas enlevé
        for region, outils in ((p_["region"], p_["outils"]) for p_ in modele.pieces):
            if app[region]:
                vus.update(t for t in outils if app[t])
    return [{"objet": o, "copie": k} for _, o, k in sorted(qui[t] for t in vus)]
