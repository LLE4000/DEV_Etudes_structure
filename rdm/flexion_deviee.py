# -*- coding: utf-8 -*-
"""LA FLEXION DÉVIÉE d'une barre droite dont y et z ne sont PAS les axes principaux de la section (une cornière : I_yz ≠ 0),
libre latéralement — bibliothèque standard seule (docs/site/BIBLIOTHEQUE_AUTRES.md § 13).

Une charge portée par le plan z donne M_y = M et M_z = 0 ; la section tourne quand même autour d'un axe OBLIQUE :

    courbure dans le plan de la charge   M/(E·I),  I = I_y − I_yz²/I_z          (jamais plus que I_y)
    courbure de côté                     |I_yz|/I_z fois la précédente           (la barre part de côté)
    contrainte au point (y ; z), de G    σ = M·(I_z·z − I_yz·y)/(I_y·I_z − I_yz²)

et l'on lit σ sur TOUT le contour (ses segments et ses arcs) : W = (I_y·I_z − I_yz²)/max|I_z·z − I_yz·y|, σ = M/W. Pour une
charge dans le plan y (flexion autour de z), y et z échangent leurs rôles. La somme M_u/W_u + M_v/W_v des deux flexions
principales n'est PAS la contrainte : les deux fibres extrêmes ne sont pas au même point (elle la dépasse de 1 à 67 % sur
les 233 cornières du catalogue).

DOMAINE : la charge passe par le centre de cisaillement (pas de torsion) et les appuis tiennent la barre de la même façon dans
les deux plans (la flèche de côté est alors proportionnelle à l'autre, et aucun moment latéral ne naît). Tenue latéralement
sur toute sa longueur, la barre ne fléchit que dans le plan de la charge : I = I_y et W = W_el,y, sans ce fichier.

Unités du catalogue : I en cm⁴, W en cm³ ; les points du contour en cm depuis G.
"""
from typing import Dict

from . import geometrie_plane as GP
from . import section_profils as SP


def est_deviee(p: Dict) -> bool:
    """Le profilé (sa fiche du catalogue) fléchit-il de côté quand on le charge dans le plan de z ou de y ? Oui dès que I_yz
    n'est pas nul : toutes les cornières, et elles seules (tests/test_rdm_flexion_deviee.py)."""
    return abs(float(p["Iyz"])) > 1e-9 * (float(p["Iy"]) + float(p["Iz"]))


def libre(p: Dict, axe: str) -> Dict:
    """La flexion autour de ``axe`` (« y » ou « z ») d'un profilé du catalogue LIBRE latéralement : {"I" (cm⁴), "W" (cm³),
    "lateral" (flèche de côté / flèche dans le plan de la charge), "y", "z" (cm, le point le plus sollicité, depuis G)}.
    I_y, I_z, I_yz et G sont ceux du catalogue ; le contour, celui de ses cotes (rdm/section_profils : arcs exacts)."""
    Iy, Iz, Iyz = float(p["Iy"]), float(p["Iz"]), float(p["Iyz"])
    det = Iy * Iz - Iyz * Iyz
    autre = Iz if axe == "y" else Iy
    ny, nz = (-Iyz, Iz) if axe == "y" else (Iy, -Iyz)                   # σ = M·(ny·y + nz·z)/det
    aretes = [e for c in SP.contours_famille(p["famille"], {k: float(v) for k, v in p["dims"].items()}) for e in c]
    (m, y, z) = max((abs(ny * q[0] + nz * q[1]), q[0], q[1])
                    for s in (1.0, -1.0) for q in [((q_[0] - p["yc"]) / 10.0, (q_[1] - p["zc"]) / 10.0) for q_ in GP.extremum(aretes, s * ny, s * nz)[1]])
    return {"I": det / autre, "W": det / m, "lateral": abs(Iyz) / autre, "y": y, "z": z}
