# -*- coding: utf-8 -*-
"""Les configurations courantes : des dimensions → un groupe de cordons, les
efforts au bon point et dans le bon sens, et les pièces du dessin.

Repère de chaque cas (plan de joint z = 0) :
- C1 recouvrement : plan de joint = interface des deux plats ; x le long de l'effort N, pièce
  rapportée B sur 0 ≤ x ≤ L_rec, |y| ≤ b/2 ;
- C2 jonction en T : plan de joint = face de A ; la pièce B debout, d'épaisseur t_B, le long de x ;
- C3 console : plan de joint = face du poteau ; x horizontal dans la face, y vertical (haut > 0),
  z vers l'extérieur ; le plat de la console est perpendiculaire à la face, d'épaisseur t le long de x ;
- C4 gousset : plan de joint = face d'appui ; le plat b_x × b_y posé à plat, origine à son coin bas-gauche ;
- C5 platine d'about : plan de joint = face de la platine ; profilé centré, semelles le long de x
  (axe fort de l'EN 1993 = x), âme le long de y ;
- C6 tube sur platine : idem, tube centré ;
- C7 bout à bout : plan de joint = plan du plat ; cordon le long de y (largeur b), effort N le long de x — soudé
  partiellement d'UNE seule face, plan de joint = section du plat : x dans l'épaisseur, y le long du cordon, z le long de N ;
- C8 cordons libres : tel que saisi — segments et arcs.

TYPE DE JONCTION d'une pièce rapportée posée en T (C2, C3, C5, C6) — ``jonction`` :
- « angle » : cordons d'angle (une ou deux faces), gorge a ;
- « partielle » : pénétration partielle p par face (§4.7.2), p ≤ t ; avec un cordon de renfort de
  gorge a_r, cordon à pénétration profonde de gorge p + a_r (§4.5.2(3)) ; sans renfort, gorge p
  parallèle à la face d'appui, dans la BANDE [face − p ; face] de l'épaisseur de la pièce (trois
  lignes de Simpson, ``cordon.lignes_bande``) ; deux faces avec p₁ + p₂ ≥ t et c = t − 2p ≤
  min(t/5 ; 3 mm) ⇒ traitée comme pleine (§4.7.3) ; une face avec p = t ⇒ pleine (§4.7.1) ;
- « pleine » : pleine pénétration — la soudure vaut la pièce (§4.7.1) : trois lignes de gorge
  (bords et milieu, poids de Simpson) qui rendent la section t·l de la pièce, vérifiées au métal
  de base. C'est le cas d'une cornière reconstituée de deux plats épais soudés à pleine pénétration.

Soudure DISCONTINUE : chaque configuration accepte ``troncons = {"n": k, "l": mm}`` (n = 0 :
cordon continu) ; les cordons droits et les pourtours deviennent k tronçons de l mm
régulièrement répartis (``trace.py``) — refusés quand la pénétration partielle traverse la
pièce (``refuser_troncons``). Les efforts se saisissent en kN et kN·m dans le sens
du dessin ; ``efforts`` les convertit en N et N·mm au point de référence. ``pieces`` décrit
les pièces pour le dessin (polygones dans le plan de joint, mm, profilés du catalogue).
"""
import math
from typing import Dict, List, Optional, Tuple

import numpy as np

from acier import ecriture as ECR
from acier import materiaux as MA

from .affichage import ecart, nombre, saisie
from .cordon import Cordon, beta_Lw, cordon_angle, cordon_bout_a_bout, cordon_bout_a_bout_T, lignes_bande, lignes_pleine_penetration
from .groupe import Efforts
from . import trace as TR
# les cordons libres (C8) vivent dans ``libres.py`` depuis le 04/12/2026 : leurs noms restent lisibles ici (CF.CONTINU,
# CF.ELEMENT_SEGMENT, CF.elements_c8… : l'écran, le garde-corps et les tests les lisent par ce module)
from .libres import (CONTINU, ELEMENT_ARC, ELEMENT_SEGMENT, _kn, _knm, _tr, balayage_element, c8, cordons_longs, elements_c8,  # noqa: F401
                     face_partielle, morceau_element, point_haut as _point_haut)

CONFIGS: Dict[str, Dict] = {
    "C1": {"libelle": "Recouvrement", "vue": "plan",
           "description": "Deux plats à recouvrement : cordons latéraux (cisaillés le long) et frontaux (sollicités en travers)."},
    "C2": {"libelle": "Jonction en T", "vue": "elevation",
           "description": "Pièce debout soudée sur une face — cordons d'angle, pénétration partielle ou pleine : arrachement, cisaillement, flexion du T."},
    "C3": {"libelle": "Console fléchie", "vue": "elevation",
           "description": "Plat en console soudé sur l'aile d'un poteau : V à l'excentricité e → flexion + cisaillement des cordons verticaux."},
    "C4": {"libelle": "Gousset en torsion", "vue": "plan",
           "description": "Plat posé à plat sur l'aile d'un poteau, soudé sur un à quatre côtés, chargé dans son plan hors du centre : torsion + cisaillement."},
    "C5": {"libelle": "Platine d'about de profilé", "vue": "face",
           "description": "Profilé du catalogue soudé sur une platine : semelles et âme (cordons d'angle, pénétration partielle ou pleine) sous N, V, M, T."},
    "C6": {"libelle": "Tube sur platine", "vue": "face",
           "description": "Tube rond, carré ou rectangulaire soudé sur son pourtour, en continu ou par tronçons : N, V, M, T."},
    "C7": {"libelle": "Bout à bout", "vue": "plan",
           "description": "Pleine pénétration : la pièce gouverne ; pénétration partielle : cordon de gorge = pénétration."},
    "C8": {"libelle": "Cordons libres", "vue": "plan",
           "description": "N'importe quelle géométrie : segments et arcs, continus ou par tronçons, et six composantes d'effort au point de référence."},
}
JONCTIONS = {"angle": "cordons d'angle", "partielle": "pénétration partielle", "pleine": "pleine pénétration"}

# efforts de chaque cas : (clé, libellé, unité, aide — le sens est celui du dessin)
EFFORTS: Dict[str, List[Tuple[str, str, str, str]]] = {
    "C1": [("N", "N (kN)", "kN", "Traction dans le plat rapporté, le long des cordons latéraux (> 0 : tire la pièce B)."),
           ("V", "V (kN)", "kN", "Effort transversal dans le plan des plats, en travers des cordons latéraux.")],
    "C2": [("N", "N (kN)", "kN", "Arrachement de la pièce debout (> 0 : traction perpendiculaire à la face)."),
           ("Va", "V∥ (kN)", "kN", "Cisaillement le long de la jonction."),
           ("Vp", "V⊥ (kN)", "kN", "Cisaillement dans la face, en travers de la jonction."),
           ("M", "M (kN·m)", "kN·m", "Flexion de la pièce debout autour de la jonction (repris par le couple des deux cordons).")],
    "C3": [("V", "V (kN)", "kN", "Charge verticale vers le bas à l'extrémité, à l'excentricité e de la face du poteau."),
           ("N", "N (kN)", "kN", "Traction horizontale dans la console (> 0 : tire la console hors du poteau), à mi-hauteur.")],
    "C4": [("V", "V (kN)", "kN", "Effort dans le plan du plat, vertical sur le dessin (> 0 vers le bas), au point (x_V ; y_V)."),
           ("H", "H (kN)", "kN", "Effort dans le plan du plat, horizontal (> 0 vers la droite), au même point."),
           ("N", "N (kN)", "kN", "Arrachement du plat (> 0 : tire le plat hors de l'appui), au même point.")],
    "C5": [("N", "N (kN)", "kN", "Effort normal (> 0 : traction, tire le profilé hors de la platine)."),
           ("Vz", "V_z (kN)", "kN", "Cisaillement selon l'âme (axe fort ; > 0 vers le haut du dessin)."),
           ("Vy", "V_y (kN)", "kN", "Cisaillement selon les semelles (axe faible ; > 0 vers la droite du dessin)."),
           ("My", "M_y (kN·m)", "kN·m", "Flexion d'axe fort (> 0 : tend la semelle supérieure)."),
           ("Mz", "M_z (kN·m)", "kN·m", "Flexion d'axe faible (> 0 : tend le bout de semelle de gauche)."),
           ("T", "T (kN·m)", "kN·m", "Torsion autour de l'axe du profilé.")],
    "C6": [("N", "N (kN)", "kN", "Effort normal (> 0 : traction)."),
           ("Vz", "V_z (kN)", "kN", "Cisaillement vertical sur le dessin (> 0 vers le haut)."),
           ("Vy", "V_y (kN)", "kN", "Cisaillement horizontal sur le dessin (> 0 vers la droite)."),
           ("My", "M_y (kN·m)", "kN·m", "Flexion autour de l'axe horizontal (> 0 : tend le haut)."),
           ("Mz", "M_z (kN·m)", "kN·m", "Flexion autour de l'axe vertical (> 0 : tend la gauche)."),
           ("T", "T (kN·m)", "kN·m", "Torsion autour de l'axe du tube.")],
    "C7": [("N", "N (kN)", "kN", "Traction perpendiculaire à la soudure, dans le plan du plat."),
           ("V", "V (kN)", "kN", "Cisaillement le long de la soudure, dans le plan du plat."),
           ("M", "M (kN·m)", "kN·m", "Flexion dans le plan du plat (> 0 : tend le bord y < 0, en bas du dessin).")],
    "C8": [("N", "N (kN)", "kN", "Normal au plan de joint (> 0 : arrachement)."),
           ("Vx", "V_x (kN)", "kN", "Dans le plan, selon x."), ("Vy", "V_y (kN)", "kN", "Dans le plan, selon y."),
           ("Mx", "M_x (kN·m)", "kN·m", "Flexion, vecteur selon x (> 0 : tend y > 0)."),
           ("My", "M_y (kN·m)", "kN·m", "Flexion, vecteur selon y (> 0 : comprime x > 0)."),
           ("Mz", "M_z (kN·m)", "kN·m", "Torsion autour de la normale.")],
}

POTEAU_DEFAUT = "HEB 200"

PARAMS_DEFAUT: Dict[str, Dict] = {
    "C1": {"b": 100.0, "tB": 10.0, "tA": 10.0, "L_rec": 120.0, "lateraux": True, "frontaux": 1, "a": 5.0, "retours": False,
           "troncons": dict(CONTINU), "nuance_A": "S235", "nuance_B": "S235"},
    "C2": {"l": 200.0, "tB": 10.0, "tA": 12.0, "deux_cordons": True, "a": 5.0, "retours": False, "troncons": dict(CONTINU),
           "jonction": "angle", "p": 6.0, "renfort": 0.0, "nuance_A": "S235", "nuance_B": "S235"},
    "C3": {"h": 200.0, "t": 10.0, "e": 150.0, "deux_cordons": True, "a": 5.0, "retours": False, "troncons": dict(CONTINU),
           "jonction": "angle", "p": 6.0, "renfort": 0.0, "poteau": POTEAU_DEFAUT, "nuance_A": "S235", "nuance_B": "S235"},
    "C4": {"bx": 200.0, "by": 150.0, "t": 10.0, "cotes": ["gauche", "haut", "bas"], "a": 5.0, "retours": False,
           "troncons": dict(CONTINU), "xV": 250.0, "yV": 75.0, "poteau": POTEAU_DEFAUT, "nuance_A": "S235", "nuance_B": "S235"},
    "C5": {"profil": "IPE 200", "a_f": 5.0, "a_w": 4.0, "semelles": "deux faces", "ame": True, "retours": True,
           "jonction_semelles": "angle", "p_f": 6.0, "renfort_f": 0.0, "jonction_ame": "angle", "p_w": 4.0, "renfort_w": 0.0,
           "troncons_semelles": dict(CONTINU), "troncons_ame": dict(CONTINU), "tp": 15.0, "nuance_A": "S235", "nuance_B": "S235"},
    "C6": {"profil": "SHS 100x100x5", "a": 4.0, "troncons": dict(CONTINU), "jonction": "angle", "p": 4.0, "renfort": 0.0, "tp": 15.0,
           "nuance_A": "S235", "nuance_B": "S235"},
    "C7": {"b": 150.0, "t": 12.0, "penetration": "pleine", "p": 5.0, "deux_faces": True, "nuance_A": "S235", "nuance_B": "S235"},
    "C8": {"elements": [{"type": "segment", "x1": -50.0, "y1": -100.0, "x2": -50.0, "y2": 100.0, "a": 5.0, "cote": -1, "retours": False,
                         "troncons": dict(CONTINU)},
                        {"type": "segment", "x1": 50.0, "y1": -100.0, "x2": 50.0, "y2": 100.0, "a": 5.0, "cote": 1, "retours": False,
                         "troncons": dict(CONTINU)}],
           "xR": 0.0, "yR": 0.0, "zR": 0.0, "nuance_A": "S235", "nuance_B": "S235"},
}
EFFORTS_DEFAUT: Dict[str, Dict[str, float]] = {
    "C1": {"N": 80.0, "V": 0.0}, "C2": {"N": 40.0, "Va": 0.0, "Vp": 0.0, "M": 1.0}, "C3": {"V": 60.0, "N": 0.0},
    "C4": {"V": 40.0, "H": 0.0, "N": 0.0}, "C5": {"N": 0.0, "Vz": 60.0, "Vy": 0.0, "My": 30.0, "Mz": 0.0, "T": 0.0},
    "C6": {"N": 50.0, "Vz": 20.0, "Vy": 0.0, "My": 5.0, "Mz": 0.0, "T": 0.0}, "C7": {"N": 200.0, "V": 0.0, "M": 0.0},
    "C8": {"N": 0.0, "Vx": 0.0, "Vy": -60.0, "Mx": 9.0, "My": 0.0, "Mz": 0.0},
}

def _droit(nom, p1, p2, a, cote, retours, tr, constructeur=cordon_angle, **kw) -> List[Cordon]:
    return TR.cordons_droits_ou_troncons(nom, p1, p2, a, cote, retours, tr, constructeur=constructeur, **kw)


def _profil(nom: str) -> Dict:
    from acier.profiles import catalogue as CAT
    rec = CAT.par_nom().get(nom)
    if rec is None:
        raise ValueError(f"profilé inconnu au catalogue : {nom}")
    return rec


def _poteau(p: Dict) -> Optional[Dict]:
    """Le profilé support (aile de poteau) du dessin, ou None pour un plat."""
    nom = p.get("poteau") or ""
    if not nom or nom == "plat":
        return None
    return _profil(nom)


# ------------------------------------------------------------------ jonction d'une pièce en T
def borne_penetration(nom: str, p: float, t: float) -> None:
    """Une pénétration ne peut pas dépasser l'épaisseur de la pièce qu'elle pénètre (audit du 28/11/2026, SDR-03) :
    p > t est REFUSÉ, un refus nommé (avant, p = 16 mm sur un plat de 12 mm était calculé, et proposé par le sélecteur
    comme « la plus petite pénétration qui tient »)."""
    if t > 0 and float(p) > float(t) + 1e-9:
        raise ValueError(f"{nom} : pénétration p = {ecart(float(p), float(t))} mm plus grande que l'épaisseur t = {saisie(float(t))} mm de la pièce "
                         "— une pénétration se mesure dans l'épaisseur, p ≤ t")


def note_traversante(nom: str, p: float, t: float) -> str:
    """La note d'une pénétration d'une face qui traverse la pièce (p = t) : c'est une pleine pénétration (§4.7.1)."""
    return (f"{nom} : pénétration p = {saisie(float(p))} mm = épaisseur t = {saisie(float(t))} mm d'une seule face → la soudure traverse la pièce : "
            "pleine pénétration, la pièce gouverne (EN 1993-1-8 §4.7.1)")


def texte_traverse(p: float, t: float, deux_faces: bool) -> str:
    """« p₁ + p₂ = 12 mm ≥ t = 10 mm » (``p`` : la somme des deux faces), « p = t = 10 mm » d'une seule : elle traverse la pièce."""
    return f"p₁ + p₂ = {ecart(float(p), float(t))} mm ≥ t = {saisie(float(t))} mm" if deux_faces else f"p = t = {saisie(float(t))} mm"


def refuser_troncons(nom: str, p: float, t: float, deux_faces: bool, *troncons: Dict) -> None:
    """Des ``troncons`` sur une pénétration p (la somme des deux faces) qui TRAVERSE la pièce sont REFUSÉS (audit du 23/12/2026,
    SOUD-10) : c'est une soudure bout à bout, qui ne se pose pas par tronçons (EN 1993-1-8 §4.3.4) — la règle des gabarits, des
    cordons libres (``libres.penetrations``) et du garde-corps. Avant, ils étaient oubliés et la pièce comptée soudée sur toute sa
    longueur : C2 l 600, t 10, p 6, 3 × 60, N 450 kN, 600 mm comptés au lieu de 180, 31,9 % au lieu de 106,4 %."""
    if any(tr["n"] >= 1 for tr in troncons):
        raise ValueError(f"{nom} : {texte_traverse(p, t, deux_faces)}, la pénétration traverse la pièce — une soudure bout à bout ne se pose pas "
                         "par tronçons (EN 1993-1-8 §4.3.4) : souder en continu, ou réduire p")


def jonction_T(nom: str, p1, p2, t: float, jonction: str, a: float, p: float, renfort: float, deux_faces: bool,
               retours: bool, tr: Dict, notes: List[str], faces: Tuple[str, str] = ("1", "2")) -> List[Cordon]:
    """Les cordons du bord d'une pièce rapportée d'épaisseur t, debout sur la face
    d'appui le long de son plan moyen p1 → p2 : face « 1 » à +n·t/2 (n = normale à
    gauche du sens de parcours), face « 2 » à −n·t/2.
    - angle : cordon d'angle de gorge a sur chaque face (ou la face 1 seule) ;
    - partielle : pénétration p par face, p ≤ t (``borne_penetration``) ; cordon de
      renfort a_r ⇒ gorge p + a_r en cordon d'angle à pénétration profonde (§4.5.2(3)) ;
      sans renfort, la bande [face − p ; face] dans la pièce (``face_partielle``) ;
      règle du T (§4.7.3) : deux faces, 2p ≥ t et t − 2p ≤ min(t/5 ; 3) ⇒ pleine ;
      une face avec p = t : la soudure traverse la pièce ⇒ pleine (§4.7.1) ; par
      tronçons, ces deux-là sont refusées (``refuser_troncons``) ;
    - pleine : trois lignes de gorge (bords ±t/2 à t/6, milieu à 2t/3) vérifiées au
      métal de base (§4.7.1)."""
    P1 = np.array([float(p1[0]), float(p1[1]), 0.0])
    P2 = np.array([float(p2[0]), float(p2[1]), 0.0])
    ea = (P2 - P1) / (np.linalg.norm(P2 - P1) or 1.0)
    n = np.cross(np.array([0.0, 0.0, 1.0]), ea)                  # normale à GAUCHE du sens de parcours
    f1 = (P1 + n * t / 2, P2 + n * t / 2, -1)                      # face 1 : la pièce est à droite du cordon
    f2 = (P1 - n * t / 2, P2 - n * t / 2, +1)                      # face 2 : à gauche
    nom1, nom2 = (f"{nom} {faces[0]}".strip(), f"{nom} {faces[1]}".strip())
    if jonction == "pleine":
        return lignes_pleine_penetration(nom, tuple(P1[:2]), tuple(P2[:2]), t, cote=-1)   # bord 1 du côté de la face 1 (à gauche du parcours)
    if jonction == "partielle":
        p = float(p)
        borne_penetration(nom, p, t)
        if deux_faces and 2.0 * p >= t - 1e-9 and (t - 2.0 * p) <= min(t / 5.0, 3.0) + 1e-9:
            refuser_troncons(nom, 2.0 * p, t, True, tr)
            notes.append(f"{nom} : pénétration partielle des deux faces avec p₁ + p₂ = {ecart(2 * p, t)} ≥ t = {saisie(t)} mm et "
                         f"c = {ecart(max(0.0, t - 2 * p), min(t / 5.0, 3.0))} ≤ min(t/5 ; 3 mm) → traitée comme pleine pénétration "
                         "(EN 1993-1-8 §4.7.3)")
            return lignes_pleine_penetration(nom, tuple(P1[:2]), tuple(P2[:2]), t, cote=-1)   # bord 1 du côté de la face 1 (à gauche du parcours)
        if not deux_faces and p >= t - 1e-9:
            refuser_troncons(nom, p, t, False, tr)
            notes.append(note_traversante(nom, p, t))
            return lignes_pleine_penetration(nom, tuple(P1[:2]), tuple(P2[:2]), t, cote=-1)
        out = []
        for (q1, q2, cote), nm in ((f1, nom1), (f2, nom2)):
            out += face_partielle(nm, q1, q2, cote, p, renfort, retours, tr)
            if not deux_faces:
                break
        return out
    out = _droit(nom1, tuple(f1[0][:2]), tuple(f1[1][:2]), a, f1[2], retours, tr)
    if deux_faces:
        out += _droit(nom2, tuple(f2[0][:2]), tuple(f2[1][:2]), a, f2[2], retours, tr)
    return out


def _desc_jonction(jonction: str, a: float, p: float, renfort: float, deux: bool, t: float) -> Dict:
    return {"type": jonction, "a": float(a), "p": float(p), "renfort": float(renfort), "deux_faces": bool(deux), "t": float(t)}


# ------------------------------------------------------------------ C1 recouvrement
def c1(p: Dict, e: Dict) -> Dict:
    b, L, a = float(p["b"]), float(p["L_rec"]), float(p["a"])
    ret = bool(p.get("retours", False))
    tr = _tr(p)
    cs: List[Cordon] = []
    disc = []
    if p.get("lateraux", True):
        cs += _droit("latéral haut", (0, b / 2), (L, b / 2), a, -1, ret, tr)
        cs += _droit("latéral bas", (0, -b / 2), (L, -b / 2), a, +1, ret, tr)
        if tr["n"] >= 1:
            disc.append({"nom": "cordons latéraux", "cordons": "latéral", "n": tr["n"], "l": tr["l"], "espacement": TR.espacement_troncons(L, False, tr["n"], tr["l"])})
    nf = int(p.get("frontaux", 1))
    if nf >= 1:    # le bout du plat B (dessus) soudé sur A : visible de dessus
        cs.append(cordon_angle("frontal (bout de B)", (0, -b / 2), (0, b / 2), a, cote=-1, retours=ret))
    if nf >= 2:
        # le bout du plat A (dessous) soudé SOUS B, à x > L : ses ailes suivent B (+x) et le bout de A (−z). Tiré par N > 0, B s'en
        # va vers +x et A vers −x : la gorge est tendue, n_t = (x + z)/√2, celle du bout de B (côté −1). Avant (audit du
        # 23/12/2026, SOUD-14), le côté +1 donnait (z − x)/√2 : σ⊥ de signe contraire, et σ⊥ et τ⊥ échangés dès qu'un effort sort
        # du plan (« Personnaliser », puis N, M_x, M_y)
        cs.append(cordon_angle("frontal (bout de A)", (L, -b / 2), (L, b / 2), a, cote=-1, retours=ret, dessous=True))
    eff = Efforts(Vx=_kn(e.get("N", 0)), Vy=_kn(e.get("V", 0)), reference=(L / 2, 0.0, 0.0))
    # L_j, la longueur du recouvrement DANS LE SENS de l'effort (§4.11(3)) : L_rec pour N, que les latéraux portent sur leur longueur ; b pour
    # V, que les frontaux portent sur la leur. Avant (relecture du 24/12/2026), V ne lisait que L_rec : b 800, L_rec 100, a 3, V 1 000 kN :
    # 90,3 % « Conforme » au lieu de 106,9 %
    L_j = max(L if p.get("lateraux", True) else 0.0, b if nf >= 1 and eff.Vy else 0.0)
    blw = beta_Lw(L_j, a)
    pieces = {"vue": "plan", "A": [(-L * 0.6, -b * 0.75), (L, -b * 0.75), (L, b * 0.75), (-L * 0.6, b * 0.75)],
              "B": [(0, -b / 2), (L * 1.6, -b / 2), (L * 1.6, b / 2), (0, b / 2)], "tA": float(p["tA"]), "tB": float(p["tB"]),
              "L": L, "L_j": L_j, "b": b, "t_min": min(float(p["tA"]), float(p["tB"])), "a": a, "frontaux": nf, "lateraux": bool(p.get("lateraux", True))}
    return {"cordons": cs, "efforts": eff, "beta_Lw": blw, "pieces": pieces, "discontinu": disc, "notes": []}


# ------------------------------------------------------------------ C2 jonction en T
def c2(p: Dict, e: Dict) -> Dict:
    l, tB, a = float(p["l"]), float(p["tB"]), float(p["a"])
    ret = bool(p.get("retours", False))
    tr = _tr(p)
    notes: List[str] = []
    jon = p.get("jonction", "angle")
    cs = jonction_T("cordon", (0, 0), (l, 0), tB, jon, a, float(p.get("p", 6.0)), float(p.get("renfort", 0.0)),
                    bool(p.get("deux_cordons", True)), ret, tr, notes)
    disc = [{"nom": "cordons de la jonction", "cordons": "cordon", "n": tr["n"], "l": tr["l"], "espacement": TR.espacement_troncons(l, False, tr["n"], tr["l"])}] \
        if tr["n"] >= 1 and jon != "pleine" else []
    eff = Efforts(N=_kn(e.get("N", 0)), Vx=_kn(e.get("Va", 0)), Vy=_kn(e.get("Vp", 0)), Mx=_knm(e.get("M", 0)),
                  reference=(l / 2, 0.0, 0.0))
    pieces = {"vue": "elevation", "tA": float(p["tA"]), "tB": tB, "l": l, "hB": max(120.0, 6 * tB), "t_min": min(float(p["tA"]), tB),
              "jonction": _desc_jonction(jon, a, float(p.get("p", 6.0)), float(p.get("renfort", 0.0)), bool(p.get("deux_cordons", True)), tB),
              "t_rapporte": tB}
    return {"cordons": cs, "efforts": eff, "beta_Lw": 1.0, "pieces": pieces, "discontinu": disc, "notes": notes}


# ------------------------------------------------------------------ C3 console
def c3(p: Dict, e: Dict) -> Dict:
    h, t, ex, a = float(p["h"]), float(p["t"]), float(p["e"]), float(p["a"])
    ret = bool(p.get("retours", False))
    tr = _tr(p)
    notes: List[str] = []
    jon = p.get("jonction", "angle")
    # le plat est debout sur la face, son plan moyen est l'axe y (x = 0) ; parcouru de haut en bas, la face 1
    # (à gauche du parcours) est la face DROITE (x = +t/2) : « cordon droit »
    cs = jonction_T("cordon", (0, h / 2), (0, -h / 2), t, jon, a, float(p.get("p", 6.0)), float(p.get("renfort", 0.0)),
                    bool(p.get("deux_cordons", True)), ret, tr, notes, faces=("droit", "gauche"))
    disc = [{"nom": "cordons verticaux", "cordons": "cordon", "n": tr["n"], "l": tr["l"], "espacement": TR.espacement_troncons(h, False, tr["n"], tr["l"])}] \
        if tr["n"] >= 1 and jon != "pleine" else []
    eff = Efforts(Vy=-_kn(e.get("V", 0)), N=_kn(e.get("N", 0)), reference=(0.0, 0.0, ex))
    pot = _poteau(p)
    t_sup = pot["tf"] if pot else t
    pieces = {"vue": "elevation", "h": h, "t": t, "e": ex, "longueur": ex * 1.35, "t_min": min(t, t_sup), "poteau": pot,
              "jonction": _desc_jonction(jon, a, float(p.get("p", 6.0)), float(p.get("renfort", 0.0)), bool(p.get("deux_cordons", True)), t),
              "t_rapporte": t}
    return {"cordons": cs, "efforts": eff, "beta_Lw": 1.0, "pieces": pieces, "discontinu": disc, "notes": notes}


# ------------------------------------------------------------------ C4 gousset
def c4(p: Dict, e: Dict) -> Dict:
    bx, by, a = float(p["bx"]), float(p["by"]), float(p["a"])
    ret = bool(p.get("retours", False))
    tr = _tr(p)
    cotes = p.get("cotes", ["gauche"])
    cs: List[Cordon] = []
    disc = []
    longueurs = []                                               # (un gousset posé à plat, sans βLw : ``controles.joint_long`` le dit)
    for nom, p1, p2, cote, L in (("gauche", (0, 0), (0, by), -1, by), ("droite", (bx, 0), (bx, by), +1, by),
                                 ("bas", (0, 0), (bx, 0), +1, bx), ("haut", (0, by), (bx, by), -1, bx)):
        if nom in cotes:
            longueurs.append(([{"nom": nom, "a": a}], L))
            cs += _droit(nom, p1, p2, a, cote, ret, tr)
            if tr["n"] >= 1:
                disc.append({"nom": f"côté {nom}", "cordons": nom, "n": tr["n"], "l": tr["l"],
                             "espacement": TR.espacement_troncons(L, False, tr["n"], tr["l"])})
    xV, yV = float(p.get("xV", bx)), float(p.get("yV", by / 2))
    eff = Efforts(Vy=-_kn(e.get("V", 0)), Vx=_kn(e.get("H", 0)), N=_kn(e.get("N", 0)), reference=(xV, yV, 0.0))
    pot = _poteau(p)
    t_sup = pot["tf"] if pot else float(p["t"])
    # l'appui A couvre la zone soudée ; le plat B déborde jusqu'au point d'application (porte-à-faux)
    pieces = {"vue": "plan", "A": [(-25, -30), (bx + 25, -30), (bx + 25, by + 30), (-25, by + 30)],
              "B": [(0, 0), (max(bx, xV + 20), 0), (max(bx, xV + 20), by), (0, by)], "bx": bx, "by": by,
              "t": float(p["t"]), "xV": xV, "yV": yV, "t_min": min(float(p["t"]), t_sup), "poteau": pot, "a": a, "cotes": list(cotes),
              "longs": cordons_longs(longueurs)}
    return {"cordons": cs, "efforts": eff, "beta_Lw": 1.0, "pieces": pieces, "discontinu": disc, "notes": []}


# ------------------------------------------------------------------ C5 platine d'about
def c5(p: Dict, e: Dict) -> Dict:
    rec = _profil(p["profil"])
    h, b, tw, tf, r = rec["h"], rec["b"], rec["tw"], rec["tf"], rec.get("r", rec.get("r1", 0.0))
    af, aw = float(p["a_f"]), float(p["a_w"])
    ret = bool(p.get("retours", True))
    trf, trw = _tr(p, "troncons_semelles"), _tr(p, "troncons_ame")
    notes: List[str] = []
    jf, jw = p.get("jonction_semelles", "angle"), p.get("jonction_ame", "angle")
    pf, rf = float(p.get("p_f", 6.0)), float(p.get("renfort_f", 0.0))
    pw, rw = float(p.get("p_w", 4.0)), float(p.get("renfort_w", 0.0))
    deux = p.get("semelles", "deux faces") == "deux faces"
    cs: List[Cordon] = []
    disc = []
    if jf == "angle":
        cs += _droit("semelle sup. ext.", (-b / 2, h / 2), (b / 2, h / 2), af, -1, ret, trf)
        cs += _droit("semelle inf. ext.", (-b / 2, -h / 2), (b / 2, -h / 2), af, +1, ret, trf)
        if deux:
            x0 = tw / 2 + r
            for nom, p1, p2, cote in (("semelle sup. int. droite", (x0, h / 2 - tf), (b / 2, h / 2 - tf), +1),
                                      ("semelle sup. int. gauche", (-b / 2, h / 2 - tf), (-x0, h / 2 - tf), +1),
                                      ("semelle inf. int. droite", (x0, -h / 2 + tf), (b / 2, -h / 2 + tf), -1),
                                      ("semelle inf. int. gauche", (-b / 2, -h / 2 + tf), (-x0, -h / 2 + tf), -1)):
                tri = {"n": min(trf["n"], 1), "l": trf["l"]} if trf["n"] >= 1 else trf
                cs += _droit(nom, p1, p2, af, cote, ret, tri)
    elif jf == "partielle" and deux and not (2.0 * pf >= tf - 1e-9 and (tf - 2.0 * pf) <= min(tf / 5.0, 3.0) + 1e-9):
        # pénétration partielle des deux faces (hors règle du T) : la face EXTÉRIEURE sur toute la largeur b, la face
        # INTÉRIEURE en deux segments de ±x0 à ±b/2 comme en cordons d'angle — au droit de l'âme et des congés
        # (t_w + 2r), la face intérieure de la semelle n'existe pas (audit du 28/11/2026, SDR-04 : avant, la face
        # intérieure courait sur b, à travers l'âme ; IPE 200, p_f 3, M_y 30 : η = 84,5 % au lieu de 94,7 % — 95,2 % avec la
        # bande de pénétration de SDR-01)
        for nom, y, sens in (("semelle sup.", h / 2 - tf / 2, +1), ("semelle inf.", -h / 2 + tf / 2, -1)):
            cs += jonction_T(nom, (-b / 2 * sens, y), (b / 2 * sens, y), tf, jf, af, pf, rf, False, ret, trf, notes, faces=("ext.", "int."))
        x0 = tw / 2 + r
        tri = {"n": min(trf["n"], 1), "l": trf["l"]} if trf["n"] >= 1 else trf
        for nom, p1, p2, cote in (("semelle sup. int. droite", (x0, h / 2 - tf), (b / 2, h / 2 - tf), +1),
                                  ("semelle sup. int. gauche", (-b / 2, h / 2 - tf), (-x0, h / 2 - tf), +1),
                                  ("semelle inf. int. droite", (x0, -h / 2 + tf), (b / 2, -h / 2 + tf), -1),
                                  ("semelle inf. int. gauche", (-b / 2, -h / 2 + tf), (-x0, -h / 2 + tf), -1)):
            cs += face_partielle(nom, p1, p2, cote, pf, rf, ret, tri)
    else:
        # pénétration (pleine, partielle d'une face, ou des deux faces traitée comme pleine) sur l'épaisseur de chaque
        # semelle : plan moyen à ±(h/2 − tf/2)
        for nom, y, sens in (("semelle sup.", h / 2 - tf / 2, +1), ("semelle inf.", -h / 2 + tf / 2, -1)):
            cs += jonction_T(nom, (-b / 2 * sens, y), (b / 2 * sens, y), tf, jf, af, pf, rf, deux, ret, trf, notes, faces=("ext.", "int."))
    # la soudure discontinue se DÉCLARE quelle que soit la jonction, comme en C2 et C3 (audit du 23/12/2026, SOUD-07 : avant, en
    # pénétration partielle, ni l'espacement, ni le tronçon à chaque bout, ni l'ambiance n'étaient contrôlés — « Conforme »)
    if trf["n"] >= 1 and jf != "pleine":
        disc.append({"nom": "semelles", "cordons": "semelle", "n": trf["n"], "l": trf["l"], "espacement": TR.espacement_troncons(b, False, trf["n"], trf["l"])})
    if p.get("ame", True):
        d = h / 2 - tf - r
        if jw == "angle":
            cs += _droit("âme droite", (tw / 2, -d), (tw / 2, d), aw, +1, ret, trw)
            cs += _droit("âme gauche", (-tw / 2, -d), (-tw / 2, d), aw, -1, ret, trw)
        else:   # parcourue de haut en bas : la face 1 (à gauche du parcours) est la face droite (x = +tw/2)
            cs += jonction_T("âme", (0, d), (0, -d), tw, jw, aw, pw, rw, True, ret, trw, notes, faces=("droite", "gauche"))
        if trw["n"] >= 1 and jw != "pleine":
            disc.append({"nom": "âme", "cordons": "âme", "n": trw["n"], "l": trw["l"], "espacement": TR.espacement_troncons(2 * d, False, trw["n"], trw["l"])})
    eff = Efforts(N=_kn(e.get("N", 0)), Vy=_kn(e.get("Vz", 0)), Vx=_kn(e.get("Vy", 0)),
                  Mx=_knm(e.get("My", 0)), My=_knm(e.get("Mz", 0)), Mz=_knm(e.get("T", 0)), reference=(0.0, 0.0, 0.0))
    pieces = {"vue": "face", "profil": rec, "platine": [(-b / 2 - 40, -h / 2 - 40), (b / 2 + 40, -h / 2 - 40), (b / 2 + 40, h / 2 + 40), (-b / 2 - 40, h / 2 + 40)],
              "t_min": min(tw, tf, float(p.get("tp", 15.0))), "tp": float(p.get("tp", 15.0)),
              "jonction_semelles": _desc_jonction(jf, af, pf, rf, deux, tf), "jonction_ame": _desc_jonction(jw, aw, pw, rw, True, tw),
              "t_rapporte": tf}
    return {"cordons": cs, "efforts": eff, "beta_Lw": 1.0, "pieces": pieces, "discontinu": disc, "notes": notes}


# ------------------------------------------------------------------ C6 tube
def contour_tube(rec: Dict, retrait: float = 0.0) -> List[Dict]:
    """Le pourtour EXACT du tube (ligne de racine des cordons), sens trigonométrique, rentré de ``retrait`` (0 : face
    extérieure ; t/2 : ligne moyenne de la paroi) — des morceaux de ``trace`` : un cercle (un arc fermé) pour un rond ;
    quatre quarts de cercle (rayon des coins r_e − retrait, mêmes centres) et quatre côtés droits pour un carré ou un
    rectangle. Avant le 03/12/2026 (constat 3 du cahier) : 24 cordes pour un rond, 4 cordes par coin arrondi."""
    if rec["famille"] in ("CHS", "CHS-F", "TUBE"):
        return [TR.morceau_arc((0.0, 0.0), rec["d"] / 2 - retrait, 0.0, 2.0 * math.pi)]
    from acier.profiles import familles as F
    h, b, t = rec["h"], rec["b"], rec["t"]
    re, _ = F.rayons(rec["famille"], t)
    rr = max(0.0, re - retrait)                                   # le rayon du coin rentré
    hx, hy = b / 2 - retrait, h / 2 - retrait                     # les demi-côtés du contour rentré
    cx, cy = hx - rr, hy - rr                                     # les centres des coins (les mêmes pour tout retrait < r_e)
    out: List[Dict] = []
    coins = (((-cx, -cy), math.pi), ((cx, -cy), 1.5 * math.pi), ((cx, cy), 0.0), ((-cx, cy), 0.5 * math.pi))
    for k, (c, t0) in enumerate(coins):
        if rr > 1e-9:
            out.append(TR.morceau_arc(c, rr, t0, 0.5 * math.pi))
        a = TR.fin(out[-1]) if out else (c[0] + rr * math.cos(t0 + 0.5 * math.pi), c[1] + rr * math.sin(t0 + 0.5 * math.pi))
        cs, tn = coins[(k + 1) % 4]
        out.append(TR.segment(a, (cs[0] + rr * math.cos(tn), cs[1] + rr * math.sin(tn))))     # le côté droit jusqu'au coin suivant
    return out


def lignes_pleine_tube(rec: Dict, t: float) -> List:
    """Le pourtour soudé à PLEINE PÉNÉTRATION : la paroi entière, en trois lignes de gorge (la règle des autres pièces,
    ``cordon.lignes_pleine_penetration``) — la face extérieure (t/6), la ligne moyenne (2t/3) et la face intérieure (t/6),
    trois pourtours exacts concentriques. Simpson est exact pour ∫ρ dρ et ∫ρ³ dρ : l'aire 2π·r_m·t et l'inertie
    π/4·(R⁴ − r⁴) de la couronne sont celles de la paroi, et la fibre extrême (la face extérieure) est vérifiée.
    Avant le 03/12/2026, UNE ligne de gorge t sur la ligne moyenne (un anneau mince) : CHS 88,9 × 8 sous M_y = 1 kN·m,
    σ = 24,67 N/mm² (24 cordes ; 24,32 avec l'arc exact) au lieu de M·R/I = 26,46 — non conservatif (−6,8 %, −8,1 %).
    Les trois lignes sont une soudure : une longueur (le pourtour moyen), une gorge t (``etat._chaines``)."""
    L_moy = TR.longueur_chemin(contour_tube(rec, t / 2), True)
    out: List = []
    for lib, d, part in (("bord 1", 0.0, 1.0 / 6.0), ("milieu", t / 2, 2.0 / 3.0), ("bord 2", t, 1.0 / 6.0)):
        ms = contour_tube(rec, d)
        for k, m in enumerate(ms, 1):
            nom = f"pourtour ({lib})" if len(ms) == 1 else f"pourtour ({lib}, {k})"
            out.append(TR._cordon(m, cordon_bout_a_bout_T, nom, t * part, +1, pleine=True, retours=True, chaine="pourtour",
                                  l_chaine=L_moy, ferme=True, t_piece=t))
    return out


# La POSE du tube (le joint dans l'espace) : la base (u, v, n) du repère du joint, exprimée dans le repère du CHANTIER
# (X, Y, Z ; Z vers le haut). n est la normale au plan de joint, de la platine vers le tube (l'axe du tube) ; u et v sont
# dans le plan de joint (le x et le y des dessins de face). La base est orthonormée DIRECTE (u × v = n).
POSES: Dict[str, Tuple[Tuple[float, float, float], ...]] = {
    "debout": ((1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0)),       # sur une platine horizontale, le tube monte
    "paroi": ((0.0, 1.0, 0.0), (0.0, 0.0, 1.0), (1.0, 0.0, 0.0)),        # contre une paroi verticale (X sort de la paroi), v vers le haut
    "sous_face": ((1.0, 0.0, 0.0), (0.0, -1.0, 0.0), (0.0, 0.0, -1.0)),  # sous une platine horizontale, le tube descend
}
LIBELLES_POSES = {"debout": "tube debout sur platine", "paroi": "tube contre paroi", "sous_face": "sous-face",
                  "perso": "orientation personnalisée"}
REPERES_EFFORTS = {"profil": "repère du profilé (N, V_y, V_z, M_y, M_z, T : ils suivent le tube)",
                   "chantier": "repère du chantier (X, Y, Z fixes ; Z vers le haut)"}
EFFORTS_CHANTIER = ("FX", "FY", "FZ", "MX", "MY", "MZ")
TOL_BASE = 1e-3                 # une base saisie à trois décimales (cos 30° = 0,866) est acceptée, puis rendue exacte


Vec3 = Tuple[float, float, float]


def _scal(a: Vec3, b: Vec3) -> float:
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]


def _vect(a: Vec3, b: Vec3) -> Vec3:
    return (a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0])


def _norme(a: Vec3) -> float:
    return math.sqrt(_scal(a, a))


def _vec(v, quoi: str) -> Vec3:
    """Un vecteur de la base saisie : trois composantes finies."""
    try:
        x = (float(v[0]), float(v[1]), float(v[2]))
    except (TypeError, ValueError, IndexError, KeyError):
        raise ValueError(f"base du joint : {quoi} illisible ({ECR.repete(v)}), trois composantes attendues") from None
    if not all(math.isfinite(c) for c in x):
        raise ValueError(f"base du joint : {quoi} illisible ({ECR.repete(v)})")
    return x


def _tourner(axe: str, angle_deg: float, x: Vec3) -> Vec3:
    """Le vecteur x tourné de ``angle_deg`` autour de l'axe X, Y ou Z du chantier (règle de la main droite)."""
    c, s = math.cos(math.radians(angle_deg)), math.sin(math.radians(angle_deg))
    if axe == "X":
        return (x[0], c * x[1] - s * x[2], s * x[1] + c * x[2])
    if axe == "Y":
        return (c * x[0] + s * x[2], x[1], -s * x[0] + c * x[2])
    if axe == "Z":
        return (c * x[0] - s * x[1], s * x[0] + c * x[1], x[2])
    raise ValueError(f"inclinaison : axe « {axe} » inconnu (X, Y ou Z)")


def base_depuis_axe(axe) -> Dict:
    """(07/12/2026, l'écran « phrase » : l'orientation libre, cahier § 3) La base (u, v, n) DIRECTE d'un joint dont on donne
    l'AXE n (la normale au plan de joint, de la platine vers le tube), dans le repère du chantier : n normé ; u la direction
    de X projetée sur le plan de joint (celle de Y si n est presque selon X) ; v = n × u. Les poses nommées en sont des cas :
    n = Z donne « debout », X « contre paroi », −Z « sous une platine ». Un axe nul est refusé."""
    n = _vec(axe, "l'axe")
    k = _norme(n)
    if k < 1e-9:
        raise ValueError("orientation libre : l'axe du joint est nul — trois composantes, au moins une non nulle")
    n = (n[0] / k, n[1] / k, n[2] / k)
    ref = (1.0, 0.0, 0.0) if abs(n[0]) < 0.9 else (0.0, 1.0, 0.0)
    d = _scal(ref, n)
    u = (ref[0] - d * n[0], ref[1] - d * n[1], ref[2] - d * n[2])
    ku = _norme(u)
    u = (u[0] / ku, u[1] / ku, u[2] / ku)
    v = _vect(n, u)
    return {"u": [float(x) for x in u], "v": [float(x) for x in v], "n": [float(x) for x in n]}


def base_joint(p: Dict) -> Dict:
    """La base (u, v, n) du joint dans le repère du chantier : la pose (``POSES``, ou « perso » et sa base saisie
    ``p["base"]`` = {"u", "v", "n"}), puis l'``inclinaison`` éventuelle {"axe": X|Y|Z, "angle": degrés} — la pose tournée
    sous des charges du chantier FIXES. Une base personnalisée est CONTRÔLÉE : unitaire, orthogonale et directe à 10⁻³
    près (sinon refus nommé), puis rendue exacte (n normé, u orthogonalisé, v = n × u). Bibliothèque standard seule."""
    pose = p.get("pose", "debout") or "debout"
    if pose == "perso":
        b = p.get("base") or {}
        u, v, n = _vec(b.get("u"), "u"), _vec(b.get("v"), "v"), _vec(b.get("n"), "n")
        for nom, x in (("u", u), ("v", v), ("n", n)):
            if abs(_norme(x) - 1.0) > TOL_BASE:
                raise ValueError(f"base du joint : |{nom}| = {nombre(_norme(x), 4)} — une base orthonormée a des vecteurs unitaires")
        for (n1, x1), (n2, x2) in ((("u", u), ("v", v)), (("u", u), ("n", n)), (("v", v), ("n", n))):
            if abs(_scal(x1, x2)) > TOL_BASE:
                raise ValueError(f"base du joint : {n1}·{n2} = {nombre(_scal(x1, x2), 4)} — une base orthonormée a des vecteurs orthogonaux")
        if _scal(_vect(u, v), n) < 0:
            raise ValueError("base du joint : (u, v, n) est indirecte (u × v = −n) — le repère du joint doit être direct")
        k = _norme(n)
        n = (n[0] / k, n[1] / k, n[2] / k)
        un = _scal(u, n)
        u = (u[0] - un * n[0], u[1] - un * n[1], u[2] - un * n[2])
        k = _norme(u)
        u = (u[0] / k, u[1] / k, u[2] / k)
        v = _vect(n, u)
    elif pose in POSES:
        u, v, n = POSES[pose]
    else:
        raise ValueError(f"pose du tube inconnue : « {pose} » ({', '.join(list(POSES) + ['perso'])})")
    inc = p.get("inclinaison") or {}
    if inc and float(inc.get("angle", 0.0) or 0.0) != 0.0:
        axe, ang = str(inc.get("axe", "Y")), float(inc["angle"])
        u, v, n = _tourner(axe, ang, u), _tourner(axe, ang, v), _tourner(axe, ang, n)
    return {"pose": pose, "u": [float(x) for x in u], "v": [float(x) for x in v], "n": [float(x) for x in n]}


def efforts_c6(p: Dict, e: Dict) -> Tuple[Efforts, Dict]:
    """Les efforts du tube ramenés au repère du JOINT (x = u, y = v, z = n), au point d'application R = (x_R, y_R, z_R)
    du repère du joint (il suit le tube : la hauteur réelle de la charge, z_R le long de l'axe), ou réduits en G
    (``efforts_en`` = « G » : le torseur saisi est déjà réduit au centre des gorges, sans transport).
    - ``repere`` « profil » (défaut, les notes d'avant) : N, V_z, V_y, M_y, M_z, T du profilé — ils suivent le tube, la
      pose n'y change rien (V_z → V_y du joint, V_y → V_x, M_y → M_x, M_z → M_y, T → M_z) ;
    - ``repere`` « chantier » : F_X, F_Y, F_Z (kN), M_X, M_Y, M_Z (kN·m) du chantier, FIXES ; le moteur les projette sur
      la base du joint (``base_joint``) : changer la pose sous ces charges change le résultat (le but du réglage),
      tourner la caméra non (le dessin n'est pas une donnée du calcul)."""
    rep = p.get("repere", "profil") or "profil"
    ref = (float(p.get("xR", 0.0) or 0.0), float(p.get("yR", 0.0) or 0.0), float(p.get("zR", 0.0) or 0.0))
    au_centre = (p.get("efforts_en", "R") or "R") == "G"
    base = base_joint(p)
    if rep == "profil":
        eff = Efforts(N=_kn(e.get("N", 0)), Vy=_kn(e.get("Vz", 0)), Vx=_kn(e.get("Vy", 0)),
                      Mx=_knm(e.get("My", 0)), My=_knm(e.get("Mz", 0)), Mz=_knm(e.get("T", 0)), reference=ref, au_centre=au_centre)
    elif rep == "chantier":
        u, v, n = (tuple(base[k]) for k in ("u", "v", "n"))
        F = (_kn(e.get("FX", 0)), _kn(e.get("FY", 0)), _kn(e.get("FZ", 0)))
        M = (_knm(e.get("MX", 0)), _knm(e.get("MY", 0)), _knm(e.get("MZ", 0)))
        eff = Efforts(Vx=_scal(F, u), Vy=_scal(F, v), N=_scal(F, n), Mx=_scal(M, u), My=_scal(M, v), Mz=_scal(M, n),
                      reference=ref, au_centre=au_centre)
    else:
        raise ValueError(f"repère des efforts inconnu : « {rep} » (profil ou chantier)")
    return eff, dict(base, repere=rep, libelle_pose=LIBELLES_POSES.get(base["pose"], base["pose"]), point=list(ref),
                     efforts_en="G" if au_centre else "R")


def c6(p: Dict, e: Dict) -> Dict:
    rec = _profil(p["profil"])
    a = float(p["a"])
    t = float(rec.get("t", 0.0) or 0.0)
    tr = _tr(p)
    notes: List[str] = []
    jon = p.get("jonction", "angle")
    pen, renf = float(p.get("p", 4.0)), float(p.get("renfort", 0.0))
    ms = contour_tube(rec)
    s_haut = TR.abscisse_pres(ms, True, _point_haut(ms))     # le premier tronçon centré en haut
    calc = jon                                               # la soudure calculée (une partielle qui traverse est pleine)
    if jon == "partielle" and t > 0:
        borne_penetration("pourtour", pen, t)
        if pen >= t - 1e-9:                                  # la pénétration traverse la paroi : pleine pénétration
            refuser_troncons("pourtour", pen, t, False, tr)
            notes.append(note_traversante("pourtour", pen, t))
            calc = "pleine"
    if calc == "pleine" and t > 0:
        cs = lignes_pleine_tube(rec, t)
    elif jon == "partielle" and t > 0:
        if renf > 0:
            cs = TR.chaine_ou_troncons("pourtour", ms, pen + renf, +1, True, tr, s_origine=s_haut)
        else:
            # la couronne [r − p ; r] DANS la paroi : trois contours de Simpson, chacun le pourtour rentré de 0, p/2, p
            # (exacts : un arc rentré garde son centre et ses angles, un côté droit se translate)
            face = TR.chaine_ou_troncons("pourtour", ms, pen, +1, True, tr, s_origine=s_haut, constructeur=cordon_bout_a_bout_T)
            cs = lignes_bande(face, pen)
    else:
        cs = TR.chaine_ou_troncons("pourtour", ms, a, +1, True, tr, s_origine=s_haut)
    L = TR.longueur_chemin(ms, True)
    disc = [{"nom": "pourtour", "n": tr["n"], "l": tr["l"], "espacement": TR.espacement_troncons(L, True, tr["n"], tr["l"]),
             "ferme": True, "L": L}] \
        if tr["n"] >= 1 and calc != "pleine" else []
    eff, repere = efforts_c6(p, e)
    pts = TR.points_chemin(ms, True, 5.0)
    ext = max(max(abs(x) for x, _ in pts), max(abs(y) for _, y in pts)) + 40
    pieces = {"vue": "face", "profil": rec, "contour": ms, "platine": [(-ext, -ext), (ext, -ext), (ext, ext), (-ext, ext)],
              "t_min": t, "perimetre": L, "tp": float(p.get("tp", 15.0)), "jonction": _desc_jonction(jon, a, pen, renf, False, t),
              "t_rapporte": t, "repere": repere}
    return {"cordons": cs, "efforts": eff, "beta_Lw": 1.0, "pieces": pieces, "discontinu": disc, "notes": notes}


# ------------------------------------------------------------------ C7 bout à bout
def c7(p: Dict, e: Dict) -> Dict:
    """Deux plats bout à bout, la soudure le long de y, N le long de x ; pleine pénétration, ou une soudure de gorge p par face.

    Pénétration partielle d'UNE SEULE face (audit du 23/12/2026, SOUD-01) : le métal fondu n'occupe que [t/2 − p ; t/2] de
    l'épaisseur, à (t − p)/2 du plan moyen où passent les efforts (EN 1993-1-8 §4.3.4, §4.12). C'est la soudure d'une pièce
    debout soudée d'une seule face : la bande de C2 et de C3 (``face_partielle``), avec leurs règles, dans LEUR repère — le
    plan de joint est la section du plat : x dans l'épaisseur (la face soudée à +t/2), y le long de la soudure (le même),
    z le long de N ; N, V et M y sont N, V_y et −M_x. Avant, une ligne de gorge p au plan moyen : b 200, t 10, p 4,
    N 40 kN : σ⊥ = N/(b·p) = 50 N/mm², 19,3 %, au lieu de 50 + 6·N·3/(b·p²) = 275 N/mm², 106,1 %."""
    b, t = float(p["b"]), float(p["t"])
    pleine = p.get("penetration", "pleine") == "pleine"
    une_face = False
    notes: List[str] = []
    cs: List[Cordon] = []
    if pleine:
        cs.append(cordon_bout_a_bout("soudure bout à bout", (0, -b / 2), (0, b / 2), t, cote=+1, retours=True, pleine=True, t_piece=t))
    else:
        pen = float(p["p"])
        deux = bool(p.get("deux_faces", True))
        borne_penetration("soudure bout à bout", pen, t)
        if deux and 2.0 * pen >= t - 1e-9:
            notes.append(f"pénétration des deux faces avec p₁ + p₂ = {ecart(2 * pen, t)} ≥ t = {saisie(t)} mm : la pénétration est complète → soudure bout à bout "
                         "à pleine pénétration, la pièce gouverne (§4.7.1)")
            cs.append(cordon_bout_a_bout("soudure bout à bout", (0, -b / 2), (0, b / 2), t, cote=+1, retours=True, pleine=True, t_piece=t))
            pleine = True
        elif not deux and pen >= t - 1e-9:                  # une face, p = t : la pénétration traverse le plat (SDR-03)
            notes.append(note_traversante("soudure bout à bout", pen, t))
            cs.append(cordon_bout_a_bout("soudure bout à bout", (0, -b / 2), (0, b / 2), t, cote=+1, retours=True, pleine=True, t_piece=t))
            pleine = True
        elif not deux:
            une_face = True
            notes.append(f"une seule face soudée : N et V passent au plan moyen du plat, à (t − p)/2 = {saisie((t - pen) / 2)} mm du métal fondu "
                         "(EN 1993-1-8 §4.12), excentricité comptée ; repère du joint : x dans l'épaisseur, y le long de la soudure, z le long de N")
            cs += face_partielle("pénétration face 1", (t / 2, -b / 2), (t / 2, b / 2), +1, pen, 0.0, True, dict(CONTINU))
        else:
            cs.append(cordon_bout_a_bout("pénétration face 1", (0, -b / 2), (0, b / 2), pen, cote=+1, retours=True))
            cs.append(cordon_bout_a_bout("pénétration face 2", (0, -b / 2), (0, b / 2), pen, cote=+1, retours=True))
    if une_face:
        eff = Efforts(N=_kn(e.get("N", 0)), Vy=_kn(e.get("V", 0)), Mx=-_knm(e.get("M", 0)), reference=(0.0, 0.0, 0.0))
    else:
        eff = Efforts(Vx=_kn(e.get("N", 0)), Vy=_kn(e.get("V", 0)), Mz=_knm(e.get("M", 0)), reference=(0.0, 0.0, 0.0))
    pieces = {"vue": "plan", "b": b, "t": t, "pleine": pleine, "A": [(-b, -b / 2), (0, -b / 2), (0, b / 2), (-b, b / 2)],
              "B": [(0, -b / 2), (b, -b / 2), (b, b / 2), (0, b / 2)], "t_min": t, "p": float(p.get("p", t / 2)),
              "deux_faces": bool(p.get("deux_faces", True)), "t_rapporte": t}
    return {"cordons": cs, "efforts": eff, "beta_Lw": 1.0, "pieces": pieces, "discontinu": [], "notes": notes}


# ------------------------------------------------------------------ C8 libre : ``libres.c8`` (importé en tête)


CONSTRUCTEURS = {"C1": c1, "C2": c2, "C3": c3, "C4": c4, "C5": c5, "C6": c6, "C7": c7, "C8": c8}


# ------------------------------------------------------------------ l'épaisseur qui fixe f_y et f_u de chaque pièce
def _paroi_profil(nom: str) -> Tuple[float, str]:
    """(épaisseur, produit) d'un profilé du catalogue : LA règle du site, ``acier/flambement/section.py`` (``epaisseur`` :
    un I ou un H pris comme un tout, sa paroi la plus épaisse max(t_f, t_w) — la plus petite f_y ; un tube, sa paroi t ;
    ``produit`` : fini à chaud ou formé à froid selon ``FABRICATION``), sans copie."""
    from acier.flambement import section as SEC
    rec = _profil(nom)
    return SEC.epaisseur(rec), (SEC.produit(rec) if rec["famille"] in SEC.FABRICATION else "lamine")


PRODUITS = MA.PRODUITS                 # les produits de ``acier/materiaux.py`` (f_y, f_u selon le produit), sans copie

# Un tube carré ou rectangulaire FORMÉ À FROID se soude jusqu'à ses coins (audit du 23/12/2026, SOUD-17) : à moins de 5·t d'un coin, le
# §4.14 demande un rayon et une paroi du tableau 4.2, ou un acier dont l'aptitude est établie. L'acier du tube n'est pas saisi : une
# hypothèse dite, jamais un verdict (``etat.texte_hypothese`` : l'écran et la note)
COINS_A_FROID = ("SHS-F", "RHS-F")
HYPOTHESE_FROID = "tube formé à froid : acier apte au soudage près de ses coins, à confirmer (EN 1993-1-8 §4.14)"


def epaisseurs(config: Optional[str], p: Dict) -> Dict:
    """L'épaisseur nominale (mm) et le produit (« lamine », « creux_chaud », « creux_froid ») de chaque pièce — A le
    support, B la pièce rapportée : c'est elle qui fixe f_y et f_u (NBN EN 1993-1-1 ANB:2018, 3.2.1(1), option a ;
    tableaux 3.3 ANB à 3.11 ANB, ``acier/materiaux.py``). Une pièce simple prend SON épaisseur ; un profilé, sa paroi
    la plus épaisse (``_paroi_profil``). None : la configuration ne connaît pas l'épaisseur — les cordons libres C8 sans
    ``tA`` ni ``tB``, et eux seuls ; ailleurs, une épaisseur nulle, négative ou illisible est REFUSÉE (MA.HorsTable
    « épaisseur invalide », un refus nommé), jamais prise pour « inconnue ».

    Un support « plat » (C3, C4) n'a pas d'épaisseur saisie : celle que l'appelant connaît (``tA`` — le garde-corps y
    met sa platine), sinon celle du plat soudé t (la convention de ``t_min`` ci-dessus) — HYPOTHÈSE dite dans
    ``hypothese`` (l'aide des aciers et la note l'écrivent). Sans configuration (un appelant qui ne passe que les
    paramètres), chaque pièce prend la plus grande épaisseur saisie : du côté sûr."""
    def lam(t):
        try:
            x = float(t)
        except (TypeError, ValueError):
            raise MA.HorsTable(f"épaisseur invalide : {ECR.repete(t)}") from None
        if not x > 0.0:
            raise MA.HorsTable(f"épaisseur invalide : {saisie(x)} mm")
        return (x, "lamine")
    if config is None:
        ts = [float(p[k]) for k in ("tA", "tB", "t", "tp") if isinstance(p.get(k), (int, float)) and p[k] > 0]
        for k in ("profil", "poteau"):
            if p.get(k) and p[k] != "plat":
                try:
                    ts.append(_paroi_profil(p[k])[0])
                except ValueError:
                    pass
        return {"A": lam(max(ts)) if ts else None, "B": lam(max(ts)) if ts else None}
    if config in ("C1", "C2"):
        return {"A": lam(p["tA"]), "B": lam(p["tB"])}
    if config in ("C3", "C4"):
        pot = _poteau(p)
        if pot:
            return {"A": _paroi_profil(pot["nom"]), "B": lam(p["t"])}
        if p.get("tA"):
            return {"A": lam(p["tA"]), "B": lam(p["t"])}
        B = lam(p["t"])
        return {"A": B, "B": B, "hypothese": f"pièce A (plat support) : épaisseur non saisie, prise égale à t = {saisie(B[0])} mm", "hypothese_A": True}
    if config == "C5":
        return {"A": lam(p.get("tp", 15.0)), "B": _paroi_profil(p["profil"])}
    if config == "C6":
        out = {"A": lam(p.get("tp", 15.0)), "B": _paroi_profil(p["profil"])}
        if _profil(p["profil"])["famille"] in COINS_A_FROID:
            out["hypothese"] = HYPOTHESE_FROID
        return out
    if config == "C7":
        return {"A": lam(p["t"]), "B": lam(p["t"])}
    if config == "C8":
        # cordons libres : la SEULE configuration où une épaisseur absente (ou 0) reste « inconnue ». Le produit de chaque
        # pièce (``produit_A``, ``produit_B`` : « lamine » par défaut, « creux_chaud », « creux_froid ») et l'hypothèse sur
        # une épaisseur (``hypothese_epaisseur``) viennent de « Personnaliser » : un tube formé à froid garde SES f_y, f_u
        def piece(cle):
            if not p.get("t" + cle):
                return None
            t, _ = lam(p["t" + cle])
            prod = p.get("produit_" + cle) or "lamine"
            if prod not in PRODUITS:
                raise MA.HorsTable(f"pièce {cle} : produit inconnu « {prod} » ({', '.join(PRODUITS)})")
            return (t, prod)
        out = {"A": piece("A"), "B": piece("B")}
        if p.get("hypothese_epaisseur"):
            out["hypothese"] = str(p["hypothese_epaisseur"])
        return out
    raise ValueError(f"configuration inconnue : {config}")


def construire(config: str, params: Dict, efforts: Dict) -> Dict:
    """Groupe de cordons, efforts et pièces d'une configuration."""
    if config not in CONSTRUCTEURS:
        raise ValueError(f"configuration inconnue : {config}")
    return CONSTRUCTEURS[config](params, efforts)
