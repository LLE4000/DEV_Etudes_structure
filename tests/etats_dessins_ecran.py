# -*- coding: utf-8 -*-
"""Les ÉTATS que le contrôle des dessins de l'écran ouvre (lot DH, étape 5, E2b ; filtre « dessins » de
site/web/verifier_site.js) : pour chaque module, des notes toutes faites que le harnais sème dans la mémoire du navigateur
et ouvre l'une après l'autre — le moteur du navigateur les recalcule et dessine, le juge (site/web/outils/juge_dessins.js)
regarde chaque vue.

Deux sources :
- les CAS DE RÉFÉRENCE (tests/reference_refonte/cas.py, rejoués par le routeur) dont les dessins diffèrent entre eux ;
- des cas CONSTRUITS (``DURS``), ceux qui serrent les textes d'un dessin : noms longs, douze maintiens ou montants, huit
  éléments, cotes très petites, très grandes, négatives, deux objets l'un sur l'autre.

    /usr/bin/python3.12 tests/etats_dessins_ecran.py                       # {module: [{id, nom, etat, vues}]}, en JSON
    /usr/bin/python3.12 tests/etats_dessins_ecran.py dalle profil          # ces modules-là
    /usr/bin/python3.12 tests/etats_dessins_ecran.py --liste               # les noms seulement

Une saisie d'un cas construit que le moteur REFUSE est une erreur (le cas ne dessinerait pas ce qu'il annonce) : elle se
dit sur la sortie d'erreur et le programme rend 1. Deux états aux mêmes dessins n'en font qu'un (un tableau n'est pas un
dessin : deux recherches du catalogue qui ouvrent la même fiche sont un seul état). ``vues`` : les vues où un dessin porte un
texte — le harnais les veut toutes à l'écran. Un module qui n'en a aucune (« Prix des grues ») rend sa note neuve, sans vue :
le harnais vérifie qu'il n'y a rien à lire."""
import copy
import datetime as _dt
import importlib.util
import json
import os
import re
import sys

RACINE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, RACINE)
sys.path.insert(0, os.path.join(RACINE, "tests"))

import carnets_essai as CE  # noqa: E402
from api_web import age as AGE  # noqa: E402
from api_web import prix_grues as PGR  # noqa: E402

PGR.AUJOURDHUI = _dt.date(2026, 11, 14)              # (les jours figés des photos de référence : tests/test_reference_refonte.py)
AGE.aujourdhui = lambda: _dt.date(2026, 11, 7)
AGE.maintenant = lambda: "2026-11-07T08:30"


def _cas_de_reference():
    spec = importlib.util.spec_from_file_location("reference_refonte_cas", os.path.join(RACINE, "tests", "reference_refonte", "cas.py"))
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m.CAS


NEUF = {"action": "nouveau"}


def mod(chemin, valeur):
    return {"action": "modifier", "chemin": chemin.split("/"), "valeur": valeur}


def choisir(role, nom):
    return {"action": "choisir", "role": role, "nom": nom}


def _mods(*paires):
    return [mod(c, v) for c, v in paires]


NOM_LONG = "PermanentesM"           # (un nom de cas : douze caractères au plus)

# les six efforts d'un groupe de soudures : dans les axes du groupe (un cordon, un C…), ou dans ceux de la pièce (un tube, un profilé)
EFFORTS_SOUDURES = (("efforts/Vx", "125,375"), ("efforts/Vy", "-88,5"), ("efforts/N", "42,25"), ("efforts/Mx", "3,5"), ("efforts/My", "-6,25"), ("efforts/Mz", "11,885"))
EFFORTS_PIECE = (("efforts/FX", "125,375"), ("efforts/FY", "-88,5"), ("efforts/FZ", "42,25"), ("efforts/MX", "3,5"), ("efforts/MY", "-6,25"), ("efforts/MZ", "11,885"))
# un jeu de réactions du Générateur SAF : les quatre charges verticales (kN) — sans jeu, il n'a pas de carte à peindre
REACTIONS_SAF = (("reactions/0/P/0", "350"), ("reactions/0/P/1", "440,5"), ("reactions/0/P/2", "1440"), ("reactions/0/P/3", "35,25"))

# ------------------------------------------------------------------ les cas construits
DURS = {
    "profil": [
        ("cinq travées courtes, douze maintiens, deux débords, un nom de cas long",
         [NEUF] + _mods(("modele", "continue"), ("travees/+", "1"), ("travees/+", "1"), ("travees/+", "1"), ("travees/0", "1,2"), ("travees/1", "0,85"),
                        ("travees/2", "1,125"), ("travees/3", "0,9"), ("travees/4", "6"), ("debords/0", "0,405"), ("debords/1", "0,3"),
                        ("cas/0/nom", NOM_LONG), ("maintiens/reguliers", "12"))),
        ("deux charges ponctuelles l'une près de l'autre, un couple, quatre points vérifiés, niveaux mêlés",
         [NEUF] + _mods(("cas/0/charges/+", "P"), ("cas/0/charges/1/a", "2,9"), ("cas/0/charges/1/v", "125,375"), ("cas/0/charges/+", "P"),
                        ("cas/0/charges/2/a", "3,1"), ("cas/0/charges/2/v", "88,5"), ("cas/0/charges/2/niveau", "bas"), ("cas/0/charges/+", "C"),
                        ("cas/0/charges/3/a", "3"), ("points/+", "1"), ("points/0", "2,95"), ("points/+", "1"), ("points/1", "3,05"),
                        ("points/+", "1"), ("points/2", "3,1"), ("points/+", "1"), ("points/3", "0,05"))),
        ("six cas de charge, l'effort normal par tronçons",
         [NEUF] + _mods(("cas/+", "1"), ("cas/+", "1"), ("cas/+", "1"), ("cas/+", "1"), ("cas/2/nature", "neige"), ("cas/3/nature", "vent"),
                        ("cas/0/N_troncons", "troncons"), ("cas/0/N_troncons/0/N", "1240,5"), ("cas/0/N_troncons/+", "1"), ("cas/0/N_troncons/+", "1"))),
        ("portée de 0,35 m, charges minuscules", [NEUF] + _mods(("maintiens/0/-", "1"), ("cas/0/charges/0/v", "0,05"), ("cas/1/charges/0/v", "0,075"),
                                                                ("travees/0", "0,35"))),
        ("portée de 24 m, charges de 1 234,567 kN/m, HL 1100", [NEUF, choisir("profil", "HL 1100 A")]
         + _mods(("travees/0", "24"), ("cas/0/charges/0/v", "1234,567"), ("cas/1/charges/0/v", "0,5"))),
        ("charge vers le haut, barre inclinée", [NEUF] + _mods(("cas/1/charges/0/v", "-7,5"), ("position", "inclinee"), ("angle", "37,5"))),
        ("PRS monosymétrique élancé, bords oxycoupés", [NEUF] + _mods(("prs", "prs"), ("prs/b1", "420"), ("prs/t1", "12"), ("prs/hw", "1180"), ("prs/tw", "8"),
                                                                       ("prs/b2", "160"), ("prs/t2", "40"), ("prs/a", "5,25"), ("prs/bords", "oxycoupes"))),
        ("IPE 80, effort presque nul", [NEUF, choisir("profil", "IPE 80")] + _mods(("travees/0", "1"), ("cas/0/charges/0/v", "0,1"), ("cas/1/charges/0/v", "0,1"))),
    ],
    "flambement": [
        ("IPE 80 de 0,5 m, trois maintiens", [NEUF] + _mods(("profil", "IPE 80"), ("L", "0,5"), ("axes/z/maintiens", "3"), ("axes/y/maintiens", "2"), ("N", "1,25"))),
        ("HL 1100 de 20 m, 12 345,678 kN", [NEUF] + _mods(("famille", "HL"), ("L", "20"), ("N", "12345,678"), ("axes/z/maintiens", "5"))),
        ("tube rond", [NEUF] + _mods(("famille", "CHS"), ("L", "7,125"), ("N", "88,5"))),
        ("tube rectangulaire, encastré-libre", [NEUF] + _mods(("famille", "RHS"), ("axes/y/appuis", "EL"), ("axes/z/appuis", "EE"), ("N", "88,5"))),
        ("cornière", [NEUF] + _mods(("famille", "L"), ("N", "45"), ("L", "1,5"))),
        ("UPN élancé", [NEUF] + _mods(("famille", "UPN"), ("L", "9"), ("N", "450"))),
    ],
    "bois": [
        ("lame de 27 × 400, 1 m", [NEUF] + _mods(("standard", "mesure"), ("b", "27"), ("h", "400"), ("L", "1"))),
        ("poutre de 12 m, 300 × 900, charges de 45,75 kN/m, débord", [NEUF] + _mods(("standard", "mesure"), ("b", "300"), ("h", "900"), ("L", "12"),
                                                                               ("charges/G", "45,75"), ("charges/Q", "38,125"), ("appui/debord", "450"), ("appui/a", "240"))),
        ("entretoises, essence de feuillu, section plate", [NEUF] + _mods(("maintien/type", "entretoises"), ("standard", "mesure"), ("b", "200"), ("h", "50"), ("L", "2,5"))),
        ("contre-flèche de 25 mm, charge surfacique", [NEUF] + _mods(("contre_fleche", "25"), ("L", "6"), ("charges/mode", "surfacique"))),
    ],
    "poutre": [
        ("15 × 90, trois lits, six latérales, épingles", [NEUF] + _mods(
            ("b", "15"), ("h", "90"), ("sections/0/inf/+", "1"), ("sections/0/inf/+", "1"), ("sections/0/sup/+", "1"), ("sections/0/laterales/n", "6"),
            ("sections/0/etriers/+", "epingle"), ("sections/0/M_inf", "120,5"), ("sections/0/V", "85,25"))),
        ("120 × 35, douze barres, quatre étriers", [NEUF] + _mods(
            ("b", "120"), ("h", "35"), ("sections/0/inf/0/n", "12"), ("sections/0/sup/0/n", "10"), ("sections/0/etriers/+", "etrier"), ("sections/0/etriers/+", "etrier"),
            ("sections/0/etriers/+", "etrier"), ("sections/0/nom", "Section courante près de l'appui nord"))),
        ("trois sections aux noms longs", [NEUF] + _mods(
            ("sections/0/nom", "Mi-travée de la file B"), ("sections/+", "1"), ("sections/1/nom", "Appui intermédiaire C"), ("sections/+", "1"), ("sections/2/nom", "Rive"),
            ("sections/1/sup/0/n", "5"))),
        ("60 × 120, latérales des deux côtés", [NEUF] + _mods(("b", "60"), ("h", "120"), ("sections/0/laterales/n", "8"), ("sections/0/inf/0/n", "7"), ("sections/0/inf/+", "1"))),
    ],
    "dalle": [
        ("dalle de 80 cm, bande de 200, trois couches par face", [NEUF] + _mods(
            ("h", "80"), ("b", "200"), ("sections/0/faces/inf_y/couches/+", "1"), ("sections/0/faces/inf_y/couches/+", "1"), ("sections/0/faces/sup_x/couches/+", "1"),
            ("sections/0/faces/sup_x/couches/+", "1"), ("sections/0/faces/inf_x/couches/+", "1"), ("sections/0/nom", "Radier au droit du noyau central"))),
        ("dalle de 10 cm", [NEUF] + _mods(("h", "10"), ("enrobage", "2"))),
        ("prédalle de 5 cm, dalle de 40", [NEUF] + _mods(("type", "predalle"), ("h", "40"), ("h_pre", "5"))),
        ("bande de 30 cm, barres", [NEUF] + _mods(("b", "30"), ("sections/0/nappes/inf/mode", "barres"), ("sections/0/nappes/sup/mode", "barres"))),
        ("trois sections, un nom long, des moments partout", [NEUF] + _mods(
            ("sections/+", "1"), ("sections/+", "1"), ("sections/0/nom", "Radier au droit du noyau central"), ("sections/0/Mx_inf", "1234,5"), ("sections/0/My_inf", "987,65"),
            ("sections/0/Mx_sup", "1111,1"), ("sections/0/My_sup", "222,2"), ("sections/0/V", "333,3"))),
        ("prédalle, deux sections", [NEUF] + _mods(("type", "predalle"), ("sections/+", "1"))),
    ],
    "sol": [
        ("semelle de 0,2 × 12 m, assise à 4,875 m, pression de 1 234,5 kPa", [NEUF] + _mods(("L", "12"), ("B", "0,2"), ("D", "4,875"), ("q", "1234,5"))),
        ("radier de 40 m, assise à 0,25 m", [NEUF] + _mods(("L", "60"), ("B", "40"), ("D", "0,25"), ("q", "35"))),
        ("six couches minces", [NEUF] + _mods(*[("sondages/0/couches/+", "1")] * 3, ("sondages/0/couches/0/h", "0,2"), ("sondages/0/couches/1/h", "0,15"),
                                              ("sondages/0/couches/2/h", "0,1"), ("sondages/0/couches/3/h", "0,45"), ("sondages/0/couches/4/h", "0,3"))),
        ("trois sondages aux noms longs", [NEUF] + _mods(("sondages/0/nom", "CPT-M 01 angle nord-est"), ("sondages/+", "1"), ("sondages/1/nom", "CPT-M 02 angle sud-est"),
                                                         ("sondages/+", "1"), ("sondages/2/nom", "CPT-M 03 cage d'escalier"))),
        ("nappe au ras de l'assise, en cote", [NEUF] + _mods(("cotes/mode", "cote"), ("nappe_active", True), ("nappe", "1,05"))),
        ("loi de Winkler, un petit tassement", [NEUF] + _mods(("mode", "rapide"), ("rapide/w", "12,345"), ("rapide/q", "123,456"))),
        ("abaque des sols", [NEUF] + _mods(("mode", "abaque"))),
        ("huit sondages", [NEUF] + _mods(*[("sondages/+", "1")] * 7, ("sondages/7/nom", "CPT-M 08 angle nord-est"), ("nappe_active", True), ("nappe", "2,5"))),
        ("plat de 60 × 600 mm sur un mortier de 10 mm", [NEUF] + _mods(("mode", "plat"), ("plat/B", "60"), ("plat/L", "600"), ("plat/mortier", True), ("plat/tg", "10"))),
    ],
    "age": [
        ("cinq objectifs aux noms longs, serrés", [NEUF] + _mods(
            ("objectifs/0/nom", "Décoffrage des joues de poutre"), ("objectifs/+", "hors_gel"), ("objectifs/+", "reprise"), ("objectifs/+", "pct50"), ("objectifs/+", "pct70"),
            ("temperature/T", "12,5"), ("date", "2026-11-05"), ("heure", "7"))),
        ("C50/60, 5 °C, marge de 5 °C", [NEUF] + _mods(("classe", "C50/60"), ("temperature/T", "5"), ("marge", "5"), ("objectifs/+", "pct100"))),
        ("C16/20 à 40 °C", [NEUF] + _mods(("classe", "C16/20"), ("temperature/T", "40"), ("objectifs/+", "pct100"), ("objectifs/+", "reprise"))),
    ],
    "armatures": [
        ("nappe serrée : e = 5 cm, Ø40", [NEUF] + _mods(("mode", "nappe"), ("d", "40"), ("n", "20"))),
        ("une barre Ø6", [NEUF] + _mods(("d", "6"), ("n", "1"))),
        ("nappe de 1 barre par mètre", [NEUF] + _mods(("mode", "nappe"), ("n", "1"))),
        ("dix barres Ø40", [NEUF] + _mods(("d", "40"), ("n", "10"))),
    ],
    "enrobage": [
        ("voile, Ø40, étrier 16, tolérance 0", [NEUF] + _mods(("type", "Voile"), ("diam_barre", "40"), ("diam_etrier", "16"), ("delta_dev", "0"))),
        ("dalle extérieure, Ø6", [NEUF] + _mods(("type", "Dalle"), ("position", "Extérieur"), ("diam_barre", "6"))),
        ("poteau, Ø32", [NEUF] + _mods(("type", "Poteau"), ("diam_barre", "32"), ("diam_etrier", "12"))),
    ],
    "catalogue": [
        ("fiche HL 1100", [NEUF, choisir("fiche", "HL 1100 R")]),
        ("fiche CHS", [NEUF, choisir("fiche", "CHS 114.3x6.3")]),
        ("fiche cornière à ailes inégales", [NEUF, choisir("fiche", "L 200x100x10")]),
        ("fiche UPN 80", [NEUF, choisir("fiche", "UPN 80")]),
        ("fiche RHS", [NEUF, choisir("fiche", "RHS 200x100x5")]),
        ("comparaison de cinq profilés, du HL 1100 à l'IPE 80", [NEUF] + [choisir("compare", x) for x in ("HL 1100 R", "IPE 80", "HEB 300", "UPN 80", "CHS 114.3x6.3")]),
    ],
    "taux": [
        ("poutre de 2,4 m, des renforts, de la peau", [NEUF] + _mods(("barres/1/-", "1"), ("zones/2/-", "1"), ("zones/1/-", "1"), ("L", "2,4"), ("barres/+", "renfort"), ("barres/+", "renfort"), ("barres/+", "peau"))),
        ("talon gauche, 80 × 150", [NEUF] + _mods(("forme", "talon_gauche"), ("b", "80"), ("h", "150"))),
        ("quinze mètres, étriers à 10 cm", [NEUF] + _mods(("L", "15"), ("zones/1/s", "10"))),
    ],
    "fondation_grue": [
        ("châssis de 300, semelles larges", [NEUF] + _mods(("chassis", "300"), ("semelle/b", "140"), ("support/b", "150"))),
        ("châssis de 1 000,5, pied au bord de l'appui", [NEUF] + _mods(("chassis", "1000,5"), ("dist_a", "20,5"), ("dist_b", "65"))),
        ("pieux de 90, paroi", [NEUF] + _mods(("cote_b", "paroi"), ("pieux/D", "90"), ("semelle/L", "450"), ("pieux/entraxe", "300"))),
        ("noms de cas longs", [NEUF] + _mods(("charges/cas/0/nom", "Service, vent travers"[:20]), ("charges/cas/1/nom", "Hors service"))),
    ],
    "corniere": [
        ("deux chevilles, a = 0, pinces de 15", [NEUF] + _mods(("n", "2"), ("L", "120"), ("d", "10"))),
        ("huit chevilles", [NEUF] + _mods(("L", "1200"), ("n", "8"))),
        ("charge au bout de l'aile, décalages nuls", [NEUF] + _mods(("dx", "0"), ("dy", "0"), ("R", "125,375"))),
    ],
    "garde_corps": [
        ("douze montants, trois tronçons", [NEUF] + _mods(("geometrie/forme", "U"), ("geometrie/troncons/0/L", "4800"), ("geometrie/troncons/1/L", "3300"), ("geometrie/troncons/2/L", "4200"),
                                                         ("geometrie/troncons/0/s_max", "900"))),
        ("un tronçon de 600 mm", [NEUF] + _mods(("geometrie/troncons/0/L", "600"))),
        ("fixation latérale, H = 1 400, pente de 30°", [NEUF] + _mods(("fixation/type", "laterale"), ("geometrie/H", "1400"), ("geometrie/pente", "30"))),
    ],
    "plancher": [
        ("huit charges de trois sortes, deux l'une sur l'autre", [NEUF] + _mods(
            ("charges/+", "ponctuel"), ("charges/+", "ponctuel"), ("charges/+", "ponctuel"), ("charges/+", "ponctuel"), ("charges/+", "lineaire"), ("charges/+", "lineaire"),
            ("charges/+", "surfacique"), ("charges/+", "surfacique"), ("charges/0/x", "3,5"), ("charges/0/y", "4,7"), ("charges/1/x", "3,625"), ("charges/1/y", "4,8"),
            ("charges/0/P", "125,375"), ("charges/1/P", "88,5"))),
        ("hourdis de 16 éléments, portée de 14,5 m", [NEUF] + _mods(("plancher/L", "14,5"), ("plancher/hourdis/n_elements", "16"))),
        ("un élément, portée de 2 m", [NEUF] + _mods(("plancher/L", "2"), ("plancher/hourdis/n_elements", "1"))),
    ],
    "assemblages": [
        ("cote complète, cinq rangées", [NEUF] + _mods(("v/n1S_u", "5"), ("v/n1P_u", "5"), ("v/LC_u", "310"), ("cotation", "2"))),
        ("une rangée de deux files, cote complète", [NEUF] + _mods(("v/n1S_u", "2"), ("v/n1P_u", "2"), ("v/n2S_u", "2"), ("v/LC_u", "130"), ("cotation", "2"))),
    ],
    "soudures": [
        ("C1, recouvrement de 30 mm", [NEUF] + _mods(("config", "C1"), ("params/L_rec", "30"), ("efforts/N", "0,5"))),
        ("C1, plat de 600, retours", [NEUF] + _mods(("config", "C1"), ("params/b", "600"), ("params/L_rec", "900"), ("efforts/V", "-125,375"))),
        ("C2, plat sur plat", [NEUF] + _mods(("config", "C2"), ("params/l", "40"), ("efforts/M", "0,125"))),
        ("C3, console de 600, efforts de 1 234,5 kN", [NEUF] + _mods(("config", "C3"), ("params/h", "600"), ("efforts/V", "1234,5"))),
        ("C4, gousset tel qu'il s'ouvre", [NEUF] + _mods(("config", "C4"))),
        ("C4, gousset, tous les efforts", [NEUF] + _mods(("config", "C4"), ("efforts/H", "12,5"), ("efforts/N", "-8"))),
        ("C5, profilé sur platine, tous les efforts, négatifs", [NEUF] + _mods(
            ("config", "C5"), ("efforts/N", "12"), ("efforts/Vz", "-60"), ("efforts/Vy", "-35,5"), ("efforts/My", "-30"), ("efforts/Mz", "-7,125"), ("efforts/T", "-1,5"))),
        ("C6, tube sur platine, tous les efforts", [NEUF] + _mods(
            ("config", "C6"), ("efforts/N", "-250"), ("efforts/Vy", "35,5"), ("efforts/Mz", "7,125"), ("efforts/T", "1,5"))),
        ("C5, profilé sur platine, tous les efforts", [NEUF] + _mods(("config", "C5"), ("efforts/N", "-250"), ("efforts/Vy", "35,5"), ("efforts/Mz", "7,125"), ("efforts/T", "1,5"))),
        ("C7, assemblage bout à bout", [NEUF] + _mods(("config", "C7"), ("efforts/V", "25"), ("efforts/M", "1,5"))),
        ("un cordon seul, tous les efforts", [NEUF] + _mods(("prereglage", "ligne"), *EFFORTS_SOUDURES)),
        ("deux cordons parallèles, tous les efforts", [NEUF] + _mods(("prereglage", "paralleles"), *EFFORTS_SOUDURES)),
        ("cordons en C à gauche, tous les efforts", [NEUF] + _mods(("prereglage", "c_gauche"), *EFFORTS_SOUDURES)),
        ("cordons en C à droite, tous les efforts", [NEUF] + _mods(("prereglage", "c_droit"), *EFFORTS_SOUDURES)),
        ("cordons en rectangle, tous les efforts", [NEUF] + _mods(("prereglage", "rectangle"), *EFFORTS_SOUDURES)),
        ("tube soudé au tour, tous les efforts", [NEUF] + _mods(("prereglage", "cercle"), *EFFORTS_PIECE)),
        ("profilé soudé au tour, tous les efforts", [NEUF] + _mods(("prereglage", "profile"), *EFFORTS_PIECE)),
        ("groupe libre, tous les efforts", [NEUF] + _mods(("prereglage", "perso"), *EFFORTS_SOUDURES)),
    ],
    "saf": [
        ("un jeu, la carte des armatures", [NEUF] + _mods(*REACTIONS_SAF, ("vue/carte", "armatures"))),
        ("contour de cinq sommets, la carte des tassements", [NEUF] + _mods(
            *REACTIONS_SAF, ("dalle/forme", "contour"), ("dalle/sommets/+", "1"), ("dalle/sommets/4/0", "-1,125"), ("vue/carte", "w"))),
        ("dalle étroite et longue, sans carte", [NEUF] + _mods(*REACTIONS_SAF, ("dalle/Lx", "7,5"), ("dalle/Ly", "18"), ("vue/carte", "aucune"))),
    ],
}
INFORME = re.compile(r"^Charges et maintiens ramenés|^Ont suivi")      # (ce qu'un geste a changé avec lui : dit, pas refusé)


def dessins(vues) -> list:
    """Les vues où un DESSIN porte un texte (ni un tableau, ni une icône)."""
    return [v for v in vues if any("<text" in m for m in re.findall(r"<svg\b.*?</svg>", v.get("svg") or "", re.S))]


def _empreinte(vues) -> str:
    return json.dumps([(v["cle"], re.sub(r'id="[^"]*"|url\(#[^)]*\)|__\w+__|sdr_\w+', "", v["svg"])) for v in vues])


def _jouer(cle, pas):
    """(état final, vues, refus) des requêtes ``pas`` ; un refus : le message du moteur, à sa requête."""
    etat, rep, refus = None, None, []
    for i, q in enumerate(pas):
        q = copy.deepcopy(q)
        if "etat" not in q and q.get("action") != "nouveau" and etat is not None:
            q["etat"] = etat
        rep = json.loads(CE.traiter(json.dumps(dict(q, module=cle))))
        if not rep.get("ok"):
            return None, None, refus + [f"requête {i} {q.get('chemin') or q['action']} : {str(rep.get('erreur')).split(chr(10))[0][:200]}"]
        if rep.get("message") and not INFORME.search(rep["message"]):
            refus.append(f"requête {i} {'/'.join(map(str, q.get('chemin') or [q['action']]))} = {q.get('valeur')!r} : {rep['message'][:200]}")
        etat = rep.get("etat", etat)
    return etat, (rep or {}).get("vues"), refus


def etats(cles=None):
    """({module: [{id, nom, etat, vues}]}, [les refus des cas construits])."""
    CAS = _cas_de_reference()
    out, ko, sans = {}, [], {}
    for cle in cles or list(CAS):
        vus = set()
        liste = [(f"{cle}-ref-{i:02d}", c["nom"], c["pas"], False) for i, c in enumerate(CAS.get(cle, []))]
        liste += [(f"{cle}-dur-{i:02d}", nom, pas, True) for i, (nom, pas) in enumerate(DURS.get(cle, []))]
        for ident, nom, pas, dur in liste:
            etat, vues, refus = _jouer(cle, pas)
            if dur and refus:
                ko += [f"{ident} « {nom} » : {r}" for r in refus]
            siennes = dessins(vues or [])
            if etat and not dur:
                sans.setdefault(cle, {"id": ident, "nom": nom, "etat": etat, "vues": []})
            if not etat or not siennes:
                continue
            k = _empreinte(siennes)
            if k in vus:
                continue
            vus.add(k)
            out.setdefault(cle, []).append({"id": ident, "nom": nom, "etat": etat, "vues": [v["cle"] for v in siennes]})
        if cle not in out and cle in sans:
            out[cle] = [sans[cle]]
    return out, ko


if __name__ == "__main__":
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    d, ko = etats(args or None)
    for x in ko:
        print(x, file=sys.stderr)
    if "--liste" in sys.argv:
        for cle, l in d.items():
            for x in l:
                print(f"{x['id']:24s} {x['nom'][:90]} — {', '.join(x['vues'])}")
    else:
        sys.stdout.write(json.dumps(d, ensure_ascii=False) + "\n")
    sys.exit(1 if ko else 0)
