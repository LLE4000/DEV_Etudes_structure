# -*- coding: utf-8 -*-
"""Barres en acier — l'écriture d'une ABSCISSE ou d'une LONGUEUR en mètres dans un texte du moteur : une hypothèse
(« L_d = 3,125 m », « tronçon de 3,125 m », « L_T = … »), le nom d'un lieu de l'âme (« Charge à 5,005 m »), l'origine
d'une hypothèse (« sur 0,00–3,125 m »).

La règle du choix de profilé (décision du bureau du 17/12/2026) : la valeur SAISIE, telle que l'état la garde, quand elle
tombe sur le millimètre — une saisie, et ce qui s'en déduit exactement (un appui, un maintien, une borne de charge, le
bout d'un débord, un tronçon, L_d) : au moins deux décimales, trois au plus ; deux décimales sinon (une position
CALCULÉE : un extrême, une racine, une fraction de portée). 6,125 → « 6,125 » (deux décimales écrivaient « 6,13 » à côté
de « L = 6,125 m ») ; 6 → « 6,00 » ; 2,2222 → « 2,22 ».

COPIE NOMMÉE de ``api_web.commun.metres`` (l'écran, la note et le dessin écrivent par elle) : le moteur n'importe pas
l'écran. tests/test_api_web_ecritures.py les lie, valeur par valeur ; ``acier.formats.nb`` (la valeur saisie, copie
nommée de ``api_web.commun.nb``) et ``resultat.fr`` (un résultat) font le reste, et l'écrivain du signe du moteur
(``acier.ecriture.signe``) pose le signe moins « − » d'une valeur négative, comme l'écran (lot DH, étape 4, T2).
"""
import math
import numbers

from acier import ecriture as EC
from acier import formats as FMT

from .resultat import fr

SUR_LE_MM = 1e-6          # |1000·x − round(1000·x)| au plus : la valeur tombe sur le millimètre (api_web.commun.SUR_LE_MM)
FINE = "\u202f"           # l'espace fine insécable entre les milliers (celle de ``resultat.fr``)


def metres(x) -> str:
    """Une abscisse ou une longueur ``x`` (m) écrite par la règle du choix de profilé ; « — » si absente ou non finie."""
    if x is None or isinstance(x, bool) or not isinstance(x, numbers.Real) or not math.isfinite(x):
        return "—"
    v = float(x)
    if EC.hors_mm(v):                                  # (enregistrée avant la règle du millimètre : jamais arrondie)
        return EC.saisie(v, 2, 6)
    if abs(1000.0 * v - round(1000.0 * v)) <= SUR_LE_MM:
        ent, _, dec = FMT.nb(v, 3).partition(",")
        signe, chiffres = ("-", ent[1:]) if ent.startswith("-") else ("", ent)
        return EC.signe(signe + f"{int(chiffres):,}".replace(",", FINE) + "," + dec.ljust(2, "0"))
    return EC.signe(fr(v, 2))
