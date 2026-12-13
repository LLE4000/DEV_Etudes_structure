# -*- coding: utf-8 -*-
"""Le gabarit A3 des notes acier — le TAUX écrit (une responsabilité : comment un taux s'imprime).

Un TAUX s'écrit comme l'écran du site l'affiche (décision du propriétaire du 10/12/2026 : une décimale, « le
formateur du site ») : ``taux_vu`` est la règle de ``api_web.assemblages.taux_c`` — un taux que le moteur déclare
vérifié ne passe pas 100 %, et l'arrondi ne quitte pas la bande de sa couleur (100,02 % NON OK s'écrit 100,1 %, jamais
« 100,0 % » qui se lirait admis ; 94,995 % s'écrit 94,9 %, pas 95,0 %). ``DECIMALES`` : une décimale partout dans
l'A3 (blocs, récapitulatif, taux par élément du bandeau, récapitulatif du document)."""
import math

from acier.formats import F, fixe

# les SEUILS des couleurs d'un taux — COPIE NOMMÉE de la source unique du site (``acier/garde_corps/membres.py`` :
# ``SEUIL_ATTENTION``, ``SEUIL_NOK``, ``statut``, qu'importent l'écran et ses modules). Le kit n'importe aucun module
# client (relecture NA3 du 13/12/2026 : il importait le paquet du garde-corps, que le contrôle d'indépendance ne voyait
# pas) ; déplacer la source changerait l'empreinte de calcul de chaque module du site. tests/test_note_a3_relecture.py
# lie les deux (mêmes seuils, même bande pour chaque taux).
SEUIL_ATTENTION, SEUIL_NOK = 0.95, 1.0
OK, ATTENTION, NOK = "ok", "attention", "nok"


def statut(eta):
    """La bande d'un taux : « ok » sous ``SEUIL_ATTENTION``, « attention » jusqu'à ``SEUIL_NOK``, « nok » au-delà —
    la règle de ``acier/garde_corps/membres.statut`` (copie nommée)."""
    if eta > SEUIL_NOK:
        return NOK
    if eta >= SEUIL_ATTENTION:
        return ATTENTION
    return OK

# les décimales d'un taux, partout dans une note A3 (décision du propriétaire du 10/12/2026 : « les taux gardent UNE
# décimale », le formateur du site)
DECIMALES = 1
# au-delà, un taux s'écrit « > 999 % » (la valeur exacte n'apprend rien ; acier.formats.pct, api_web.commun)
PLAFOND = 9.99


def taux_vu(eta, ok=True, nd=DECIMALES):
    """Le taux AFFICHÉ, en % arrondi à ``nd`` décimales — la règle de l'écran du site, copie NOMMÉE de
    ``api_web.assemblages.taux_c`` (``eta_vu`` puis ``taux`` : ``commun.pct``, plafonné à 999 %) ; la note ne lit pas
    l'écran (le paquet de la note et le moteur n'importent pas api_web) — tests/test_note_a3.py § 6 les lie, aux bords
    des bandes. Un taux déclaré vérifié (``ok``) ne passe pas 100 % ; l'arrondi (demi vers l'extérieur, ``fixe``) ne
    quitte pas la bande de la couleur (les seuils : ``statut``, copie nommée de ``membres.statut``, la source du site). None : None."""
    if eta is None or not isinstance(eta, (int, float)) or math.isnan(eta):
        return None
    if ok and math.isfinite(eta) and eta > 1:
        eta = 1.0
    if not math.isfinite(eta) or eta > PLAFOND:
        eta = PLAFOND
    k = 10 ** nd
    v = float(fixe(eta * 100, nd))
    st = statut(eta)
    if st == NOK:
        v = max(v, 100 + 1 / k)
    elif st == ATTENTION:
        v = min(max(v, 95.0), 100.0)
    else:
        v = min(v, 95 - 1 / k)
    return round(v, nd)


def pct_vu(eta, ok=True, nd=DECIMALES):
    """Un taux écrit (« 35,4 % ») par la règle de l'écran du site (``taux_vu``) ; au-delà de l'échelle, « > 999 % » ;
    « — » s'il manque."""
    v = taux_vu(eta, ok, nd)
    if v is None:
        return "—"
    if not math.isfinite(eta) or eta > PLAFOND:
        return "> 999 %"
    return F(v, nd) + " %"
