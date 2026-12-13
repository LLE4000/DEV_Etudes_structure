# -*- coding: utf-8 -*-
"""Le TAUX d'un assemblage — une source pour l'écran du site (``api_web/assemblages.py`` : ``eta_R``, la tête du
résultat, ses couleurs), le document du site (``api_web/note_assemblages.info_recap``), le rapport de projet de
Streamlit (``acier/rapport_projet.notes``) et la note A3 (``note_a3_textes.taux_max`` : le bandeau, la dernière ligne
du récapitulatif).

Le taux d'un assemblage est son η max, borné à 100 % quand sa vérification gouvernante est vérifiée (``eta_vu``) ;
une pince ou un entraxe NON conforme du Tableau 3.3 le porte au moins à son propre rapport (``taux_distance``) — la
pince GOUVERNE alors (``pince_gouverne``). Relecture NA3 du 13/12/2026 : le récapitulatif du site écrivait 107,1 %
(la pince p1 = 150 mm > 14·t = 140 mm), le bandeau de la note et le rapport de Streamlit 39,7 % (l'η max des seules
vérifications) — deux règles non liées, pour le même assemblage, dans le même PDF.

Ce fichier ne CALCULE rien de neuf : il choisit, parmi ce que le moteur a nommé (``R.eta_max``, ``R.gov``, ``R.dist``),
ce qui fait le taux affiché."""
import math


def eta_vu(eta, ok=True):
    """Le taux à MONTRER : celui du moteur, sauf qu'un taux que le moteur déclare vérifié ne passe pas 100 %. Le
    moteur admet η ≤ 1 + 10⁻⁹ (``c.ok``, l'arrondi des flottants : une gorge égale à la gorge minimale, un effort
    pile à la résistance) et l'écran Streamlit écrit alors « 100,0 % · VÉRIFIÉ » ; sans cette borne, le site écrivait
    « 101 % » en rouge, « Non conforme », à côté de « E<sub>d</sub> ≤ R<sub>d</sub> »."""
    if ok and isinstance(eta, (int, float)) and math.isfinite(eta) and eta > 1:
        return 1.0
    return eta


def taux_distance(x) -> float:
    """Le rapport d'une pince à sa limite (e,min / e, ou e / e,max), une PROJECTION pour la jauge et la couleur de la
    ligne du Tableau 3.3 (l'écran Streamlit n'y montre que ✓ / ✗) ; le verdict reste celui du moteur (``x.ok``)."""
    t = 0.0
    if x.min and x.val:
        t = max(t, x.min / x.val)
    elif x.min and not x.val:
        t = 9.99
    if x.max:
        t = max(t, x.val / x.max)
    # une pince que le moteur déclare conforme (sa tolérance : val ≥ min − 0,001 mm) ne passe pas 100 % : p₁ = 48,4 mm
    # pour 2,2·d₀ = 48,400000000000006 mm s'écrivait « 101 % » rouge, quand le Tableau 3.3 la dit conforme
    return min(t, 1.0) if x.ok else min(t, 9.99)


def pince_ko(R):
    """La pince ou l'entraxe non conforme le plus défavorable (Tableau 3.3), ou None."""
    ko = [x for x in (R.get("dist") or []) if not x.ok]
    return max(ko, key=taux_distance) if ko else None


def _eta_verifications(R):
    """L'η max des vérifications, tel qu'on le montre (``eta_vu`` : le verdict de celle qui gouverne)."""
    g = R.get("gov")
    return eta_vu(R.eta_max, g.ok if g is not None else bool(R.verified))


def pince_gouverne(R):
    """La pince non conforme qui GOUVERNE l'assemblage — son rapport atteint au moins l'η max des vérifications —, ou
    None (aucune pince non conforme, ou un η max hors échelle)."""
    p = pince_ko(R)
    eta = _eta_verifications(R)
    if p is not None and isinstance(eta, (int, float)) and math.isfinite(eta) and taux_distance(p) >= eta:
        return p
    return None


def alerte_gouverne(R):
    """L'alerte BLOQUANTE qui gouverne (élément hors platine, boulon dans l'emprise d'un élément…) : la géométrie est
    non valide, aucune pince n'est en cause et le moteur n'a rien trouvé au-delà de 100 % — sinon None."""
    if R.get("dist_ok", True) and R.get("geo_ok", True):
        return None
    eta = _eta_verifications(R)
    if pince_ko(R) is not None or not (isinstance(eta, (int, float)) and math.isfinite(eta) and eta <= 1):
        return None
    return next((a for a in (R.get("alerts") or []) if getattr(a, "block", False)), None)


def eta_assemblage(R):
    """Le taux affiché d'un assemblage : son η max, borné à 100 % quand sa vérification gouvernante est vérifiée ; une
    pince ou un entraxe NON conforme (Tableau 3.3) le porte au moins à son propre rapport. Le moteur qui trouve la
    géométrie non valide ne calcule plus les résistances qui en dépendent : pied de poteau « à la main », une tige à
    30 mm du bord pour 1,2·d₀ = 31,2 mm, son η max tombait à 0,03 % et la tête de la note écrivait « 0 % » à côté de
    « Non conforme », quand la ligne « Géométrie » disait 104 %."""
    eta = _eta_verifications(R)
    p = pince_ko(R)
    if p is not None:
        t = taux_distance(p)
        if not isinstance(eta, (int, float)) or (math.isfinite(eta) and t > eta):
            return t
    return eta
