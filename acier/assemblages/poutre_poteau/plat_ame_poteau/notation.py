# -*- coding: utf-8 -*-
"""Textes du plat d'âme sur poteau pour l'écran et la note : références
courtes et lignes d'alerte. Le moteur écrit directement en notation finale
(hp, tp, zp, e2,b, twP, tfP…) — pas de couche de correspondance ;
``ref_courte`` est celle de la famille (module doubles cornières)."""
import re

from acier.formats import F
from ...poutre_poutre.doubles_cornieres.notation import ref_courte as _ref_courte_famille
from acier.assemblages import ed_saisi as ES
from acier.assemblages import sci as SCI
from acier.assemblages import trous as TR
from acier.assemblages import frottement as FR
from acier.assemblages import une_rangee as UR

# Commentaires internes que le moteur porte dans ses références (« — même
# modèle que … ») : retirés de la VUE (écran, note, export), le moteur ne
# change pas.
_COMMENTAIRES_INTERNES = re.compile(r"\s+—\s+même modèle que[^;]*")


def ref_courte(ref):
    """La référence courte de la famille, sans les commentaires internes du moteur."""
    return _ref_courte_famille(_COMMENTAIRES_INTERNES.sub("", ref or ""))


# La ligne « Notations » du pied de la note ET le paragraphe « Notations » de
# l'onglet Méthode : une source (charte du 01/11/2026, point 4 — les cotes ne
# portent plus que leur symbole). Elle tient sur la ligne de la note
# (≤ 798 pt à 5,6 pt, contrôlé par la suite d'écran).
NOTATIONS = ("Notations : EN 1993-1-8 Tab. 3.3 (e1, p1, e2, p2) ; hp, bp, tp : plat ; zc : position du "
             "plat ; e2,b : pince à l'about ; c, dc : grugeage ; gh : jeu à l'about ; "
             "rc : recoupe des semelles ; j : jeu latéral ; ℓ : largeur droite entre congés ; "
             "h, b, tw, tf : poteau ; a : gorge (cordon double) ; z, zp : face d'appui → groupe, "
             "→ 1ʳᵉ file (P358) ; e_col : axe du poteau → attache.")

LEGENDE_REFERENCES = ("Références : EC3 = EN 1993-1-8 sauf indication (§, Tab.) ; EC3-1-1 = EN 1993-1-1 ; "
                      "MSB P5 ; P358 = SCI P358 ; ECCS = ECCS n°126 ; plat long : χLT de l'EC3-1-1 "
                      "§6.3.2.2 (P358, Check 3).")

TITRES_ALERTES = {
    "e1bot": "Impossible — pince basse du groupe de boulons",
    "e2p": "Impossible — plat trop court (pince e2 au bord libre)",
    "zc_top": "Impossible — dessus du plat dans le grugeage ou le congé",
    "h_dispo": "Impossible — hauteur disponible insuffisante",
    "aile_poutre": "Impossible — la semelle ne passe pas entre les ailes du poteau",
    "one_bolt": "Impossible — un seul boulon",
    "d0_manq": "Trou surdimensionné : saisir d0",
    **TR.TITRES,
    **FR.TITRES,
    **UR.TITRES,
    "w_court": "Impossible — cordon trop court pour porter un effort (§4.5.1(2))",
    "pince_2d": "Pince < 2·d : articulation à justifier",
    "boul_det": "Boulons hors du détail éprouvé (8.8 non précontraints)",
    "V_inv": "VEd négatif : calculé en valeur absolue, chemin de l'effort à justifier",
    "blf_off": "Assemblage long (Lj > 15·d) : βLf non appliqué (option)",
    "tp_duct": "Ductilité non assurée (recommandation)",
    "duct_nc": "Ductilité : règle non couverte au-delà du S355 (recommandation)",
    "hp_rec": "hp < 0,6·h : maintien en torsion non assuré (recommandation)",
    "long_nr": "Plat long et poutre non maintenue : à justifier",
    "b1_long": "Cas (b) variante b1 : bras z triplé, plat long",
    "ame_hp": "Appui dans l'âme : poinçonnement et chaînage vérifiés, NEd à l'ELU à justifier",
    "a_rec": "Gorge sous la pleine résistance : articulation à justifier",
    "MEd": "MEd ≠ 0 : traité comme moment parasite",
    "NEd": SCI.TITRE_AME_SOUS_N,
    "NEd_aile": "NEd de traction : flexion hors plan de l'aile du poteau non vérifiée",
    "N_tying": "NEd en tying : force de chaînage vérifiée seule (γMu)",
    "cat_cl": "Catégorie B ou C : boulons 8.8 ou 10.9 requis (§3.4.1)",
}


def ec(txt):
    """Identité (les textes du moteur sont déjà en notation finale)."""
    return txt or ""


def titre_alerte(a):
    if a.id.startswith("dist_"):
        return "Tab. 3.3 — " + a.msg.split(" : ", 1)[1].rstrip(".") if " : " in a.msg else a.msg
    return TITRES_ALERTES.get(a.id, a.msg)


def _premiere_phrase(txt):
    m = re.match(r"(.+?\.)(?:\s|$)", txt)
    return (m.group(1) if m else txt).rstrip(".")


def ligne_alerte(a, R):
    """``(titre, détail)`` — le détail est la première phrase chiffrée, ou la
    ligne du Tableau 3.3 (valeur, limite)."""
    if a.id.startswith("dist_"):
        for x in R.dist:
            if x.alert == a.id:
                if x.val < x.min - 0.001:
                    det = ES.nombre(x.val, 1) + " mm < " + F(x.kmin, 1) + "·d0 = " + F(x.min, 1) + " mm"
                else:
                    det = ES.nombre(x.val, 1) + " mm > " + F(x.max, 0) + " mm"
                return titre_alerte(a), det
    return titre_alerte(a), _premiere_phrase(a.why) if a.why else ""
