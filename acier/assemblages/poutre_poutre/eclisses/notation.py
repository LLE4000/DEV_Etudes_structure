# -*- coding: utf-8 -*-
"""Textes du joint par éclisses pour l'écran et la note : références courtes et lignes d'alerte. Le moteur écrit en
notation finale ; ``ref_courte`` est celle de la famille, avec le guide de ce joint (SCI P398)."""
import re

from acier.formats import F
from ..doubles_cornieres.notation import ref_courte as _ref_courte_famille
from acier.assemblages import ed_saisi as ES
from acier.assemblages import frottement as FR

NOTATIONS = ("Notations : EN 1993-1-8 Tab. 3.3 (e1, p1, e2, p2) ; g : jeu ; e1,b, e2,b : pinces à l'about ; w : entraxe des "
             "files voisines de l'âme ; tp, bp, hp : plats ; F : effort des couvre-joints d'une semelle ; Ff : effort de la "
             "semelle (traction +) ; Mw, Mg : moments de l'âme et du groupe ; e : axe du joint → centre du groupe ; ntrous : trous sur "
             "le plan de traction (0,5 : un demi-trou).")

# (les titres des formules portent la NATURE d'une vérification qui n'est pas l'Eurocode seul — « [COMP] », « [INT] » :
# la légende les explique sur la page qui les imprime)
LEGENDE_REFERENCES = ("Références : EC3 = EN 1993-1-8 sauf indication (§, Tab.) ; EC3-1-1 = EN 1993-1-1 ; P398 = SCI P398 "
                      "(joints de continuité, §4) ; MSB P5 ; « usage du bureau » : règle de la note du bureau, côté sûr ; "
                      "[COMP] : modèle d'un guide ; [INT] : interprétation.")


def ref_courte(ref):
    """La référence courte de la famille ; « SCI P398 §4.3 étape 5 » → « P398 §4.3 ét. 5 »."""
    return _ref_courte_famille((ref or "").replace("SCI P398", "P398").replace(" étape ", " ét. "))


TITRES_ALERTES = {
    "conge_s": "Impossible — boulons de semelle sur le congé", "conge_i": "Impossible — boulons de semelle sur le congé",
    "bi_s": "Impossible — demi-plat intérieur dans le congé", "bi_i": "Impossible — demi-plat intérieur dans le congé",
    "be_s": "Couvre-joint plus large que la semelle", "be_i": "Couvre-joint plus large que la semelle",
    "rec_s": "Couvre-joints plus faibles que la semelle (avis)", "rec_i": "Couvre-joints plus faibles que la semelle (avis)",
    "hp_w": "Impossible — éclisses d'âme dans les congés",
    "e1_w": "Impossible — rangées hors des éclisses",
    "ecl_cj": "Impossible — éclisse contre un demi-plat intérieur",
    "un_boulon": "Impossible — un seul boulon d'âme",
    "combis": "Aucune combinaison d'efforts",
    "effort": "Impossible — un effort manque ou ne se lit pas",
    "gamma": "Coefficient partiel nul ou négatif",
    "cat_cl": "Catégorie B ou C : boulons 8.8 ou 10.9 requis (§3.4.1)",
    **FR.TITRES,
    "glisse": "Boulons non précontraints : le joint peut glisser (avis)",
    "res_min": "Joint sous le quart de la résistance de la poutre (avis)",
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
    """``(titre, détail)`` — le détail est la première phrase chiffrée, ou la ligne du Tableau 3.3 (valeur, limite)."""
    if a.id.startswith("dist_"):
        for x in R.dist:
            if x.alert == a.id:
                if x.val < x.min - 0.001:
                    det = ES.nombre(x.val, 1) + " mm < " + F(x.kmin, 1) + "·d0 = " + F(x.min, 1) + " mm"
                else:
                    det = ES.nombre(x.val, 1) + " mm > " + F(x.max, 0) + " mm"
                return titre_alerte(a), det
    return titre_alerte(a), _premiere_phrase(a.why) if a.why else ""
