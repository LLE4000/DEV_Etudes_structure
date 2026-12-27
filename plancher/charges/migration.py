# -*- coding: utf-8 -*-
"""LA MIGRATION des textes de GABARIT qu'une note des charges sur plancher a gardés (lot DH, étape 5, reliquat 51 ;
décision du 22/12/2026).

Choisir un type de hourdis COPIE les valeurs de sa fiche dans le cas (``etat.appliquer_type_hourdis``), son texte
« source » compris ; une fiche ajoutée depuis le cas le recopie encore (``etat.ajouter_fiche_hourdis``). Le texte du
gabarit livré a perdu ses repères internes le 19/12/2026 (« depuis la fiche du fabricant (P-1) … »), la source d'une filière du
catalogue son chemin de fichier le 23/12/2026 : une note enregistrée avant garde l'ancien, à l'écran et dans sa note PDF.

La règle, à l'OUVERTURE d'une note (``api_web/plancher.normaliser`` et le fichier de l'écran d'origine, ``etat.charger``) :
un texte ÉGAL MOT POUR MOT à un ancien gabarit est remplacé par celui d'aujourd'hui, lu dans la fiche livrée — jamais un
texte que l'utilisateur a retouché, ne serait-ce que d'une espace ; jamais un filtre à l'affichage. Aucune valeur ne
change : le calcul d'une note migrée est le même, au bit près (tests/test_etats_anciens.py)."""
from typing import Dict

from . import bibliotheque as BIB

# {l'ANCIEN texte, mot pour mot : le nom de la fiche livrée (hourdis.json) qui porte celui d'aujourd'hui, ou None : la source
# d'une filière du catalogue (``bibliotheque.SOURCE_PROFILS``)} — un gabarit dont le texte change de nouveau y ajoute une ligne,
# l'ancienne reste (une note peut dater de l'une ou de l'autre)
ANCIENS = {
    # plancher/donnees/hourdis.json, du 02/11/2026 au 19/12/2026
    "GABARIT : aucune valeur de catalogue n'est livrée. Renseigner M_Rd, V_Rd (par élément) et leur nature depuis la fiche du "
    "fabricant (P-1), I (m⁴), la pression locale admissible sur la membrure (P-5), le moment de fissuration s'il est publié "
    "(P-11), les valeurs avec dalle de compression et la classe exigée (P-17).": "Hourdis générique 200 · à renseigner",
    # la source d'une filière choisie au catalogue : le chemin d'un fichier du dépôt, jusqu'au 23/12/2026
    "acier/donnees/profiles.json": None,
}


def _aujourdhui(ancien: str) -> str:
    """Le texte d'aujourd'hui de ce qui portait ``ancien`` (une source : la fiche livrée, ou la constante du catalogue)."""
    fiche = ANCIENS[ancien]
    return BIB.SOURCE_PROFILS if fiche is None else next(d["source"] for d in BIB._lire("hourdis.json") if d["nom"] == fiche)


def source(texte):
    """La « source » gardée par une note : celle d'aujourd'hui si elle est, mot pour mot, un ancien texte de gabarit ; rendue telle
    quelle sinon (retouchée, saisie, vide, ou d'un catalogue)."""
    return _aujourdhui(texte) if isinstance(texte, str) and texte in ANCIENS else texte


def migrer(etat: Dict) -> int:
    """Remplace, dans l'état ``etat`` (relu, modifié sur place), chaque texte de gabarit ancien : le hourdis et les filières de
    chaque cas, les fiches du fichier. Rend le nombre de textes remplacés (0 : la note n'en portait pas)."""
    n = 0
    cas = [c for c in etat.get("cas") or [] if isinstance(c, dict)]
    fiches = etat.get("fiches") if isinstance(etat.get("fiches"), dict) else {}
    porteurs = [(c.get("plancher") or {}).get("hourdis") for c in cas if isinstance(c.get("plancher"), dict)]
    porteurs += [f for c in cas for f in c.get("filieres") or []]
    porteurs += [f for k in ("hourdis", "repartiteurs") for f in fiches.get(k) or []]
    for p in porteurs:
        if isinstance(p, dict) and isinstance(p.get("source"), str) and p["source"] in ANCIENS and source(p["source"]) != p["source"]:
            p["source"] = source(p["source"])
            n += 1
    return n
