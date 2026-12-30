# -*- coding: utf-8 -*-
"""La NOTE DE CALCUL PDF du module « Choix de profilé » (les barres en acier) sur le site : la PLOMBERIE entre la note
du site et le générateur ``api_web/note_profil_a3.py`` (le gabarit A3 des notes acier depuis le lot NA4, décisions du
propriétaire du 12/12/2026).

Le générateur fait TOUTE la note en un document A3 paysage : la garde du gabarit (projet, partie, date, indice,
sommaire), le récapitulatif des barres (le profilé retenu, son taux), puis, par barre, ses pages de calcul — sur l'état
de la note du site ({"version", "elements", "actif", "impression"}), qui EST l'entrée du moteur : la note refait le
calcul de chaque barre par ``profil.calculer``, la fonction de l'écran, et imprime les méthodes que son option dit
(``profil.IMPRESSION``). Ses formules sont celles que le moteur écrit (``acier/barre/developpement.py``).

L'identification de la garde et des en-têtes, et le nom du fichier : ``api_web/note_commune.py``. L'option « sans les
taux » (``infos["sans_taux"]``) passe au générateur.

``api_web/profil.telecharger(etat, "note_pdf", infos)`` appelle ``fichier`` par import paresseux. Une barre que le
moteur refuse, ou une note qui ne tiendrait pas dans sa mise en page, est REFUSÉE avec le message du générateur
(ValueError) : jamais une note tronquée ni un chiffre faux.

    pdf(etat, infos) -> bytes            infos = {nom, chantier, indice, date[, sans_taux]} de la note du site
    fichier(etat, infos) -> {"nom", "type": "application/pdf", "base64"}      (le contrat de api_web/note_poutre.fichier)
"""

import copy
from typing import Dict, Optional

from . import note_commune as NCO

TITRE = "Barres en acier"


def infos_doc(etat: Dict, infos: Optional[Dict]) -> Dict:
    return NCO.infos_doc(NCO.nom_note(infos, etat.get("elements"), TITRE), infos, TITRE)


def pdf(etat: Dict, infos: Optional[Dict] = None) -> bytes:
    """La note PDF (octets) de toute la note : la garde, le récapitulatif, puis la note de chaque barre."""
    from . import note_profil_a3 as NT
    return NT.generer_note(etat, infos_doc(etat, infos))


def fichier(etat: Dict, infos: Optional[Dict] = None) -> Dict:
    return NCO.fichier(NCO.nom_note(infos, etat.get("elements"), TITRE), pdf(copy.deepcopy(etat), infos))
