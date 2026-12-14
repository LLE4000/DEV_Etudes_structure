# -*- coding: utf-8 -*-
"""La NOTE DE CALCUL PDF du module « Choix de profilé » (les barres en acier) sur le site : la PLOMBERIE entre la note
du site et le générateur ``api_web/note_profil_a3.py`` (le gabarit A3 des notes acier depuis le lot NA4, décisions du
propriétaire du 12/12/2026).

Le générateur fait TOUTE la note en un document A3 paysage : la garde du gabarit (projet, partie, date, indice,
sommaire), le récapitulatif des barres (le profilé retenu, son taux), puis, par barre, ses pages de calcul — sur l'état
de la note du site ({"version", "elements", "actif", "impression"}), qui EST l'entrée du moteur : la note refait le
calcul de chaque barre par ``profil.calculer``, la fonction de l'écran, et imprime les méthodes que son option dit
(``profil.IMPRESSION``). Ses formules sont celles que le moteur écrit (``acier/barre/developpement.py``).

L'IDENTIFICATION de la garde et des en-têtes est TOUJOURS celle de la note du site : projet = le chantier, à défaut le
nom de la note ; partie = le nom de la note quand il y a un chantier, sinon le titre du module ; indice = celui de la
note, « A » à défaut ; date = celle de la page, à défaut celle du jour. Le fichier : « Note de calcul - <nom>.pdf ».
L'option « sans les taux » (``infos["sans_taux"]``) passe au générateur.

``api_web/profil.telecharger(etat, "note_pdf", infos)`` appelle ``fichier`` par import paresseux. Une barre que le
moteur refuse, ou une note qui ne tiendrait pas dans sa mise en page, est REFUSÉE avec le message du générateur
(ValueError) : jamais une note tronquée ni un chiffre faux.

    pdf(etat, infos) -> bytes            infos = {nom, chantier, indice, date[, sans_taux]} de la note du site
    fichier(etat, infos) -> {"nom", "type": "application/pdf", "base64"}      (le contrat de api_web/note_poutre.fichier)
"""
import base64
import copy
from typing import Dict, Optional

TITRE = "Barres en acier"


def _texte(x) -> str:
    return str(x or "").strip()


def nom_note(etat: Dict, infos: Optional[Dict]) -> str:
    """Le nom de la note : celui que la note du site porte ; à défaut, le nom de la barre quand elle est seule, le titre
    du module sinon."""
    nom = _texte((infos or {}).get("nom"))
    if nom:
        return nom
    els = etat.get("elements") or []
    if len(els) == 1 and isinstance(els[0], dict):
        return _texte(els[0].get("nom")) or TITRE
    return TITRE


def infos_doc(etat: Dict, infos: Optional[Dict]) -> Dict:
    """Les « infos » du générateur ({"nom_projet", "partie", "indice", "date"[, "sans_taux"]}) depuis celles de la note
    du site : la correspondance de la note de la poutre (api_web/note_poutre.py)."""
    infos = infos or {}
    nom, chantier = nom_note(etat, infos), _texte(infos.get("chantier"))
    out = {"nom_projet": chantier or nom, "partie": nom if chantier else TITRE, "indice": _texte(infos.get("indice")) or "A"}
    if _texte(infos.get("date")):
        out["date"] = _texte(infos.get("date"))
    if infos.get("sans_taux"):
        out["sans_taux"] = True
    return out


def pdf(etat: Dict, infos: Optional[Dict] = None) -> bytes:
    """La note PDF (octets) de toute la note : la garde, le récapitulatif, puis la note de chaque barre."""
    from . import note_profil_a3 as NT
    return NT.generer_note(etat, infos_doc(etat, infos))


def fichier(etat: Dict, infos: Optional[Dict] = None) -> Dict:
    """Le fichier à télécharger : {"nom", "type": "application/pdf", "base64"} (le routeur le contrôle)."""
    from . import commun as C
    infos = dict(infos or {})
    octets = pdf(copy.deepcopy(etat), infos)
    return {"nom": C.nom_fichier(f"Note de calcul - {nom_note(etat, infos)}", "pdf"), "type": "application/pdf",
            "base64": base64.b64encode(octets).decode("ascii")}
