# -*- coding: utf-8 -*-
"""LA NOTE PDF D'UN MODULE : ce que la note du site donne à son générateur, et le fichier à télécharger (30/12/2026 : dix
modules l'écrivaient chacun de son côté).

L'IDENTIFICATION de la garde, des en-têtes et des cartouches est TOUJOURS celle de la note du site (R2 : une seule source —
son nom, son chantier, son indice, la date du jour que la page envoie) : projet = le chantier, à défaut le nom de la note ;
partie = le nom de la note quand il y a un chantier, sinon le titre du module ; indice = celui de la note, « A » à défaut ;
date = celle de la page, à défaut celle du jour (le générateur). Le fichier : « Note de calcul - <nom de la note>.pdf »."""
import base64
from typing import Dict, Optional, Sequence

from . import commun as C


def texte(x) -> str:
    return str(x or "").strip()


def nom_note(infos: Optional[Dict], elements: Optional[Sequence], titre: str) -> str:
    """Le nom de la note : celui que la note du site porte ; à défaut, le nom de son élément quand il est seul ; sinon le
    titre du module."""
    seul = elements[0] if elements and len(elements) == 1 and isinstance(elements[0], dict) else {}
    return texte((infos or {}).get("nom")) or texte(seul.get("nom")) or titre


def infos_doc(nom: str, infos: Optional[Dict], titre: str) -> Dict:
    """Les « infos » du générateur ({"nom_projet", "partie", "indice"[, "date"][, "sans_taux"]}) depuis celles de la note du
    site ({nom, chantier, indice, date[, sans_taux]}) ; ``nom`` : le nom de la note."""
    infos = infos or {}
    chantier, date = texte(infos.get("chantier")), texte(infos.get("date"))
    out = {"nom_projet": chantier or nom, "partie": nom if chantier else titre, "indice": texte(infos.get("indice")) or "A"}
    if date:
        out["date"] = date
    if infos.get("sans_taux"):
        out["sans_taux"] = True
    return out


def fichier(nom: str, octets: bytes, sorte: str = "Note de calcul") -> Dict:
    """Le fichier à télécharger : {"nom", "type": "application/pdf", "base64"} (le routeur le contrôle)."""
    return {"nom": C.nom_fichier(f"{sorte} - {nom}", "pdf"), "type": "application/pdf", "base64": base64.b64encode(octets).decode("ascii")}
