# -*- coding: utf-8 -*-
"""LA LIGNE DE COMMANDE de « Section quelconque » (spec § 9.3) : au PC, une lettre tapée, le dessin ayant le focus,
ouvre un champ ; Entrée exécute, Échap ferme ; rien n'est affiché au repos. Une commande est une PHRASE D'OPÉRATION
écrite en court, et la complétion propose la phrase entière, avec les mots du volet Opérations
(api_web/biblio_sections_phrases.phrase : R2).

    tube 1100 10,2        Tube Ø 1 100 × 10,2              hea 200 (toute famille du catalogue)   HEA 200
    plat 220 12           Plat 220 × 12                    rond 30                                Rond Ø 30
    entaille 150 x3       Entaille 150 arc ext. à 90° · ×3 autour du centre (sur le dernier tube posé)
    trou 22 20 y 89       Trou 22 × 20 à y = 89            trou 30 (z 40)                         Trou Ø 30
    coupe z 50            Coupe horizontale à z = 50 (le haut est enlevé ; ⇄ l'inverse)

C'est une FAÇON DE SAISIR, pas une fonction : tout ce qu'elle fait se fait aussi aux gestes, aux trois formats (R1). Les
longueurs sont dans l'unité de l'affichage (le document parle en mm). Une commande incomprise est dite, rien ne change.

    executer(document, texte) -> (document, ouvrir, message)
    completer(texte, document) -> [{texte, phrase}]
"""
import copy
import re
from typing import Dict, List, Optional, Tuple

from rdm import section_profils as PR

from . import biblio_sections_phrases as PH

PROPOSITIONS = (("tube", "tube 1100 10,2"), ("hea", "hea 200"), ("plat", "plat 220 12"), ("rond", "rond 30"),
                ("entaille", "entaille 150 x3"), ("trou", "trou 22 20 y 89"), ("coupe", "coupe z 50"))
COMPLETIONS_MAX = 6


def _familles() -> Dict[str, str]:
    """{famille en minuscules sans espace : famille du catalogue} — « hea », « ipea » (IPE A), « chsf » (CHS-F)."""
    out = {}
    for p in PR._catalogue().values():
        f = p.get("famille")
        if f:
            out[re.sub(r"[^a-z0-9]", "", f.lower())] = f
    return out


def _nombres(mots: List[str]) -> List[float]:
    out = []
    for m in mots:
        try:
            out.append(float(m.replace(",", ".").replace(PH.MOINS, "-")))
        except ValueError:
            pass
    return out


def _apres(mots: List[str], cle: str) -> Optional[float]:
    """La valeur qui suit un mot (« y 89 », « z 40 »)."""
    for i, m in enumerate(mots[:-1]):
        if m == cle:
            v = _nombres([mots[i + 1]])
            if v:
                return v[0]
    return None


def _nouvel_id(doc: Dict) -> int:
    return max([o["id"] for o in doc.get("objets") or ()] + [0]) + 1


def _profil(famille: str, taille: float) -> Tuple[Optional[str], Optional[str]]:
    """(nom du profilé, message) : le nom exact du catalogue, sinon la taille la plus proche proposée."""
    noms = [n for n, p in PR._catalogue().items() if p.get("famille") == famille]
    t = PH.longueur(taille).replace(PH.FINE, "").replace(" ", "")
    for n in noms:
        if n.replace(" ", "").lower() == f"{famille}{t}".replace(" ", "").lower():
            return n, None
    proches = sorted(noms, key=lambda n: abs(float((_nombres([n.split(" ")[-1].split("x")[0]]) or [0.0])[0]) - taille))
    return None, f"« {famille} {t} » n'est pas au catalogue" + (f" : {proches[0]} ?" if proches else "")


def executer(document: Dict, texte: str) -> Tuple[Dict, Optional[str], Optional[str]]:
    """Le document après la commande, la cote à ouvrir ensuite (ou None) et un message (une commande incomprise)."""
    doc = copy.deepcopy(document)
    mots = str(texte or "").strip().lower().replace(PH.MOINS, "-").split()
    if not mots:
        return doc, None, None
    f = PH.UNITES.get(doc.get("unite", "mm"), PH.UNITES["mm"])[0]
    k, args = mots[0], mots[1:]
    nums = [x * f for x in _nombres(args)]
    i = _nouvel_id(doc)
    objets = doc.setdefault("objets", [])
    if k == "tube" and len(nums) >= 2:
        objets.append({"id": i, "role": "plein", "forme": {"type": "tube", "d": nums[0], "t": nums[1]}, "pos": [0.0, 0.0]})
        return doc, None, None
    if k == "plat" and len(nums) >= 2:
        objets.append({"id": i, "role": "plein", "forme": {"type": "plat", "b": nums[0], "h": nums[1]}, "pos": [0.0, 0.0]})
        return doc, None, None
    if k == "rond" and nums:
        objets.append({"id": i, "role": "plein", "forme": {"type": "rond", "d": nums[0]}, "pos": [0.0, 0.0]})
        return doc, None, None
    if k == "entaille" and nums:
        h = next((o for o in reversed(objets) if o["role"] == "plein" and (o["forme"].get("type") == "tube" or (
            o["forme"].get("type") == "profil" and str(o["forme"].get("famille", "")).startswith("CHS")))), None)
        if h is None:
            return document, None, "Entaille : il faut d'abord un tube."
        o = {"id": i, "role": "trou", "forme": {"type": "entaille", "hote": h["id"], "angle": 90.0, "largeur": nums[0], "mesure": "arc",
                                                 "rayon": "ext", "flancs": "radiaux"}, "cibles": [h["id"]]}
        x = next((a for a in args if re.fullmatch(r"[x×]\d+", a)), None)
        if x:
            n = max(2, min(int(x[1:]), 360))
            o["repeter"] = {"type": "polaire", "n": n, "centre": [0.0, 0.0], "pas": 360.0 / n}
        objets.append(o)
        return doc, None, None
    if k == "trou" and nums:
        y, z = _apres(args, "y"), _apres(args, "z")
        pos = [(y or 0.0) * f, (z or 0.0) * f]
        dims = [x * f for x in _nombres([a for j, a in enumerate(args) if a not in ("y", "z") and (j == 0 or args[j - 1] not in ("y", "z"))])]
        forme = {"type": "rect", "b": dims[0], "h": dims[1]} if len(dims) >= 2 else {"type": "rond", "d": dims[0]} if dims else None
        if forme is None:
            return document, None, f"Commande non comprise : « {texte} »"
        objets.append({"id": i, "role": "trou", "forme": forme, "pos": pos})
        return doc, None, None
    if k == "coupe" and len(args) >= 2 and args[0] in ("y", "z") and _nombres(args[1:2]):
        v = _nombres(args[1:2])[0] * f
        horiz = args[0] == "z"
        objets.append({"id": i, "role": "coupe", "forme": {"type": "demi_plan", "point": [0.0, v] if horiz else [v, 0.0],
                                                          "angle": 0.0 if horiz else 90.0, "enleve": "gauche"}})
        return doc, None, None
    fam = _familles().get(re.sub(r"[^a-z0-9]", "", k))
    if fam and nums:
        nom, msg = _profil(fam, nums[0] / f)
        if nom is None:
            return document, None, msg
        objets.append({"id": i, "role": "plein", "forme": {"type": "profil", "famille": fam, "nom": nom}, "pos": [0.0, 0.0]})
        return doc, None, None
    return document, None, f"Commande non comprise : « {texte} »"


def _phrase(doc: Dict) -> str:
    """La phrase de la dernière opération du document, avec les cotes que le moteur nomme (sa position comprise)."""
    from rdm import section_cotes as SC
    from rdm import section_libre as SL
    try:
        r, m = SL.calculer_modele(doc)
        o = next(x for x in m.document["objets"] if x["id"] == doc["objets"][-1]["id"])
        return PH.texte(PH.phrase(o, m.document, SC.cotes(m), r.get("liens")))
    except (StopIteration, ValueError, KeyError, TypeError):
        return PH.texte(PH.phrase(doc["objets"][-1], doc))


def completer(texte: str, document: Optional[Dict] = None) -> List[Dict]:
    """La complétion : la commande et sa PHRASE entière (les mots du volet Opérations) — [{texte, phrase}]. Une
    commande commencée propose les modèles qui commencent ainsi ; une commande complète, sa phrase à elle."""
    from rdm import section_document as SD
    doc = document if isinstance(document, dict) and document.get("objets") is not None else SD.document_vide()
    t = str(texte or "").strip()
    out = []
    if len(t.split()) > 1:
        d2, _, msg = executer(doc, t)
        if msg is None and len(d2.get("objets") or ()) > len(doc.get("objets") or ()):
            out.append({"texte": t, "phrase": _phrase(d2)})
            return out
    tete = t.split()[0].lower() if t else ""
    for k, modele in PROPOSITIONS:
        if not tete or k.startswith(tete) or (tete and modele.startswith(tete)):
            base = doc if k != "entaille" or any(o["forme"].get("type") == "tube" for o in doc.get("objets") or ()) else \
                {"version": 2, "unite": doc.get("unite", "mm"), "objets": [{"id": 1, "role": "plein", "forme": {"type": "tube", "d": 1100.0, "t": 10.2}, "pos": [0.0, 0.0]}]}
            d2, _, msg = executer(base, modele)
            if msg is None and d2.get("objets"):
                out.append({"texte": modele, "phrase": _phrase(d2)})
    fam = _familles().get(re.sub(r"[^a-z0-9]", "", tete)) if tete else None
    if fam and not out:
        noms = [n for n, p in PR._catalogue().items() if p.get("famille") == fam][:COMPLETIONS_MAX]
        out = [{"texte": n.lower(), "phrase": n} for n in noms]
    return out[:COMPLETIONS_MAX]
