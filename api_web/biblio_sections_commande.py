# -*- coding: utf-8 -*-
"""LA LIGNE DE COMMANDE de « Section quelconque » (spec § 9.3) : au PC, une lettre tapée, le dessin ayant le focus,
ouvre un champ ; Entrée exécute, Échap ferme ; rien n'est affiché au repos. Une commande est une PHRASE D'OPÉRATION
écrite en court, et la complétion propose la phrase entière, avec les mots du volet Opérations
(api_web/biblio_sections_phrases.phrase : R2).

    tube 1100 10,2        Tube Ø 1 100 × 10,2              hea 200 (toute famille du catalogue)   HEA 200
    plat 220 12 z 101     Plat 220 × 12 à z = 101          rond 30                                Rond Ø 30
    entaille 150 x3       Entaille 150 arc ext. à 90° · ×3 autour du centre (sur le dernier tube posé)
    trou 22 20 y 89       Trou 22 × 20 à y = 89            trou 30                                Trou Ø 30
    coupe z 50            Coupe horizontale à z = 50 (le haut est enlevé ; ⇄ l'inverse)

« y … » et « z … » donnent la position de toute pièce et d'un trou. C'est une FAÇON DE SAISIR, pas une fonction : tout ce qu'elle
fait se fait aussi aux gestes, aux trois formats (R1). Les longueurs sont dans l'unité de l'affichage (le document parle en mm).

La commande se lit MOT À MOT : un mot de trop, une cote qui manque, un « y » ou un « z » sans son nombre — elle est dite « non
comprise », et le document ne change pas. (24/12/2026) Avant, les mots non lus étaient jetés : « plat 220 12 z 101 » posait le plat
à z = 0, « plat 220 z 101 » un plat 220 × 101, sans un mot.

    executer(document, texte) -> (document, ouvrir, message)
    completer(texte, document) -> [{texte, phrase}]
"""
import copy
import re
from typing import Dict, List, Optional, Tuple

from acier.profiles.designation import ecrite
from rdm import section_profils as PR

from . import biblio_sections_phrases as PH
from . import commun as C

PROPOSITIONS = (("tube", "tube 1100 10,2"), ("hea", "hea 200"), ("plat", "plat 220 12"), ("rond", "rond 30"),
                ("entaille", "entaille 150 x3"), ("trou", "trou 22 20 y 89"), ("coupe", "coupe z 50"))
COMPLETIONS_MAX = 6
# les pièces et le trou : combien de cotes, et la forme
FORMES = {("tube", 2): lambda d, t: {"type": "tube", "d": d, "t": t}, ("plat", 2): lambda b, h: {"type": "plat", "b": b, "h": h},
          ("rond", 1): lambda d: {"type": "rond", "d": d}, ("trou", 1): lambda d: {"type": "rond", "d": d},
          ("trou", 2): lambda b, h: {"type": "rect", "b": b, "h": h}}
FOIS_MAX = 360


def _familles() -> Dict[str, str]:
    """{famille en minuscules sans espace : famille du catalogue} — « hea », « ipea » (IPE A), « chsf » (CHS-F)."""
    out = {}
    for p in PR._catalogue().values():
        f = p.get("famille")
        if f:
            out[re.sub(r"[^a-z0-9]", "", f.lower())] = f
    return out


def _positions(mots: List[str]) -> Optional[Tuple[List[str], Dict[str, float]]]:
    """(les autres mots dans l'ordre, {« y » : nombre, « z » : nombre}) ; None si un « y » ou un « z » n'a pas son nombre, ou
    s'il vient deux fois. Un nombre se lit comme dans les champs du site (``commun.lire_nombre`` : ni « 1_0 », ni « inf »)."""
    autres: List[str] = []
    ou: Dict[str, float] = {}
    reste = iter(mots)
    for m in reste:
        if m not in ("y", "z"):
            autres.append(m)
            continue
        v = C.lire_nombre(next(reste, None))
        if v is None or m in ou:
            return None
        ou[m] = v
    return autres, ou


def _nouvel_id(doc: Dict) -> int:
    return max([o["id"] for o in doc.get("objets") or ()] + [0]) + 1


def _sans_blanc(t: str) -> str:
    return re.sub(r"\s", "", t.lower().replace(",", ".").replace("×", "x"))


def _profil(famille: str, nom_tape: str, taille: List[str]) -> Tuple[Optional[str], Optional[str]]:
    """(nom du profilé, message) : le nom du catalogue tel qu'il est tapé (« hl 1000 a »), ou sa taille dans la famille nommée
    (« hea 200 », « li 150x90x10 ») ; sinon, pour une taille d'un seul nombre, la plus proche est proposée. (None, None) : ni
    l'un, ni l'autre."""
    noms = [n for n, p in PR._catalogue().items() if p.get("famille") == famille]
    court = lambda n: n[len(famille):] if n.startswith(famille + " ") else n.split(" ", 1)[-1].replace(" (froid)", "")   # noqa: E731
    x = C.lire_nombre(taille[0]) if len(taille) == 1 else None
    t = _sans_blanc(PH.longueur(x) if x is not None else "".join(taille))
    nom = next((n for n in PR._catalogue() if _sans_blanc(n) == _sans_blanc(nom_tape)), None) or next((n for n in noms if _sans_blanc(court(n)) == t), None)
    if nom is not None or x is None or not noms:
        return nom, None
    proche = min(noms, key=lambda n: abs(float(re.search(r"\d+(?:\.\d+)?", court(n)).group(0)) - x))
    ecrit = PH.longueur(x).replace(PH.FINE, "").replace(" ", "")                    # (une désignation : « HL 1000 », sans blanc de milliers)
    return None, f"« {famille} {ecrit} » n'est pas au catalogue : {ecrite(proche)} ?"


def executer(document: Dict, texte: str) -> Tuple[Dict, Optional[str], Optional[str]]:
    """Le document après la commande, la cote à ouvrir ensuite (ou None) et un message : la commande se lit mot à mot, et le
    moindre mot qui n'est pas compris la fait refuser (le document rendu est alors celui qui est venu)."""
    doc = copy.deepcopy(document)
    mots = str(texte or "").strip().lower().replace(PH.MOINS, "-").split()
    if not mots:
        return doc, None, None
    non = (document, None, f"Commande non comprise : « {texte} »")
    lu = _positions(mots[1:])
    if lu is None:
        return non
    k, (args, ou) = mots[0], lu
    f = PH.UNITES.get(doc.get("unite", "mm"), PH.UNITES["mm"])[0]
    pos = [ou.get("y", 0.0) * f, ou.get("z", 0.0) * f]
    i = _nouvel_id(doc)
    objets = doc.setdefault("objets", [])
    nums = [C.lire_nombre(a) for a in args]
    forme = FORMES.get((k, len(args)))
    if forme and None not in nums:
        objets.append({"id": i, "role": "trou" if k == "trou" else "plein", "forme": forme(*[x * f for x in nums]), "pos": pos})
        return doc, None, None
    if k == "entaille" and len(args) in (1, 2) and nums[0] is not None and not ou:
        n = None
        if len(args) == 2:
            fois = re.fullmatch(r"[x×](\d{1,3})", args[1])
            n = int(fois.group(1)) if fois else 0
            if not 2 <= n <= FOIS_MAX:
                return non
        h = next((o for o in reversed(objets) if o["role"] == "plein" and (o["forme"].get("type") == "tube" or (
            o["forme"].get("type") == "profil" and str(o["forme"].get("famille", "")).startswith("CHS")))), None)
        if h is None:
            return document, None, "Entaille : il faut d'abord un tube."
        o = {"id": i, "role": "trou", "forme": {"type": "entaille", "hote": h["id"], "angle": 90.0, "largeur": nums[0] * f, "mesure": "arc",
                                                 "rayon": "ext", "flancs": "radiaux"}, "cibles": [h["id"]]}
        if n is not None:
            o["repeter"] = {"type": "polaire", "n": n, "centre": [0.0, 0.0], "pas": 360.0 / n}
        objets.append(o)
        return doc, None, None
    if k == "coupe" and not args and len(ou) == 1:
        horiz = "z" in ou
        objets.append({"id": i, "role": "coupe", "forme": {"type": "demi_plan", "point": pos, "angle": 0.0 if horiz else 90.0, "enleve": "gauche"}})
        return doc, None, None
    fam = _familles().get(re.sub(r"[^a-z0-9]", "", k))
    if fam and args:
        nom, msg = _profil(fam, k + "".join(args), args)
        if nom is None:
            return (document, None, msg) if msg else non
        objets.append({"id": i, "role": "plein", "forme": {"type": "profil", "famille": PR._catalogue()[nom]["famille"], "nom": nom}, "pos": pos})
        return doc, None, None
    return non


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
