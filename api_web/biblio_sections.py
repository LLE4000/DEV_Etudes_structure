# -*- coding: utf-8 -*-
"""La rubrique « SECTIONS » de la bibliothèque « Autres » : l'ÉDITEUR de section quelconque (docs/site/
BIBLIOTHEQUE_AUTRES.md § 5 à 8 ; spec RS2 « crayon et cotes vivantes »). L'écran (js/sections_*.js) trace et touche ;
le moteur exact (rdm/section_*.py) calcule et nomme ; ce fichier LIT l'adresse, rend la COQUE de l'éditeur et la
RÉPONSE « editeur » (spec § 12.3), et applique les éditions que seul le moteur sait faire (« agir »).

L'ADRESSE porte le document v2 : ``d`` = le JSON compact du document, en base64url (une adresse se partage : on commence
au téléphone, on reprend au bureau). Une adresse VIDE ouvre une section vide (le choix de la première pièce est
ouvert). Une ANCIENNE adresse (paramètres plats n, k1, f1…) est relue par rdm/section_migration ; l'écart avec l'ancien
calcul est dit une fois (« Section relue : W droite 62,82 → 76,98 cm³ … »), puis l'adresse porte ``d``.

LA REQUÊTE (l'action « consulter » des bibliothèques, sans toucher au routeur) :
    {vue: "calculer", d, suite?: 1, apercu?: <d validé>, agir?: {type, …}, quoi?: "note_pdf", cadre?: [l, h, px]}
- ``suite`` : la coque n'est rendue qu'à la première réponse ; ``apercu`` : ``d`` est un BROUILLON, la réponse est
  provisoire et l'adresse garde le document validé ; ``cadre`` : la place du dessin à l'écran (px) et la taille du
  texte, pour que la scène place ses étiquettes sans chevauchement (rdm/section_scene) ;
- ``agir`` : exemple {cle}, vider, cote {cle, valeur}, choix {cle, groupe, valeur}, repeter {objet, mode}, detacher
  {objet}, tourner {objet, centre, angle}, miroir {objet}, supprimer {objet}, unite, rho {valeur}, commande {texte},
  completer {texte} ;
- ``quoi = note_pdf`` : la note (api_web/biblio_sections_note.fichier).

LA RÉPONSE : le contrat des bibliothèques (titre, tableau = la coque, params = {vue, d}, barre, bande et sources vides)
et ``editeur`` : {document, d, apercu, scene (SVG), vue {boite}, resultats (HTML), cotes, accroches, suggestions, liens,
signalements, note_possible, migration, objets, ouvrir, message[, fichier][, completions]}.

Rien n'est calculé ici (R3) : chaque nombre vient du moteur ; les mots de api_web/biblio_sections_phrases.py (R2).
"""
import base64
import binascii
import copy
import json
import math
import re
from html import escape
from typing import Dict, List, Optional, Sequence, Tuple

from rdm import section_cotes as SC
from rdm import section_document as SD
from rdm import section_exemples as EX
from rdm import section_libre as SL
from rdm import section_migration as SM
from rdm import section_profils as PR
from rdm import section_scene as SS
from rdm import section_suggestions as SG
from acier.profiles.designation import ecrite

from . import biblio_sections_commande as CMD
from . import biblio_sections_dessin as DS
from . import biblio_sections_phrases as PH
from . import biblio_sections_resultats as RS
from . import commun as C

TITRE = "Section quelconque"
# une ANCIENNE adresse (l'écran d'avant, paramètres plats : n, sel, g, k1, f1, p1, b1…) — rdm/section_migration la relit
ANCIENNES = re.compile(r"^(n|sel|g|(k|f|p|b|h|d|y|z|r|m|c|cc|v|pn)\d{1,2}|p[yz]\d{1,2}_\d{1,2})$")
D_MAX = 60000                      # caractères : une adresse plus longue est refusée (le menu ⋯ propose « Copier le document »)
CADRE_DEFAUT = (390.0, 627.0, 16.0)  # le dessin du téléphone (spec § 2.4) quand la requête ne dit pas le sien
FAMILLES = ("HEA", "HEB", "HEM", "IPE", "UPN", "UPE", "L", "CHS", "SHS", "RHS", "IPN", "HEAA", "HL", "HD", "HP",
            "IPE A", "IPE O", "LI", "CHS-F", "SHS-F", "RHS-F")
# les huit exemples (rdm/section_exemples) et leur nom au menu
EXEMPLES = (("hea_plat", "HEA 200 + plat"), ("demi_hea", "Demi-HEA"), ("caisson", "Caisson de plats"), ("prs", "PRS en I"),
            ("2upn", "2 UPN dos à dos"), ("plat_perce", "Plat percé"), ("chs_entaille", "CHS entaillé"), ("trois_membrures", "Trois membrures"))
UNITES_SUIVANTES = {"mm": "cm", "cm": "m", "m": "mm"}
# les grandeurs d'un écart de relecture, comme l'écran les nomme
NOMS_ECARTS = {"A": "A", "yG": "yG", "zG": "zG", "Iy": "Iy", "Iz": "Iz", "Iyz": "Iyz", "Wel_y_haut": "W haut",
               "Wel_y_bas": "W bas", "Wel_z_droite": "W droite", "Wel_z_gauche": "W gauche", "Wpl_y": "Wpl,y", "Wpl_z": "Wpl,z"}


def est_calcul(cle: str) -> bool:
    """Un paramètre de l'éditeur (``d``) ou d'une ancienne adresse : l'adresse ouvre la vue « Calculer »."""
    return cle == "d" or bool(ANCIENNES.match(str(cle)))


# ================================================================================================ l'adresse
def encoder(doc: Dict) -> str:
    """Le document en JSON compact, base64url sans « = » (l'adresse)."""
    return base64.urlsafe_b64encode(json.dumps(doc, separators=(",", ":"), ensure_ascii=False).encode("utf-8")).decode("ascii").rstrip("=")


def decoder(d: str) -> Dict:
    """Le document d'une adresse ; ValueError si ``d`` n'en est pas un."""
    s = str(d or "").strip()
    if len(s) > D_MAX:
        raise ValueError("adresse trop longue")
    try:
        doc = json.loads(base64.urlsafe_b64decode(s + "=" * (-len(s) % 4)).decode("utf-8"))
    except (binascii.Error, UnicodeDecodeError, json.JSONDecodeError) as e:
        raise ValueError("document illisible") from e
    if not isinstance(doc, dict):
        raise ValueError("document illisible")
    return doc


def _decimales(x: Dict) -> int:
    return int(x.get("decimales") if x.get("decimales") is not None else 2)


def _message_migration(e: Dict) -> Optional[str]:
    """La ligne brève d'une ancienne adresse relue : les écarts qui se VOIENT — significatifs (au-delà des seuils du
    moteur), puis tout nombre affiché qui change à ses décimales (cahier § 6 : « signale tout écart » ; HEA 200 + plat :
    I_y 5 502,47 → 5 502,24, −4,3·10⁻⁵) —, deux au plus, et leur cause."""
    vus = [x for x in e.get("ecarts") or () if x.get("significatif")
           or PH.nombre(x["ancien"], _decimales(x)) != PH.nombre(x["nouveau"], _decimales(x))]
    if not vus:
        return None
    vus.sort(key=lambda x: not x.get("significatif"))          # (tri stable : l'ordre du moteur, A, G, I, W, Wpl)
    morceaux = []
    for x in vus[:2]:
        nd = _decimales(x)
        u = x.get("unite") or ""
        morceaux.append(f"{NOMS_ECARTS.get(x['grandeur'], x.get('nom') or x['grandeur'])} {PH.nombre(x['ancien'], nd)} → "
                        f"{PH.nombre(x['nouveau'], nd)}{(' ' + u) if u else ''}")
    causes = "; ".join(c["texte"] for c in e.get("causes") or () if c.get("texte"))
    return "Section relue : " + " · ".join(morceaux) + (f" — {causes}" if causes else "")


def lire(params: Optional[Dict]) -> Tuple[Dict, Optional[str], Optional[str]]:
    """(document, ligne de migration, message) de l'adresse : ``d`` ; sinon une ancienne adresse (relue, l'écart dit) ;
    sinon une section VIDE."""
    p = params if isinstance(params, dict) else {}
    if p.get("d") not in (None, ""):
        try:
            return decoder(p["d"]), None, None
        except ValueError as e:
            return SD.document_vide(), None, f"Adresse illisible ({e}) : section vide."
    anciens = {k: v for k, v in p.items() if ANCIENNES.match(str(k))}
    if anciens.get("n") not in (None, "") or any(str(k).startswith("k") for k in anciens):
        try:
            e = SM.ecarts(anciens)
        except Exception as x:                        # (une adresse que l'ancien écran lui-même refusait)
            return SD.document_vide(), None, f"Ancienne adresse illisible ({x}) : section vide."
        return e["document"], _message_migration(e), None
    return SD.document_vide(), None, None


# ================================================================================================ le calcul (une fois)
def _cadre(p) -> Tuple[float, float, float]:
    try:
        l, h, px = (float(x) for x in p[:3])
        if 120.0 <= l <= 4000.0 and 120.0 <= h <= 4000.0 and 8.0 <= px <= 24.0:
            return l, h, px
    except (TypeError, ValueError):
        pass
    return CADRE_DEFAUT


def preparer(document: Dict, cadre: Sequence[float] = CADRE_DEFAUT) -> Dict:
    """Le calcul du document et tout ce que l'éditeur en montre : le résultat (moteur exact), le document normalisé,
    les cotes et accroches nommées, la proposition, les phrases, les nombres formatés, la scène placée pour ce cadre."""
    r, m = SL.calculer_modele(document)
    doc = m.document
    cotes = SC.cotes(m)
    textes = PH.textes_scene(doc, r, cotes)
    l, h, px = _cadre(cadre)
    sc = SS.scene(m, r, cotes, textes=textes, cadre=(l, h), px=px)
    return {"document": doc, "resultat": r, "modele": m, "cotes": cotes, "textes": textes, "scene": sc,
            "lignes": PH.lignes(doc, r, cotes), "valeurs": PH.resultats(r)}


def _convertir(c: Dict, f: float, unite: str) -> Dict:
    """Une cote du moteur (mm) dans l'unité de l'affichage : sa valeur, sa saisie, ses bornes, l'aperçu par unité."""
    longueur = c.get("unite") == "mm"
    k = f if longueur else 1.0

    def u(x):
        return None if x is None else (x / k if isinstance(x, (int, float)) and not isinstance(x, bool) else x)
    valeur = c.get("valeur")
    if isinstance(valeur, (int, float)) and not isinstance(valeur, bool):
        saisie = (PH.longueur(valeur, unite) if longueur else (str(int(valeur)) if c.get("entier") else C.nb(float(valeur), 3)))
        saisie = saisie.replace(PH.FINE, "").replace(" ", "").replace(PH.MOINS, "-")
    else:
        saisie = str(valeur or "")
    return {"valeur": u(valeur), "saisie": saisie, "unite": unite if longueur else (c.get("unite") or ""), "min": u(c.get("min")),
            "max": u(c.get("max")), "apercu": {"deplacer": [dict(x, vecteur=[x["vecteur"][0] * k, x["vecteur"][1] * k]) for x in c.get("deplace") or ()]}}


def _cotes(prep: Dict) -> List[Dict]:
    doc = prep["document"]
    unite = doc.get("unite", "mm")
    f = PH.UNITES.get(unite, PH.UNITES["mm"])[0]
    ancres = DS.ancres(prep["scene"])
    out = []
    for c in prep["cotes"]:
        ancre = ancres.get(c["cle"]) or (list(c["centre"]) if c.get("centre") is not None else (list(c["points"][0]) if c.get("points") else [0.0, 0.0]))
        x = {"cle": c["cle"], "objet": c["objet"], "copie": c.get("copie", 0), "sorte": c["sorte"], "texte": PH.texte_cote(c, doc),
             "ancre": ancre, "titre": PH.titre_cote(c, doc), "repos": bool(c.get("repos")), "suivante": c.get("suivante"),
             "choix": PH.options(c), "borne": PH.borne(c, doc), "cache": bool(c.get("cache")), "entier": bool(c.get("entier")),
             "editable": c.get("editable", True)}
        if c["sorte"] == "rayon_arete":                   # (la poignée de cintrage et l'arête, en mm : l'aperçu du glisser)
            x["arc"] = {"a": c["points"][1], "b": c["points"][2], "milieu": c["poignee"], "arete": c["arete"]}
        x.update(_convertir(c, f, unite))
        out.append(x)
    return out


def _accroches(prep: Dict) -> Dict:
    a = SC.accroches(prep["modele"], prep["resultat"])
    for x in a.get("points") or ():
        x["nom"] = PH.nom_accroche(x)
    for x in a.get("droites") or ():
        x["nom"] = PH.nom_accroche(x)
    return {"points": a.get("points") or [], "droites": a.get("droites") or []}


def _suggestions(prep: Dict) -> List[Dict]:
    out = []
    for s in SG.suggestions(prep["modele"], prep["resultat"]):
        x = dict(s, texte="autour du centre" if s["type"] == "polaire" else PH.proposition(s), tour=360.0)
        if s["type"] == "polaire":
            # (le fantôme tourne autour du centre DANS LA SECTION ; le document écrit celui du repère du tube)
            x["centre"] = s.get("centre_section") or s.get("centre")
        out.append(x)
    return out


def _signalements(prep: Dict) -> List[Dict]:
    doc = prep["document"]
    out = []
    for s in prep["resultat"].get("signalements") or ():
        info = s.get("niveau") == "information"
        out.append({"code": s.get("code"), "niveau": s.get("niveau"), "message": PH.message(s, doc), "objet": s.get("objet"),
                    "copie": s.get("copie"), "zone": None if info else s.get("zone")})
    return out


def _objets(prep: Dict) -> List[Dict]:
    doc = prep["document"]
    desig = {c["objet"]: PH.texte_cote(c, doc) for c in prep["cotes"] if c["sorte"] == "designation"}
    return [{"objet": o["id"], "nom": PH.nom_objet(o), "designation": desig.get(o["id"]) or PH.texte(PH.phrase(o, doc)), "role": o["role"],
             "forme": o["forme"].get("type"), "repete": bool(o.get("repeter")), "lie": bool(o.get("lien")), "numero": PH.numero(o["id"])}
            for o in doc.get("objets") or ()]


def _boite(prep: Dict) -> List[float]:
    """La vue entière : la matière (ou les pièces), les outils fermés et les étiquettes posées au repos — pas celles des
    axes, qui se posent au bord de la vue (l'éditeur ajoute sa marge)."""
    sc, r = prep["scene"], prep["resultat"]
    if not prep["document"].get("objets"):
        return [-100.0, 100.0, -100.0, 100.0]
    boites = [r["boite"]] if r.get("ok") else []
    boites += [list(e["boite"]) for e in sc.get("etiquettes") or () if e.get("place") and e.get("groupe") == "repos"
               and not str(e["cle"]).startswith("axe:") and e["cle"] != "O"]
    if not boites:
        return [round(x, 4) for x in sc.get("boite") or (-100.0, 100.0, -100.0, 100.0)]
    return [round(min(b[0] for b in boites), 4), round(max(b[1] for b in boites), 4), round(min(b[2] for b in boites), 4),
            round(max(b[3] for b in boites), 4)]


def editeur(prep: Dict, apercu: bool = False) -> Dict:
    """La réponse « editeur » d'un document calculé."""
    doc, r = prep["document"], prep["resultat"]
    return {"document": doc, "d": encoder(doc), "apercu": bool(apercu), "scene": DS.peindre(prep["scene"], r, prep["textes"]),
            "vue": {"boite": _boite(prep)}, "resultats": RS.html(prep), "cotes": _cotes(prep), "accroches": _accroches(prep),
            "suggestions": [] if apercu else _suggestions(prep), "liens": r.get("liens") or [], "signalements": _signalements(prep),
            "note_possible": bool(r.get("ok") and r.get("note_possible")), "migration": None, "objets": _objets(prep),
            "ouvrir": None, "message": None}


# ================================================================================================ agir
def _objet(doc: Dict, ident) -> Optional[Dict]:
    try:
        i = int(ident)
    except (TypeError, ValueError):
        return None
    return next((o for o in doc.get("objets") or () if o["id"] == i), None)


def _valeur(v) -> float:
    x = C.lire_nombre(str(v).replace(PH.MOINS, "-") if isinstance(v, str) else v)
    if x is None or not math.isfinite(x):
        raise ValueError(f"« {str(v)[:20]} » n'est pas un nombre")
    return x


def _demi_largeur(doc: Dict, o: Dict) -> float:
    """La demi-largeur d'une pièce (selon y) : son Ø ou sa largeur, sinon la boîte de son contour placé (moteur)."""
    f = o["forme"]
    for k in ("d", "b"):
        if isinstance(f.get(k), (int, float)):
            return float(f[k]) / 2.0
    try:
        from rdm import geometrie_plane as GP
        _, m = SL.calculer_modele(doc)
        i = next(x for x in m.instances if x["objet"] == o["id"] and x["copie"] == 0 and x["contours"])
        y0, y1, _, _ = GP.boite([e for c in i["contours"] for e in c])
        return (y1 - y0) / 2.0
    except (StopIteration, ValueError, KeyError):
        return 50.0


def agir(doc: Dict, a: Dict) -> Tuple[Dict, Optional[str], Optional[str]]:
    """(document, cote à ouvrir ensuite, message) après l'action ``a`` (les éditions que seul le moteur sait faire ;
    les autres — poser, déplacer, copier, tracer une coupe, une entaille, un trou — partent par ``d``)."""
    t = a.get("type")
    if t == "exemple":
        if a.get("cle") not in EX.CLES:
            return doc, None, "Exemple inconnu."
        return EX.exemple(a["cle"]), None, None
    if t == "vider":
        return dict(SD.document_vide(), unite=doc.get("unite", "mm"), rho=doc.get("rho", SD.RHO_DEFAUT)), None, None
    if t == "unite":
        return dict(doc, unite=UNITES_SUIVANTES.get(doc.get("unite", "mm"), "mm")), None, None
    if t == "rho":
        v = _valeur(a.get("valeur"))
        if v <= 0.0:
            return doc, None, "ρ > 0"
        return dict(doc, rho=v), None, None
    if t == "commande":
        return CMD.executer(doc, a.get("texte", ""))
    if t == "cote":
        cle = str(a.get("cle") or "")
        v = _valeur(a.get("valeur"))
        f = PH.UNITES.get(doc.get("unite", "mm"), PH.UNITES["mm"])[0]
        if f != 1.0:
            _, m = SL.calculer_modele(doc)
            c = next((x for x in SC.cotes(m) if x["cle"] == cle), None)
            if c is not None and c.get("unite") == "mm":
                v *= f
        return SC.regler(doc, cle, v), None, None
    if t == "choix":
        return SC.choisir(doc, str(a.get("cle") or ""), str(a.get("groupe") or ""), a.get("valeur")), None, None
    o = _objet(doc, a.get("objet"))
    if o is None:
        return doc, None, "Objet introuvable."
    i = o["id"]
    if t == "repeter":
        return _repeter(doc, o, a.get("mode"))
    if t == "detacher":
        return SD.detacher(doc, i), None, None
    if t == "cintrer":
        return SC.cintrer(doc, i, int(_valeur(a.get("arete"))), [_valeur(x) for x in (a.get("point") or [])[:2]],
                          _valeur(a.get("tolerance", 0))), None, None
    if t == "tourner":
        c = a.get("centre") or list(SD.centre(doc, i))
        return SD.tourner_autour(doc, i, [_valeur(c[0]), _valeur(c[1])], _valeur(a.get("angle", 0))), None, None
    if t == "miroir":
        return SD.retourner_autour(doc, i, list(SD.centre(doc, i)), 90.0), None, None
    if t == "supprimer":
        doc = copy.deepcopy(doc)
        partis = {i} | {x["id"] for x in doc["objets"] if x["forme"].get("type") == "entaille" and x["forme"].get("hote") == i}
        doc["objets"] = [x for x in doc["objets"] if x["id"] not in partis]
        for x in doc["objets"]:
            if isinstance(x.get("cibles"), list):
                x["cibles"] = [k for k in x["cibles"] if k not in partis]
            li = x.get("lien")
            if isinstance(li, dict) and any(isinstance(li.get(k), list) and li[k] and li[k][0] in partis for k in ("a", "b")):
                x.pop("lien")                          # (la pièce garde sa place : le document la porte déjà)
        return doc, None, None
    return doc, None, f"Action inconnue : {t}"


def _repeter(doc: Dict, o: Dict, mode) -> Tuple[Dict, Optional[str], Optional[str]]:
    """Répéter › Symétrique, Autour d'un centre, En ligne : le motif est écrit ; sa cote s'ouvre aussitôt."""
    doc = copy.deepcopy(doc)
    o = _objet(doc, o["id"])
    i = o["id"]
    if mode == "miroir":
        pos = list(o.get("pos") or [0.0, 0.0])
        if abs(float(pos[0])) < 1e-9:
            # une pièce posée SUR l'axe : la paire naît à cheval sur l'axe, l'entraxe s'ouvre (spec § 6.4.4)
            pos[0] = -2.0 * _demi_largeur(doc, o)
        o["pos"] = pos
        o["repeter"] = {"type": "miroir", "axe": {"point": [0.0, 0.0], "angle": 90.0}}
        return doc, f"{i}:entraxe", None
    if mode == "polaire":
        # autour de l'origine de la section ; une entaille : autour du centre de son tube (son repère, rdm/section_document)
        o["repeter"] = {"type": "polaire", "n": 3, "centre": [0.0, 0.0], "pas": 120.0}
        return doc, f"{i}:n", None
    if mode == "lineaire":
        w = 2.0 * _demi_largeur(doc, o)
        o["repeter"] = {"type": "lineaire", "n": 2, "pas": [round(1.5 * w, 3), 0.0]}
        return doc, f"{i}:n", None
    return doc, None, "Répétition inconnue."


# ================================================================================================ la coque
ICONES = {
    "ajouter": '<path d="M12 5v14M5 12h14"/>',
    "couper": '<path d="M4 19 20 5" class="sq-i-rouge"/><circle cx="6.5" cy="6.5" r="2.4"/><circle cx="6.5" cy="17.5" r="2.4"/><path d="M8.5 8 13 12M8.5 16l2.2-1.9"/>',
    "enlever": '<circle cx="12" cy="12" r="7.5"/><path d="M8.5 12h7"/>',
    "repeter": '<path d="M18.5 9A7.2 7.2 0 1 0 19 14.5"/><path d="M19.2 4.6v4.9h-4.9"/>',
    "annuler": '<path d="M9 6 5 10l4 4"/><path d="M5.5 10H14a4.5 4.5 0 0 1 0 9h-3"/>',
    "retablir": '<path d="M15 6l4 4-4 4"/><path d="M18.5 10H10a4.5 4.5 0 0 0 0 9h3"/>',
    "vue": '<path d="M4.5 9V4.5H9M19.5 9V4.5H15M4.5 15v4.5H9M19.5 15v4.5H15"/>',
    "menu": '<circle cx="5.5" cy="12" r="1.6"/><circle cx="12" cy="12" r="1.6"/><circle cx="18.5" cy="12" r="1.6"/>',
    "retour": '<path d="M14.5 5.5 8 12l6.5 6.5"/>',
}


def _icone(k: str) -> str:
    return f'<svg class="sq-i" viewBox="0 0 24 24" aria-hidden="true" focusable="false">{ICONES[k]}</svg>'


def coque(doc: Dict) -> str:
    """La coque de l'éditeur (spec § 3, § 14) : en-tête, barre des quatre verbes et des trois commandes, la zone du
    dessin (le SVG vide, le calque des pastilles, le choix de forme, les bulles, la loupe, l'invite, la ligne de
    commande), la saisie, les résultats. L'éditeur pose ensuite la scène et les résultats de chaque réponse."""
    vide = not doc.get("objets")
    barre = "".join(f'<button type="button" class="sq-b" data-sq-outil="{k}" aria-pressed="false">{_icone(k)}<span>{l}</span></button>'
                    for k, l in (("ajouter", "Ajouter"), ("couper", "Couper"), ("enlever", "Enlever"), ("repeter", "Répéter")))
    barre += '<i class="sq-sep" aria-hidden="true"></i>'
    barre += "".join(f'<button type="button" class="sq-b" data-sq-act="{k}" aria-disabled="true">{_icone(k)}<span>{l}</span></button>'
                     for k, l in (("annuler", "Annuler"), ("retablir", "Rétablir"), ("vue", "Vue entière")))
    formes = "".join(f'<button type="button" class="sq-forme" data-sq-forme="{k}">{l}</button>'
                     for k, l in (("profil", "Profilé"), ("tube", "Tube"), ("plat", "Plat"), ("rond", "Rond"), ("contour", "Contour")))
    cat = PR._catalogue()
    familles, tailles = [], []
    for fam in FAMILLES:
        noms = [n for n, p in cat.items() if p.get("famille") == fam]
        if not noms:
            continue
        familles.append(f'<button type="button" class="sq-puce" data-sq-famille="{escape(fam)}">{escape(fam)}</button>')
        # (lot DH, étape 4, P11, K4.7) le bouton écrit la TAILLE à la française (« 114,3×6,3 » : la désignation écrite,
        # ``designation.ecrite``, sans sa famille) ; ``data-sq-profil`` garde la clé du catalogue
        btn = "".join(f'<button type="button" class="sq-puce" data-sq-profil="{escape(n)}">{escape(ecrite(n)[len(fam):].strip())}</button>' for n in noms)
        tailles.append(f'<div class="sq-tailles" data-sq-tailles="{escape(fam)}" hidden>{btn}</div>')
    exemples = "".join(f'<button type="button" class="sq-mi" data-sq-exemple="{k}">{l}</button>' for k, l in EXEMPLES)
    unite = doc.get("unite", "mm")
    rho = PH.nombre(float(doc.get("rho") or SD.RHO_DEFAUT), 0)
    return f'''<div class="sq" data-sq-editeur data-sq-etat="{"vide" if vide else "repos"}" data-sq-outil="aucun">
<header class="sq-entete" data-sq-entete>
 <a class="sq-retour" href="bibliotheque-autres" data-sq-act="retour" aria-label="Retour à la Bibliothèque Autres">{_icone("retour")}</a>
 <nav class="sq-fil" aria-label="Fil d'Ariane"><span>Bibliothèque</span><i>›</i><span>Autres</span><i>›</i><b>{TITRE}</b></nav>
 <b class="sq-titre">Section</b>
 <span class="sq-esp"></span>
 <button type="button" class="sq-hb sq-hb-ex" data-sq-act="exemples">Exemples</button>
 <button type="button" class="sq-hb sq-hb-pdf" data-sq-act="note_pdf" aria-disabled="{"true" if vide else "false"}">Note PDF</button>
 <button type="button" class="sq-hb sq-hb-menu" data-sq-act="menu" aria-haspopup="true" aria-expanded="false" aria-label="Plus">{_icone("menu")}</button>
 <div class="sq-menu" data-sq-menu hidden role="menu">
  <div class="sq-menu-t">Exemples</div>{exemples}
  <div class="sq-menu-t">Section</div>
  <button type="button" class="sq-mi" data-sq-act="unite">Unité · {unite}</button>
  <button type="button" class="sq-mi" data-sq-act="rho">ρ · {rho} kg/m³</button>
  <a class="sq-mi" href="bibliotheque-autres?rubrique=sections&amp;vue=formulaire&amp;fiche=formules" data-sq-act="formules">Formules de section</a>
  <button type="button" class="sq-mi" data-sq-act="copier_document">Copier le document</button>
  <button type="button" class="sq-mi sq-mi-rouge" data-sq-act="vider">Vider la section</button>
 </div>
</header>
<nav class="sq-barre" data-sq-barre aria-label="Outils">{barre}</nav>
<div class="sq-centre">
 <div class="sq-zone" data-sq-zone>
  <svg class="sq-svg" data-sq-dessin data-sq-vue='{{"boite":[-100,100,-100,100]}}' viewBox="-100 -100 200 200" preserveAspectRatio="none" tabindex="0" aria-label="Dessin de la section"><defs><pattern id="sq-hachures" patternUnits="userSpaceOnUse" width="8" height="8" patternTransform="rotate(45)"><line class="sq-hach" x1="0" y1="0" x2="0" y2="8"/></pattern></defs><g data-sq-scene></g><g data-sq-apercu></g></svg>
  <div class="sq-pastilles" data-sq-pastilles></div>
  <div id="sq-formes" class="sq-formes" hidden><div class="sq-formes-l">{formes}<button type="button" class="sq-forme sq-forme-ex" data-sq-act="exemples">Exemples</button></div>
   <div class="sq-familles" data-sq-familles hidden>{"".join(familles)}</div>{"".join(tailles)}</div>
  <div id="sq-minibarre" class="sq-minibarre" hidden role="toolbar" aria-label="Actions de la sélection"></div>
  <div id="sq-suggestion" class="sq-suggestion" hidden role="group" aria-label="Proposition"></div>
  <div id="sq-lequel" class="sq-lequel" hidden role="group" aria-label="Lequel ?"></div>
  <div id="sq-sommets" class="sq-sommets" hidden role="group" aria-label="Sommets du contour"></div>
  <div id="sq-loupe" class="sq-loupe" hidden aria-hidden="true"><svg class="sq-svg" preserveAspectRatio="xMidYMid slice"></svg><span class="sq-loupe-n"></span></div>
  <div id="sq-invite" class="sq-invite" hidden role="status"></div>
  <div id="sq-commande" class="sq-commande" hidden><input type="text" autocomplete="off" spellcheck="false" aria-label="Commande" placeholder=""><ul data-sq-completion role="listbox"></ul></div>
 </div>
 <div id="sq-saisie" class="sq-saisie" hidden></div>
</div>
<aside id="sq-resultats" class="sq-res" aria-label="Résultats"></aside>
</div>'''


# ================================================================================================ la réponse
def rendre(params: Optional[Dict], hote: str = "page") -> Dict:
    """La réponse de la vue « Calculer » : la coque (première réponse) et ``editeur``."""
    p = params if isinstance(params, dict) else {}
    doc, migration, message = lire(p)
    out = {"titre": TITRE, "barre": "", "bande": "", "sources": "", "pourquoi": "", "message": None}
    a = p.get("agir") if isinstance(p.get("agir"), dict) else None
    ouvrir = None
    if a and a.get("type") == "completer":
        out.update({"tableau": "", "params": {"vue": "calculer", "d": p.get("d") or ""},
                    "editeur": {"completions": CMD.completer(a.get("texte", ""), doc), "seul": "completions"}})
        return out
    if a:
        try:
            doc, ouvrir, message = agir(doc, a)
        except (ValueError, KeyError, TypeError) as e:
            message = f"Refusé : {e}"
    prep = preparer(doc, p.get("cadre") or CADRE_DEFAUT)
    apercu = p.get("apercu") not in (None, "")
    ed = editeur(prep, apercu)
    ed.update({"migration": migration, "ouvrir": ouvrir, "message": message})
    if p.get("quoi") == "note_pdf" and not apercu:
        from . import biblio_sections_note as NOTE
        try:
            ed["fichier"] = NOTE.fichier(prep["document"])
        except ValueError as e:
            ed["fichier"], ed["message"] = None, str(e)
    out.update({"tableau": "" if p.get("suite") else coque(prep["document"]),
                "params": {"vue": "calculer", "d": str(p["apercu"]) if apercu else ed["d"]}, "editeur": ed})
    if not prep["document"].get("objets") and not apercu:
        out["params"]["d"] = ""
    return out
