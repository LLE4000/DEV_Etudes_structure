# -*- coding: utf-8 -*-
"""Le REJEU par le routeur, comme l'écran (lot DH, gardes G2) : les cas de tests/reference_refonte/cas.py des 20 modules,
le carnet d'essai joint (tests/carnets_essai.traiter : le Prix des grues n'a de champs qu'avec son carnet), les jours de
l'écran figés comme dans tests/test_reference_refonte.py ; et la LECTURE de ce que l'œil voit :
- le texte VISIBLE de chaque fragment HTML (style, script, option, textarea et <title> ôtés ; une balise sépare deux mots) ;
- les attributs que l'œil lit : la VALEUR et le TEXTE INDICATIF des champs (value, placeholder), les infobulles (title,
  aria-label, alt) et le <title> des dessins ;
- les textes simples de la réponse (message, erreur) ;
- la note PDF, ligne à ligne (pymupdf).
"""
import base64
import copy
import datetime as _dt
import html
import importlib.util
import json
import os
import re
import sys

RACINE = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
for _p in (RACINE, os.path.join(RACINE, "tests")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import carnets_essai as CE  # noqa: E402
from api_web import age as AGE  # noqa: E402
from api_web import prix_grues as PGR  # noqa: E402

# les jours de l'écran, figés (comme tests/test_reference_refonte.py) : un rejeu ne dépend pas de la date
PGR.AUJOURDHUI = _dt.date(2026, 11, 14)
AGE.aujourdhui = lambda: _dt.date(2026, 11, 7)
AGE.maintenant = lambda: "2026-11-07T08:30"

INFOS = {"nom": "Essai", "chantier": "Essai", "indice": "A"}


def cas_reference() -> dict:
    spec = importlib.util.spec_from_file_location("reference_refonte_cas_g2", os.path.join(RACINE, "tests", "reference_refonte", "cas.py"))
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def notes_pdf() -> tuple:
    sys.path.insert(0, os.path.join(RACINE, "site", "web"))
    import constantes_site as CST  # noqa: E402
    return tuple(CST.NOTE_PDF)


def req(cle, q: dict) -> dict:
    """Une requête du routeur, comme l'écran (le carnet d'essai joint pour un module à carnet)."""
    return json.loads(CE.traiter(json.dumps(dict(q, module=cle) if cle else q)))


def rejouer(cle: str, pas: list):
    """Rejoue les requêtes d'un cas : (état final, réponse finale, [réponses de chaque pas]). Une requête sans « etat »
    reprend l'état rendu par la précédente."""
    etat, rep, reps = None, None, []
    for q in pas:
        q = copy.deepcopy(q)
        if "etat" not in q and q.get("action") != "nouveau" and etat is not None:
            q["etat"] = etat
        rep = req(cle, q)
        reps.append(rep)
        if not rep.get("ok"):
            break
        etat = rep.get("etat", etat)
    return etat, rep, reps


# ====================================================================== ce que l'œil lit
_ENLEVER = re.compile(r"<(style|script|option|textarea|title)\b[^>]*>.*?</\1\s*>", re.S | re.I)
_TITRES_SVG = re.compile(r"<title\b[^>]*>(.*?)</title\s*>", re.S | re.I)
_ATTR = re.compile(r"""\b(title|placeholder|value|aria-label|alt)\s*=\s*"([^"]*)\"""")
_INPUT = re.compile(r"<input\b[^>]*>", re.S)
_ESPACES = re.compile(r"[ \t\r\n   ]+")


def texte_visible(h: str) -> str:
    t = re.sub(r"<[^>]+>", " ", _ENLEVER.sub(" ", h or ""))
    return _ESPACES.sub(" ", html.unescape(t)).strip()


def lus(rep, prefixe: str = "") -> list:
    """[(chemin, surface, texte)] de tout ce que l'œil lit dans une réponse : surface « écran » (texte visible), « champ »
    (value et placeholder d'un champ de saisie, hors cases et fichiers), « infobulle » (title, aria-label, alt, <title>
    d'un dessin), « message » (un texte simple : message, erreur)."""
    out = []

    def visite(v, ch):
        if isinstance(v, dict):
            for k, x in v.items():
                # (« trace » ne va qu'à la console du navigateur ; du « resume », l'écran n'écrit que le statut — la
                #  pastille de l'en-tête et de l'accueil —, le taux passant par texteTaux)
                if k in ("etat", "fichier", "carnet", "trace"):
                    continue
                if k == "resume" and isinstance(x, dict):
                    for c in ("statut", "court"):
                        if isinstance(x.get(c), str) and x[c].strip():
                            out.append((f"{ch}/resume/{c}", "écran", x[c]))
                    continue
                visite(x, f"{ch}/{k}")
        elif isinstance(v, list):
            for i, x in enumerate(v):
                visite(x, f"{ch}/{i}")
        elif isinstance(v, str):
            if "<" in v and ">" in v:
                out.append((ch, "écran", texte_visible(v)))
                for t in _TITRES_SVG.findall(v):
                    out.append((ch, "infobulle", texte_visible(t)))
                for inp in _INPUT.findall(v):
                    if re.search(r'type="(checkbox|radio|file|hidden|range)"', inp):
                        continue
                    for a, x in _ATTR.findall(inp):
                        if a in ("value", "placeholder"):
                            out.append((ch, "champ", html.unescape(x)))
                for a, x in _ATTR.findall(_INPUT.sub(" ", v)):
                    if a in ("title", "aria-label", "alt"):
                        out.append((ch, "infobulle", html.unescape(x)))
            elif v.strip():
                out.append((ch, "message", v))
    visite(rep, prefixe)
    return out


_OPTION = re.compile(r"<option\b[^>]*>(.*?)</option\s*>", re.S | re.I)


def options(rep, prefixe: str = "") -> list:
    """[(chemin, « option », texte)] du TEXTE de chaque option des menus d'une réponse — ce que l'œil lit en ouvrant un
    menu (``lus`` les ôte : un menu fermé ne montre que l'option choisie). Lu par la garde des désignations (lot DH, étape
    4, K4.7 : une désignation s'écrit « CHS 114,3×6,3 » aussi dans un menu ; la VALEUR d'une option garde la clé)."""
    out = []

    def visite(v, ch):
        if isinstance(v, dict):
            for k, x in v.items():
                if k not in ("etat", "fichier", "carnet", "trace"):
                    visite(x, f"{ch}/{k}")
        elif isinstance(v, list):
            for i, x in enumerate(v):
                visite(x, f"{ch}/{i}")
        elif isinstance(v, str) and "<option" in v:
            for t in _OPTION.findall(v):
                t = texte_visible(t)
                if t:
                    out.append((ch, "option", t))
    visite(rep, prefixe)
    return out


# ====================================================================== les champs numériques
CHAMP = re.compile(r'<input data-chemin="([^"]+)" data-sorte="(nombre|texte|entier)"([^>]*)>(?:<span class="u">(.*?)</span>)?')


def champs(rep) -> dict:
    """{chemin: {"sorte", "valeur" (affichée), "min", "max", "verrou", "unite"}} des champs NUMÉRIQUES de la réponse (un
    champ « texte » ne compte que s'il est « vide = automatique »)."""
    out = {}

    def visite(v):
        if isinstance(v, dict):
            for k, x in v.items():
                if k not in ("etat", "carnet"):
                    visite(x)
        elif isinstance(v, list):
            for x in v:
                visite(x)
        elif isinstance(v, str) and "data-chemin" in v:
            for chemin, sorte, attrs, unite in CHAMP.findall(v):
                if sorte == "texte" and 'data-vide="auto"' not in attrs:
                    continue
                val = re.search(r'value="([^"]*)"', attrs)
                mi, ma = re.search(r'data-min="([^"]*)"', attrs), re.search(r'data-max="([^"]*)"', attrs)
                out.setdefault(html.unescape(chemin), {
                    "sorte": sorte, "valeur": html.unescape(val.group(1)) if val else "", "min": mi.group(1) if mi else None,
                    "max": ma.group(1) if ma else None, "verrou": " disabled" in attrs, "unite": texte_visible(unite)})
    visite(rep)
    return out


def gabarit(chemin: str) -> str:
    """« cas/2/charges/1/v » → « cas/#/charges/#/v » : un champ répété (une ligne de tableau) ne compte qu'une fois."""
    return re.sub(r"/\d+(?=/|$)", "/#", chemin)


# ====================================================================== la note PDF
_EXPOSANTS = str.maketrans("0123456789-−", "⁰¹²³⁴⁵⁶⁷⁸⁹⁻⁻")


def _ecrit(s: dict, corps: dict) -> str:
    """Le texte d'un morceau de ligne ; un EXPOSANT (un entier plus petit que le corps de la ligne, posé plus haut) reste un
    exposant : collé, « 4 000² » se lisait « 4 » puis « 0002 » (31/12/2026, la note du flambement)."""
    haut = s["size"] < 0.9 * corps["size"] and s["origin"][1] < corps["origin"][1] - 0.1 * corps["size"]
    return s["text"].translate(_EXPOSANTS) if haut and re.fullmatch(r"\s*[−-]?\d+\s*", s["text"]) else s["text"]


def note(cle: str, etat) -> list:
    """[(« p.N », texte)] des lignes de la note PDF du module (pymupdf), ou [] ; une note refusée : [(« erreur », texte)]."""
    import pymupdf  # noqa: E402 — la lecture du PDF par une suite (permis : pymupdf)
    f = req(cle, {"action": "telecharger", "etat": copy.deepcopy(etat), "quoi": "note_pdf", "infos": INFOS})
    if not f.get("ok") or not (f.get("fichier") or {}).get("base64"):
        return [("erreur", str(f.get("erreur") or f.get("message"))[:300])]
    out = []
    with pymupdf.open(stream=base64.b64decode(f["fichier"]["base64"]), filetype="pdf") as doc:
        for i, p in enumerate(doc):
            for b in p.get_text("dict")["blocks"]:
                for ln in b.get("lines", []):
                    t = "".join(_ecrit(s, max(ln["spans"], key=lambda x: x["size"])) for s in ln["spans"])
                    if t.strip():
                        out.append((f"p.{i + 1}", _ESPACES.sub(" ", t).strip()))
    return out
