# -*- coding: utf-8 -*-
"""L'ÉCRITURE d'une désignation de profilé (``acier/profiles/designation.py``, lot DH, K4.7 ; décision du bureau du
17/12/2026) : « CHS 88.9x4 » s'écrit « CHS 88,9×4 » à l'écran et dans la note ; la clé du catalogue ne change pas.

1. Les 1 419 noms du catalogue s'écrivent SANS RESTE (ni « . » ni « x » entre deux chiffres) et l'écriture se relit en
   sa clé (deux clés ne s'écrivent jamais pareil) ; un PRS (« PRS 425x200x8x12.5 », ``acier/barre/prs.nom_de``) et un
   tube nommé à la main (« Tube Ø48.3x3.2 ») aussi ; les noms sans décimale ni « x » ne bougent pas (« IPE 300 »,
   « HE 300 A », « HL 1000 AA », « IPE A 80 »).
2. COPIES NOMMÉES, liées ici sur tout le catalogue : ``api_web.soudures_phrase.nom_profil`` (la carte, la phrase et le
   catalogue des soudures : il LIT ``ecrite``) et ``acier.corniere.entree.designation`` (la cornière, que l'étape 4
   branchera sur ``ecrite``) écrivent la même chose.
3. ELLE NE REÇOIT QU'UN NOM DE PROFILÉ : un espion relève chaque argument que les écrivains des soudures lui passent
   (l'écran au routeur — menus, carte, résumés, phrase —, la scène, les schémas, la note) sur les gabarits C3 (poteau
   HD 260x54.1), C5 (HD 260x54.1) et C6 (CHS 88.9x4), et sur la note du garde-corps, qui lit les schémas des soudures :
   chacun est une clé du catalogue ; le témoin « M20 8.8 » (une classe de boulon, qui s'écrit au point) n'y passe jamais.
   L'espion est posé dans CHAQUE module qui importe ``ecrite`` — trouvé seul, par l'arbre syntaxique de chaque fichier du
   dépôt (``importeurs``, lot DH, étape 4, T4) : un module qui l'importera demain (P8, P9, P11) est espionné sans qu'on
   l'écrive ici.
4. LES SITES DES SOUDURES écrivent le nom à la française (le libellé d'un menu : « HD 260×54,1 », sa valeur : la clé
   « HD 260x54.1 »).
Mutations jouées à la fin (chaque garantie rougit).

    /usr/bin/python3.12 tests/test_designation.py
"""
import copy
import json
import os
import re
import sys

RACINE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, RACINE)
os.chdir(RACINE)

from acier.profiles import catalogue as CAT  # noqa: E402
from acier.profiles import designation as DSG  # noqa: E402

OK, KO = [], []


def chk(nom, cond, info=""):
    (OK if cond else KO).append((nom, info))
    print(("  OK    " if cond else "  ECHEC ") + nom + (f"   [{str(info)[:600]}]" if info and not cond else ""))


RESTE = re.compile(r"\d[.x]\d")
NOMS = list(CAT.par_nom())


def restes(ecrire):
    return [(n, ecrire(n)) for n in NOMS if RESTE.search(ecrire(n))]


# ---------------------------------------------------------------- 1 · le catalogue, les PRS, les noms qui ne bougent pas
print("\n1 · l'écriture des noms")
chk(f"les {len(NOMS)} noms du catalogue s'écrivent sans reste (ni « . » ni « x » entre deux chiffres)",
    len(NOMS) >= 1400 and not restes(DSG.ecrite), restes(DSG.ecrite)[:5])
chk("l'écriture se relit en sa clé : deux noms du catalogue ne s'écrivent jamais pareil",
    len({DSG.ecrite(n) for n in NOMS}) == len(NOMS))
chk("« CHS 88.9x4 » → « CHS 88,9×4 » ; « HD 260x54.1 » → « HD 260×54,1 » ; « RHS 50x25x2.5 (froid) » → « RHS 50×25×2,5 (froid) »",
    [DSG.ecrite(n) for n in ("CHS 88.9x4", "HD 260x54.1", "RHS 50x25x2.5 (froid)")] == ["CHS 88,9×4", "HD 260×54,1", "RHS 50×25×2,5 (froid)"])
from acier.barre import prs as PRS  # noqa: E402
_prs = PRS.nom_de(200, 12.5, 400, 8, 200, 12.5)
chk(f"un PRS : « {_prs} » → « PRS 425×200×8×12,5 » ; un tube nommé à la main : « Tube Ø48.3x3.2 » → « Tube Ø48,3×3,2 »",
    _prs == "PRS 425x200x8x12.5" and DSG.ecrite(_prs) == "PRS 425×200×8×12,5" and DSG.ecrite("Tube Ø48.3x3.2") == "Tube Ø48,3×3,2",
    (_prs, DSG.ecrite(_prs)))
_tels = ("IPE 300", "HE 300 A", "HL 1000 AA", "IPE A 80", "HEB 200", "UPN 100")
chk("les noms sans décimale ni « x » entre deux chiffres ne bougent pas (IPE 300, HE 300 A, HL 1000 AA, IPE A 80…)",
    all(DSG.ecrite(n) == n for n in _tels), [(n, DSG.ecrite(n)) for n in _tels if DSG.ecrite(n) != n])

# ---------------------------------------------------------------- 2 · les copies nommées, liées sur tout le catalogue
print("\n2 · les copies nommées")
from acier.corniere import entree as CE  # noqa: E402
from api_web import soudures_phrase as SP  # noqa: E402
_ecarts = [n for n in NOMS if not (DSG.ecrite(n) == SP.nom_profil(n) == CE.designation(n))]
chk(f"soudures_phrase.nom_profil et corniere.entree.designation écrivent comme ecrite les {len(NOMS)} noms du catalogue",
    not _ecarts, [(n, DSG.ecrite(n), SP.nom_profil(n), CE.designation(n)) for n in _ecarts[:5]])

# ---------------------------------------------------------------- 3 · elle ne reçoit qu'un nom de profilé
print("\n3 · les appelants ne lui passent qu'un nom de profilé (témoin : « M20 8.8 » n'y passe jamais)")
from acier.soudures import etat as ET  # noqa: E402
from acier.soudures import note as NT  # noqa: E402
from api_web import routeur as RO  # noqa: E402
from api_web import soudures as S  # noqa: E402

TEMOIN = "M20 8.8"


def etats_soudures():
    """Les gabarits qui écrivent un nom décimal : C3 sur un poteau HD 260x54.1, C5 en HD 260x54.1, C6 en CHS 88.9x4."""
    out = {}
    for quoi, pas in (("C3 sur HD 260x54.1", [("config", "C3"), ("params/poteau_famille", "HD"), ("params/poteau", "HD 260x54.1")]),
                      ("C5 en HD 260x54.1", [("config", "C5"), ("params/profil", "HD 260x54.1")]),
                      ("C6 en CHS 88.9x4", [("config", "C6"), ("params/profil", "CHS 88.9x4")])):
        e = S.nouvel_etat()
        for ch, v in pas:
            m = S.modifier(e, ch.split("/"), v)
            assert m is None or "efus" not in str(m), (quoi, ch, v, m)
        out[quoi] = e
    return out


ETATS = etats_soudures()


def ecrits(appels):
    """Ce que l'écran (au routeur) et la note des soudures, et la note du garde-corps, écrivent — chaque appel de
    ``ecrite`` relevé par l'espion ``appels``."""
    pages = {}
    for quoi, e in ETATS.items():
        r = json.loads(RO.traiter(json.dumps({"module": "soudures", "action": "calculer", "etat": copy.deepcopy(e)})))
        pages[quoi + " · écran"] = json.dumps(r, ensure_ascii=False)
        pages[quoi + " · note"] = NT.generer_note(copy.deepcopy(e), ET.cas_actif(e), {})
    # (la note du garde-corps lit les schémas des soudures : ses vues de la fixation soudée)
    e = json.loads(RO.traiter(json.dumps({"module": "garde_corps", "action": "nouveau"})))["etat"]
    f = json.loads(RO.traiter(json.dumps({"module": "garde_corps", "action": "telecharger", "etat": e, "quoi": "note_pdf", "infos": {}})))
    pages["garde-corps · note"] = bool(f.get("ok"))
    return pages


_vraie = DSG.ecrite
APPELS = []


def _espion(nom):
    APPELS.append(nom)
    return _vraie(nom)


# les dossiers du dépôt qui ne sont pas du site (ni écran, ni moteur, ni note)
_HORS = {"tests", "docs", "site", "node_modules", ".git", "__pycache__", ".temoin_tests", ".wrangler", ".ruff_cache", "outils",
         "tools", "modules", "assets", ".cache_notes"}


def importe_ecrite(source: str, chemin: str) -> bool:
    """Le fichier ``chemin`` (relatif, « acier/soudures/scene.py ») importe-t-il ``ecrite`` de
    ``acier.profiles.designation`` (``from acier.profiles.designation import ecrite``, ou relatif depuis
    ``acier/profiles/``) ? — lu sur l'arbre syntaxique, imports différés (dans une fonction) compris."""
    import ast
    paquet = chemin.replace("\\", "/").rsplit("/", 1)[0].split("/") if "/" in chemin else []
    for n in ast.walk(ast.parse(source)):
        if not isinstance(n, ast.ImportFrom) or not any(a.name == "ecrite" for a in n.names):
            continue
        if n.level == 0:
            mod = n.module or ""
        else:
            base = paquet[:len(paquet) - (n.level - 1)] if n.level > 1 else paquet
            mod = ".".join(base + ([n.module] if n.module else []))
        if mod == "acier.profiles.designation":
            return True
    return False


def importeurs():
    """Les modules du dépôt qui importent ``ecrite`` (``importe_ecrite``), par leur nom pointé, triés."""
    out = []
    for d, ds, fs in os.walk(RACINE):
        ds[:] = sorted(x for x in ds if x not in _HORS and not x.startswith("."))
        for f in sorted(fs):
            if not f.endswith(".py"):
                continue
            chemin = os.path.relpath(os.path.join(d, f), RACINE).replace(os.sep, "/")
            with open(os.path.join(d, f), encoding="utf-8") as fh:
                if importe_ecrite(fh.read(), chemin):
                    out.append(chemin[:-3].replace("/", "."))
    return sorted(out)


IMPORTEURS = importeurs()


def avec_espion(fonction):
    """``ecrite`` espionnée partout où elle a été importée (``from acier.profiles.designation import ecrite``) : dans
    chaque module que l'arbre syntaxique désigne (``IMPORTEURS``)."""
    import importlib
    modules = [importlib.import_module(m) for m in IMPORTEURS]
    for m in modules:
        m.ecrite = _espion
    DSG.ecrite = _espion
    try:
        return fonction()
    finally:
        for m in modules:
            m.ecrite = _vraie
        DSG.ecrite = _vraie


# (lot DH, étape 4, T4) les importeurs, trouvés seuls : les quatre des soudures au moins ; le lecteur sur des sources connues
_ESSAIS_IMP = [("from acier.profiles.designation import ecrite\n", "api_web/x.py", True),
               ("def f():\n    from acier.profiles.designation import ecrite\n    return ecrite('a')\n", "acier/y.py", True),
               ("from .designation import ecrite\n", "acier/profiles/z.py", True),
               ("from ..profiles.designation import ecrite\n", "acier/barre/w.py", True),
               ("from acier.profiles import designation as DSG\n", "api_web/v.py", False),
               ("from acier.formats import ecrite\n", "api_web/u.py", False)]
_faux_imp = [(src, ch, att) for src, ch, att in _ESSAIS_IMP if importe_ecrite(src, ch) != att]
chk(f"le lecteur des importeurs (arbre syntaxique) : {len(_ESSAIS_IMP)} sources d'essai lues comme attendu (import direct, différé, "
    "relatif ; ni un module importé entier, ni une autre « ecrite »)", not _faux_imp, _faux_imp)
chk(f"l'espion est posé dans les {len(IMPORTEURS)} modules qui importent ecrite, trouvés seuls (dont les quatre des soudures) : "
    f"{', '.join(IMPORTEURS)}", {"api_web.soudures_saisie", "api_web.soudures_phrase", "acier.soudures.scene",
                                 "acier.soudures.schemas"} <= set(IMPORTEURS), IMPORTEURS)

del APPELS[:]
PAGES = avec_espion(lambda: ecrits(APPELS))
# (lot DH, étape 4, P9 — K4.7) le garde-corps passe aussi les noms de SA bibliothèque : ses plats et ses ronds de stock
# (« Plat 30x8 », « Rond Ø16 »), clés de sa bibliothèque comme les tubes du catalogue
from acier.garde_corps import bibliotheque as GBI  # noqa: E402
_cles = set(NOMS) | set(GBI.standards())
_etrangers = sorted({a for a in APPELS if a not in _cles and a != ""})
chk(f"les écrivains des soudures (et la note du garde-corps, rendue : {PAGES['garde-corps · note']}) lui passent {len(APPELS)} noms, "
    "tous des clés du catalogue (aucun message, aucun boulon)",
    APPELS and not _etrangers and TEMOIN not in APPELS and PAGES["garde-corps · note"], _etrangers[:8])

# ---------------------------------------------------------------- 4 · les sites des soudures écrivent à la française
print("\n4 · les sites des soudures : le nom écrit, la clé gardée")
import pymupdf  # noqa: E402


def textes_pdf(pdf):
    with pymupdf.open(stream=pdf, filetype="pdf") as d:
        return " ".join(" ".join(p.get_text().split()) for p in d)


def visibles(h):
    """Le texte visible d'une réponse du routeur (les attributs retirés : la valeur d'un menu y garde la clé)."""
    return re.sub(r"\s+", " ", re.sub(r"<[^>]+>", " ", h))


for quoi, nom_cle, nom_ecrit in (("C3 sur HD 260x54.1", "HD 260x54.1", "HD 260×54,1"), ("C5 en HD 260x54.1", "HD 260x54.1", "HD 260×54,1"),
                                 ("C6 en CHS 88.9x4", "CHS 88.9x4", "CHS 88,9×4")):
    ecran = json.loads(PAGES[quoi + " · écran"])
    tout = "".join(str(ecran.get(k) or "") for k in ("donnees", "elements", "resultat", "volets"))
    vis = visibles(tout)
    note = textes_pdf(PAGES[quoi + " · note"])
    chk(f"{quoi} : l'écran écrit « {nom_ecrit} » et jamais « {nom_cle} » (la clé reste la valeur des menus) ; la note aussi",
        nom_ecrit in vis and nom_cle not in vis and f'value="{nom_cle}"' in tout.replace("&quot;", '"') and nom_ecrit in note
        and nom_cle not in note, (nom_ecrit in vis, nom_cle in vis, nom_ecrit in note, nom_cle in note))

# ---------------------------------------------------------------- 5 · le garde-corps écrit ses désignations (P9, K4.7)
print("\n5 · le garde-corps : la désignation écrite partout, la clé gardée")
from acier.garde_corps import etat as GET  # noqa: E402
_X = re.compile(r"(?<=\d)x(?=\d)")
GC_ETATS = {"défaut (RHS 50x30x3, plat 30x8)": [],
            "montant CHS 48.3x3.2, lisses": [("choisir", "montant", "CHS 48.3x3.2"), ("type", "lisses")],
            "au mur": [("type", "murale")]}


def _choisi(e, role, nom):
    """« choisir » ne rend pas l'état (le routeur le garde côté page) : la section retenue est posée comme l'écran la pose."""
    from api_web import garde_corps as GC
    e = copy.deepcopy(e)
    GC.choisir_section(e, role, nom)
    return e


def gc_pages(pas):
    """Ce que l'écran du garde-corps écrit (le résultat, les volets, les vues, les données, le sélecteur du montant) et sa
    note (le texte du PDF), pour les pas ``pas`` joués au routeur."""
    e = json.loads(RO.traiter(json.dumps({"module": "garde_corps", "action": "nouveau"})))["etat"]
    for p in pas:
        q = ({"action": "choisir", "role": p[1], "nom": p[2]} if p[0] == "choisir"
             else {"action": "modifier", "chemin": p[0].split("/"), "valeur": p[1]})
        r = json.loads(RO.traiter(json.dumps(dict({"module": "garde_corps", "etat": e}, **q))))
        e = r.get("etat") or (e if q["action"] != "choisir" else _choisi(e, p[1], p[2]))
    r = json.loads(RO.traiter(json.dumps({"module": "garde_corps", "action": "calculer", "etat": e})))
    sel = json.loads(RO.traiter(json.dumps({"module": "garde_corps", "action": "selecteur", "etat": e, "role": "montant",
                                            "familles": ["RHS", "SHS", "CHS"]})))
    f = json.loads(RO.traiter(json.dumps({"module": "garde_corps", "action": "telecharger", "etat": e, "quoi": "note_pdf", "infos": {}})))
    import base64
    fi = f.get("fichier") or {}
    pdf = base64.b64decode(fi["base64"]) if isinstance(fi.get("base64"), str) else b""
    ecran = {k: visibles(str(r.get(k) or "")) for k in ("resultat", "volets", "donnees", "elements")}
    ecran["vues"] = visibles(" ".join(str(v.get("svg", "")) + " " + str(v.get("entete", "")) for v in (r.get("vues") or [])))
    ecran["sélecteur"] = visibles(str(sel.get("html") or ""))
    return ecran, (textes_pdf(pdf) if pdf else ""), str(sel.get("html") or "")


def gc_restes(pages):
    ecran, note, _sel = pages
    return {k: _X.findall(v) and re.findall(r"\S*\dx\d\S*", v)[:3] for k, v in list(ecran.items()) + [("note", note)] if _X.search(v)}


GC = {quoi: gc_pages(pas) for quoi, pas in GC_ETATS.items()}
for quoi, pages in GC.items():
    ecran, note, sel = pages
    reste = gc_restes(pages)
    chk(f"garde-corps {quoi} : aucune désignation brute (« x » entre deux chiffres) dans le résultat, les volets, les vues, les "
        f"données, le sélecteur ni la note ({len(note)} caractères lus)", not reste and len(note) > 1000, reste)
chk("garde-corps : « CHS 48,3×3,2 » s'écrit au résultat, au sélecteur et dans la note ; le sélecteur garde la CLÉ « CHS 48.3x3.2 »",
    all("CHS 48,3×3,2" in GC["montant CHS 48.3x3.2, lisses"][0][k] for k in ("resultat", "sélecteur")) and "CHS 48,3×3,2" in GC["montant CHS 48.3x3.2, lisses"][1]
    and 'data-choix="CHS 48.3x3.2"' in GC["montant CHS 48.3x3.2, lisses"][2], "")

# ---------------------------------------------------------------- mutations
print("\nMUTATIONS (chaque garantie rougit)")
chk("mutation : une écriture qui garde le point → le contrôle 1 rougit", bool(restes(lambda n: n.replace("x", "×"))))
chk("mutation : nom_profil réécrit à part, qui oublie le « × » → le contrôle 2 rougit",
    any(DSG.ecrite(n) != re.sub(r"(\d)\.(\d)", r"\1,\2", n) for n in NOMS))
del APPELS[:]


def _phrase_bavarde():                     # un appelant qui lui passerait une classe de boulon
    _vraie_np = SP.nom_profil
    SP.nom_profil = lambda n: _vraie_np(n) + " · " + SP.ecrite(TEMOIN)
    try:
        return ecrits(APPELS)
    finally:
        SP.nom_profil = _vraie_np


avec_espion(_phrase_bavarde)
chk("mutation : un appelant qui lui passe « M20 8.8 » → le contrôle 3 le voit", TEMOIN in APPELS)
chk("mutation : un module neuf qui importe ecrite (« from acier.profiles.designation import ecrite » dans un fichier du "
    "garde-corps) → le lecteur le trouve, l'espion y sera posé",
    importe_ecrite("from acier.profiles.designation import ecrite\nNOM = ecrite('RHS 50x30x3')\n", "acier/garde_corps/etat.py"))

_vraie_gc = GET.ecrite
GET.ecrite = lambda n: n                    # le libellé d'etat.py écrit brut, sur la section entière
try:
    _mut = gc_restes(gc_pages(GC_ETATS["défaut (RHS 50x30x3, plat 30x8)"]))
finally:
    GET.ecrite = _vraie_gc
chk(f"mutation : les libellés d'etat.py écrits bruts → le contrôle 5 rougit ({sorted(_mut)})", "resultat" in _mut)

print(f"\nRÉSULTAT : {len(OK)} OK, {len(KO)} échec(s)")
for n, i in KO:
    print("   -", n, "|", str(i)[:400])
sys.exit(1 if KO else 0)
