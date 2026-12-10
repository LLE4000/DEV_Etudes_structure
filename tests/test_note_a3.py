# -*- coding: utf-8 -*-
"""La note de calcul A3 PAYSAGE des assemblages (décisions du propriétaire du 10/12/2026) — les doubles cornières et le
plat d'âme, poutre–poutre et poutre–poteau : ``acier/assemblages/note_a3.py`` (le document), ``note_a3_textes.py``
(les textes), ``note_a3_page.py`` (la mise en page), le ``note_a3.py`` de chaque variante, et leur branchement au site
(``api_web/note_assemblages.py``) et au rapport de projet de Streamlit (``acier/rapport_projet.py``).

Chaque garantie rougit si on la retire :
  1. LA RÈGLE DU DOCUMENT (une source : ``note_a3.TYPES``) : un document est en A3 si et seulement si TOUS ses
     assemblages sont d'un type converti ; le générateur d'une configuration est son ``note_a3`` dans un document en A3,
     son ``note`` sinon ; chaque type converti a son ``note_a3.py`` (``generer_note``, la signature de la note A4) et
     aucun autre type n'en a.
  2. AUCUNE VÉRIFICATION, AUCUNE FORMULE RETIRÉE, sur le cas par défaut et sur CHAQUE exemple publié des quatre
     variantes, avec et sans les taux : chaque vérification active du moteur a son bloc (et aucune inactive), groupé par
     élément ; chaque ligne que le moteur écrit (``developpement.colonnes`` : « symbole = formule » | « = valeurs
     remplacées » | « = résultat unité ») est imprimée telle quelle, dans l'ordre — les cases du tableau des deux
     directions comprises — et la dernière ligne aussi ; aucun débordement ; chaque page est une A3 paysage.
  3. LES TAUX : avec les taux, chacun à UNE décimale (blocs, récapitulatif, taux par élément du bandeau) ; SANS, plus
     un seul pourcentage nulle part (OK / NON OK à droite du titre, la dernière ligne « sollicitant / résistant ») ; la
     ligne « Sans objet » n'existe plus ; les limites (« fy/γM0 = 355/1 ») sont celles que le moteur nomme.
  4. LE DOCUMENT ENTIER : une note du site dont tous les assemblages sont convertis est ENTIÈRE en A3 paysage (garde,
     récapitulatif, notes, plans), ses pages d'assemblage sont celles du générateur A3 seul ; une note qui contient un
     type non converti (platine d'about) reste ENTIÈRE l'ancienne A4 — garde et récapitulatif portrait, notes paysage —
     et chaque note y est celle du générateur A4, à l'octet ; le rapport de projet de Streamlit suit la même règle
     (même texte page à page que le site, en A3 comme en A4).
  5. MUTATIONS : une ligne de calcul retirée, la règle du document qui mélangerait les formats, l'option « sans taux »
     qui n'atteindrait plus la note A3 — chacune rougit son contrôle.

Lancement : /usr/bin/python3.12 tests/test_note_a3.py
"""
import base64
import copy
import importlib
import json
import os
import re
import sys
import tempfile

RACINE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.chdir(RACINE)
sys.path.insert(0, RACINE)

import pymupdf  # noqa: E402

from acier.formats import pct  # noqa: E402
from acier import registre as RG, rapport_projet as RP  # noqa: E402
from acier.assemblages import developpement as D, note_a3 as A3, note_a3_textes as TX  # noqa: E402
from acier.assemblages.developpement import Directions, Sub, Texte  # noqa: E402
from acier.assemblages.note_kit import masquer_taux  # noqa: E402
from api_web import registre as REG_SITE  # noqa: E402
REG_SITE.module("assemblages")
from api_web import assemblages as A, note_assemblages as NA, pdf_reunion as PR, routeur as RT  # noqa: E402

OK, KO = [], []
A3_PT, A4_PT = (1190.55, 841.89), (595.28, 841.89)


def chk(nom, cond, info=""):
    (OK if cond else KO).append((nom, info))
    print(("  OK    " if cond else "  ECHEC ") + nom + (f"   [{str(info)[:300]}]" if info and not cond else ""))


def formats(pdf):
    with pymupdf.open(stream=pdf, filetype="pdf") as d:
        return [(round(p.rect.width, 1), round(p.rect.height, 1)) for p in d]


def est(f, ref, paysage=True):
    w, h = (ref[1], ref[0]) if not paysage and ref[0] > ref[1] else ref
    return abs(f[0] - w) < 1 and abs(f[1] - h) < 1


def textes(pdf, de=1, a=None):
    with pymupdf.open(stream=pdf, filetype="pdf") as d:
        return [d[i].get_text() for i in range(de - 1, a or d.page_count)]


def plat(t):
    return re.sub(r"\s+", " ", " ".join(t) if isinstance(t, list) else t)


def asm(cle, rep, exemple=None):
    el = A.nouvel_assemblage(cle, rep)
    e = {"version": 1, "assemblages": [el], "actif": 0}
    if exemple:
        msg = A.modifier(e, ["exemple"], exemple)
        assert msg is None, (cle, exemple, msg)
    return e["assemblages"][0]


INFOS = {"nom": "Essai A3", "chantier": "Halle", "indice": "B", "date": "10/12/2026"}


def note_site(*els, taux=True):
    etat = {"version": 1, "assemblages": [copy.deepcopy(e) for e in els], "actif": 0, "note_taux": taux}
    r = json.loads(RT.traiter(json.dumps({"module": "assemblages", "action": "telecharger", "etat": etat,
                                          "quoi": "note_pdf", "infos": INFOS})))
    assert r.get("ok"), r.get("erreur")
    return base64.b64decode(r["fichier"]["base64"])


# ===================================================================== 1. la règle du document
print("— 1. La règle du document : A3 si et seulement si tous les assemblages sont convertis")
CONVERTIS = ("doubles_cornieres", "plat_ame", "plat_ame_poteau", "doubles_cornieres_poteau")
TOUS = A.ordre()
chk("les types convertis à cette étape : les doubles cornières et le plat d'âme, poutre–poutre et poutre–poteau",
    sorted(A3.TYPES) == sorted(CONVERTIS) and set(A3.TYPES) <= set(TOUS), A3.TYPES)
chk("en_a3 : vrai pour un document de types convertis seulement ; faux pour un document vide ou qui en contient un "
    "autre", A3.en_a3(["plat_ame"]) and A3.en_a3(CONVERTIS) and not A3.en_a3([])
    and all(not A3.en_a3(["plat_ame", k]) for k in TOUS if k not in CONVERTIS))
d_pa = RG.trouver("plat_ame")[1].dossier
chk("generateur : « note_a3 » dans un document en A3, « note » sinon ; un type non converti garde « note » partout",
    A3.generateur(d_pa, "plat_ame", True) == d_pa + ".note_a3" and A3.generateur(d_pa, "plat_ame", False) == d_pa + ".note"
    and all(A3.generateur(RG.trouver(k)[1].dossier, k, True).endswith(".note") for k in TOUS if k not in CONVERTIS))
sans_a3, mal = [], []
for k in TOUS:
    chemin = os.path.join(RACINE, *RG.trouver(k)[1].dossier.split(".")) + os.sep + "note_a3.py"
    if (k in CONVERTIS) != os.path.exists(chemin):
        sans_a3.append(k)
    if k in CONVERTIS:
        m = importlib.import_module(RG.trouver(k)[1].dossier + ".note_a3")
        if not (callable(getattr(m, "generer_note", None)) and m.TYPE.cle == k):
            mal.append(k)
chk("chaque type converti a son note_a3.py (generer_note, son TYPE nommé par sa clé) ; aucun autre type n'en a",
    not sans_a3 and not mal, (sans_a3, mal))
chk("le site et Streamlit tirent le générateur de la MÊME règle (module_note, rapport_projet._note_de)",
    NA.module_note("plat_ame", True).__name__ == d_pa + ".note_a3" and NA.module_note("plat_ame").__name__ == d_pa + ".note"
    and RP._note_de(RG.charger(RG.trouver("plat_ame")[1]), "plat_ame", True).__name__ == d_pa + ".note_a3"
    and RP._note_de(RG.charger(RG.trouver("plat_ame")[1])).__name__ == d_pa + ".note"
    and NA.a3_de({"assemblages": [asm("plat_ame", "A1")]}) and not NA.a3_de({"assemblages": [asm("plat_ame", "A1"), asm("platine_about", "A2")]}))


# ===================================================================== 2. aucune vérification, aucune formule retirée
print("— 2. Aucune vérification, aucune formule retirée (défaut et chaque exemple publié, avec et sans les taux)")


def attendu(T, R, c, sans):
    """Les lignes que le moteur écrit pour ``c``, dans l'ordre d'impression : (gauche, milieu, résultat et unité)."""
    dev = T.developpement.developpement(R, c)
    out = []
    for x in dev.lignes:
        if isinstance(x, Sub):
            if not (sans and x.nd == -1):
                out.append(D.colonnes(x))
        elif isinstance(x, Texte):
            out.append((masquer_taux(x.texte) if sans else x.texte, "", ""))
        elif isinstance(x, Directions):
            for i in range(len(x.titres)):
                out += [D.colonnes(cases[i]) for _s, *cases in x.lignes]
    if sans:
        out.append(("fin", dev.fin.ed.nom + " " + D.colonnes(dev.fin.ed)[2], dev.fin.rd.nom + " " + D.colonnes(dev.fin.rd)[2]))
    else:
        out.append(D.colonnes(dev.fin.eta))
    return out


def imprime(L):
    if hasattr(L, "sollicitant"):
        return ("fin", L.sollicitant, L.resistant)
    return (L.gauche, L.milieu, (L.resultat + (" " + L.unite if L.unite else "")) if L.resultat else "")


def ordre_attendu(T, R):
    """Les vérifications actives, groupées par élément (l'ordre de la synthèse), dans l'ordre du moteur."""
    noms = [g for g, _c in T.synthese.ELEMENTS]
    act = [c for c in R.checks if c.active]
    grp = [g for g in noms if any(c.grp == g for c in act)] + list(dict.fromkeys(c.grp for c in act if c.grp not in noms))
    return [c.key for g in grp for c in act if c.grp == g]


CAS = []
for k in CONVERTIS:
    CAS.append((k, "défaut", asm(k, "A1")))
    for i, _lab, _d in A.exemples(A.CONFIGS[k]):
        CAS.append((k, i, asm(k, "A1", i)))
fautes = {"blocs": [], "lignes": [], "avert": [], "format": [], "titres": [], "taux": [], "pourcent": [], "sans_objet": [],
          "bandeau": [], "limites": []}
n_blocs = n_lignes = 0
tmp = tempfile.mkdtemp(prefix="note_a3_")
for k, nom, el in CAS:
    R = A._bilan(A._cfg(el), el)["R"]
    m = NA.module_note(k, True)
    T = m.TYPE
    for sans in (False, True):
        tag = f"{k} · {nom} · {'sans' if sans else 'avec'} taux"
        pdf = m.generer_note(R, {"nom_projet": "Essai", "partie": "A1", "sans_taux": sans})
        rendu = m.dernier_rendu
        n3 = rendu.note
        if n3.blocs_imprimes != ordre_attendu(T, R):
            fautes["blocs"].append((tag, n3.blocs_imprimes, ordre_attendu(T, R)))
        par = {}
        for cle, L in n3.lignes_imprimees:
            par.setdefault(cle, []).append(imprime(L))
        for c in R.checks:
            if c.active:
                a, p = attendu(T, R, c, sans), par.get(c.key, [])
                n_lignes += len(a)
                if a != p:
                    fautes["lignes"].append((tag, c.key, [x for x in a if x not in p][:2], [x for x in p if x not in a][:2]))
            elif c.key in par:
                fautes["blocs"].append((tag, "inactive imprimée", c.key))
        n_blocs += len(n3.blocs_imprimes)
        if rendu.avertissements:
            fautes["avert"].append((tag, rendu.avertissements[:3]))
        if not all(est(f, A3_PT) for f in formats(pdf)):
            fautes["format"].append((tag, formats(pdf)))
        t = plat(textes(pdf))
        manque = [T.synthese.court(c) for c in R.checks if c.active and T.synthese.court(c) not in t]
        if manque:
            fautes["titres"].append((tag, manque))
        if "Sans objet" in t or "sans objet dans ce cas" in t.lower():
            fautes["sans_objet"].append(tag)
        for L in T.developpement.limites(R):
            g, mi, r = D.colonnes(L.sub)
            if g not in t or (mi and mi[2:] not in t):
                fautes["limites"].append((tag, g, mi))
        if sans:
            if "%" in t:
                fautes["pourcent"].append((tag, re.findall(r".{30}%", t)[:2]))
        else:
            taux = [pct(c.eta, 1) for c in R.checks if c.active]
            if not all(x in t for x in taux) or not all(re.search(r"\d,\d %$", x) or x.startswith(">") or x == "—"
                                                       for x in taux):
                fautes["taux"].append((tag, [x for x in taux if x not in t][:3]))
            # le bandeau : chaque taux par élément à une décimale (« Boulons 35,4 % »)
            el_taux = [(nom_e, pct(eta, 1)) for nom_e, eta, _ok, _x in T.synthese.taux_par_element(R)]
            if not el_taux or not all(f"{n_e} {x}" in t for n_e, x in el_taux):
                fautes["bandeau"].append((tag, el_taux, re.findall(r"[A-ZÉ][\wéèàç']+ \d+(?:,\d)? %", t)[:6]))

chk(f"{len(CAS)} cas × 2 : chaque vérification ACTIVE a son bloc, groupé par élément, dans l'ordre du moteur, aucune "
    f"inactive ({n_blocs} blocs)", not fautes["blocs"], fautes["blocs"][:2])
chk(f"… chaque ligne que le moteur écrit est imprimée TELLE QUELLE, dans l'ordre (formule | valeurs remplacées | "
    f"résultat unité ; les deux directions ; la dernière ligne) — {n_lignes} lignes", not fautes["lignes"], fautes["lignes"][:2])
chk("… aucun débordement (mot trop long, colonne pleine)", not fautes["avert"], fautes["avert"][:2])
chk("… chaque page est une A3 paysage (calcul, suite, plan de principe)", not fautes["format"], fautes["format"][:2])
chk("… chaque titre de vérification est dans le PDF", not fautes["titres"], fautes["titres"][:2])
chk("… la ligne « Sans objet » n'existe plus", not fautes["sans_objet"], fautes["sans_objet"][:3])
chk("… les limites que le moteur nomme sont imprimées (« fy/γM0 » | « = 355/1 »)", not fautes["limites"], fautes["limites"][:2])
chk("avec les taux : chaque taux à UNE décimale, écrit", not fautes["taux"], fautes["taux"][:2])
chk("avec les taux : le bandeau écrit chaque taux par élément à une décimale (« Boulons 35,4 % »)", not fautes["bandeau"],
    fautes["bandeau"][:2])
chk("sans les taux : plus un seul pourcentage", not fautes["pourcent"], fautes["pourcent"][:2])


# ===================================================================== 3. le document entier
print("— 3. Le document entier : A3 si tous les assemblages sont convertis, l'ancienne A4 sinon")
DC, PA, PAB = asm("doubles_cornieres", "A1"), asm("plat_ame", "A2"), asm("platine_about", "A3")
for taux in (True, False):
    t_ = "avec" if taux else "sans"
    doc = note_site(DC, PA, taux=taux)
    f = formats(doc)
    seules = []
    for el in (DC, PA):
        R = A._bilan(A._cfg(el), el)["R"]
        infos = dict(RP.infos_note(NA.infos_projet(INFOS), el), sans_taux=not taux)
        seules.append(NA.module_note(el["type"], True).generer_note(R, infos))
    n = [PR.nombre_de_pages(s) for s in seules]
    chk(f"deux assemblages convertis ({t_} taux) : {len(f)} pages, TOUTES en A3 paysage — garde, récapitulatif, "
        f"notes ({n[0]} + {n[1]} pages), plans", len(f) == 2 + sum(n) and all(est(x, A3_PT) for x in f), f)
    chk(f"… ses pages d'assemblage sont celles du générateur A3 seul ({t_} taux)",
        textes(doc, 3, 2 + n[0]) == textes(seules[0]) and textes(doc, 3 + n[0]) == textes(seules[1]))
    g = plat(textes(doc, 1, 2))
    chk(f"… la garde et le récapitulatif ({t_} taux) nomment chaque assemblage" + ("" if taux else ", sans un pourcentage"),
        "A1" in g and "A2" in g and "Récapitulatif des assemblages" in g and (taux or "%" not in plat(textes(doc))))
mixte = note_site(DC, PAB)
fm = formats(mixte)
seules = []
for el in (DC, PAB):
    R = A._bilan(A._cfg(el), el)["R"]
    seules.append(NA.module_note(el["type"]).generer_note(R, dict(RP.infos_note(NA.infos_projet(INFOS), el), sans_taux=False)))
n = [PR.nombre_de_pages(s) for s in seules]
chk(f"document MIXTE (une platine d'about) : l'ancienne A4 entière — garde et récapitulatif en portrait, les {n[0]} + {n[1]} "
    "pages des notes en paysage, aucune A3", len(fm) == 2 + sum(n) and all(est(x, A4_PT) for x in fm[:2])
    and all(est(x, (A4_PT[1], A4_PT[0])) for x in fm[2:]), fm)
chk("… la note de la double cornière y est celle du générateur A4 (texte page à page) — inchangée",
    textes(mixte, 3, 2 + n[0]) == textes(seules[0]) and "η max 80,3 %" in plat(textes(mixte, 3, 3))
    and re.search(r"Boulons \d+ %", plat(textes(mixte, 3, 3))))
chk("… chacune y garde ses deux pages A4 (calcul, plan de principe)", n == [2, 2], n)
# Streamlit : le rapport de projet suit la même règle, même texte que le site page à page
for els, nom_ in (((DC, PA), "A3"), ((DC, PAB), "A4")):
    pr = {"assemblages": [{"id": i + 1, "type": el["type"], "values": copy.deepcopy(el["values"]),
                           "visserie": el["visserie"]} for i, el in enumerate(els)], "suivant": len(els) + 1}
    st_ = RP.generer_rapport(pr, NA.infos_projet(INFOS))
    si_ = note_site(*els)
    chk(f"Streamlit (rapport de projet), document {nom_} : mêmes formats et même texte que le site, page à page",
        formats(st_) == formats(si_) and [plat(x) for x in textes(st_)] == [plat(x) for x in textes(si_)],
        (formats(st_)[:3], formats(si_)[:3]))
chk("une page d'erreur prend le papier des notes (A3 paysage dans un rapport en A3, A4 paysage sinon)",
    est(formats(RP._page_erreur({"type": "plat_ame", "values": {}}, "x", RP.papier(True)))[0], A3_PT)
    and est(formats(RP._page_erreur({"type": "plat_ame", "values": {}}, "x"))[0], (A4_PT[1], A4_PT[0])))


# ===================================================================== 4. mutations
print("— 4. Mutations")
_garde_l = TX.lignes
TX.lignes = lambda dev, sans: _garde_l(dev, sans)[:-1]           # la dernière ligne de calcul de chaque bloc retirée
try:
    m = NA.module_note("plat_ame", True)
    R = A._bilan(A._cfg(PA), PA)["R"]
    m.generer_note(R, {"nom_projet": "Essai"})
    par = {}
    for cle, L in m.dernier_rendu.note.lignes_imprimees:
        par.setdefault(cle, []).append(imprime(L))
    rougit = any(attendu(m.TYPE, R, c, False) != par.get(c.key, []) for c in R.checks if c.active)
    chk("mutation : une ligne de calcul retirée de chaque bloc — le contrôle « aucune formule retirée » rougit", rougit)
finally:
    TX.lignes = _garde_l
_garde_r = A3.en_a3
A3.en_a3 = lambda types: bool(list(types))                       # la règle qui mélangerait les formats
try:
    fm2 = formats(note_site(DC, PAB))
    chk("mutation : une règle qui passerait en A3 un document mixte — le contrôle « mixte resté A4 » rougit",
        not all(est(x, A4_PT) for x in fm2[:2]), fm2[:3])
finally:
    A3.en_a3 = _garde_r
_garde_s = TX.sans_taux
TX.sans_taux = lambda doc: False                                 # l'option qui n'atteint plus la note A3
try:
    chk("mutation : l'option « sans taux » qui n'atteint plus la note A3 — des pourcentages reviennent (le contrôle rougit)",
        "%" in plat(textes(note_site(DC, taux=False), 3)))
finally:
    TX.sans_taux = _garde_s
chk("… et sans les mutations, tout est rétabli", "%" not in plat(textes(note_site(DC, taux=False), 3))
    and all(est(x, A4_PT) for x in formats(note_site(DC, PAB))[:2]))

print(f"\nRÉSULTAT : {len(OK)} OK, {len(KO)} échec(s)")
for nom, info in KO:
    print("  ÉCHEC :", nom, str(info)[:300])
sys.exit(1 if KO else 0)
