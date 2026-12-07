# -*- coding: utf-8 -*-
"""L'éditeur de « Section quelconque » côté page (site/web/js/sections_*.js) : ce qu'il ne doit PAS faire.

1. R3 — aucun CALCUL de section en JS : ni intégrale de Green, ni aire, ni inertie, ni moment statique, ni module, ni
   formule d'anneau ; le moteur Python calcule et nomme, l'écran choisit, compose ses gestes et pose (les commentaires
   ne comptent pas : seul le code est lu).
2. R2 — les MOTS des cotes et des phrases viennent de la réponse (api_web/biblio_sections_phrases.py) : aucun texte de
   cote composé en JS (« R ext », « au-dessus des centres », « enlevée par », « du bas », « jusqu'au bord »).
3. R2 — les COPIES NOMMÉES de js/plan.js, qui ne les exporte pas : TOLERANCE_SOURIS = TOLERANCE_PX (9 px) et
   CLIC_AVALE_MS = CLIC_AVALE_MS (500 ms) ; AIMANT et accrocher sont IMPORTÉS de plan.js (source unique).
4. Le pavé est celui du site (js/pave.js, importé) ; js/biblio.js ne monte l'éditeur que si la réponse porte
   « editeur » (import dynamique, la couture gatée) et passe la demande de note (« note ») au moteur.
5. MUTATIONS : une copie qui diverge, un calcul glissé dans le JS, un mot composé en JS font rougir leur contrôle.

    /usr/bin/python3.12 tests/test_sections_editeur_js.py
"""
import glob
import os
import re
import sys

RACINE = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
JS = os.path.join(RACINE, "site", "web", "js")
FICHIERS = sorted(glob.glob(os.path.join(JS, "sections_*.js")))

OK, KO = [], []


def chk(nom, cond, info=""):
    (OK if cond else KO).append((nom, info))
    print(("OK   " if cond else "KO   ") + nom + ("" if cond else f"  | {str(info)[:240]}"))


def lire(chemin):
    with open(chemin, encoding="utf-8") as f:
        return f.read()


def code(texte):
    """Le code sans ses commentaires (// … et /* … */), les chaînes gardées."""
    texte = re.sub(r"/\*.*?\*/", "", texte, flags=re.S)
    return "\n".join(re.sub(r"(^|[^:\"'`])//.*$", r"\1", ligne) for ligne in texte.split("\n"))


# les motifs d'un calcul de section (R3) : mots et formules
CALCULS = (("intégrale de Green", r"green"), ("intégration", r"integr"), ("inertie", r"inertie|\bI[yz]\b|\bIyz\b"),
           ("aire", r"\baire\b|\barea\b"), ("moment statique", r"moment\s*statique"), ("module de flexion", r"\bWel\b|\bWpl\b"),
           ("anneau π(R² − r²)", r"Math\.PI\s*\*\s*\(?\s*[Rr]\s*\*\*?\s*[Rr2]"), ("puissance 4 (inertie d'un disque)", r"\*\*\s*4\b|Math\.pow\([^)]*,\s*4\)"))
# les mots des cotes et des phrases (R2 : composés une fois, en Python)
MOTS = ("R ext", "au-dessus des centres", "enlevée par", "du bas", "du haut", "jusqu'au bord", "autour du centre ·", "déjà vide")


def juger_calculs(sources):
    trouves = []
    for nom, src in sources.items():
        c = code(src)
        for lib, motif in CALCULS:
            for m in re.finditer(motif, c, flags=re.I):
                ligne = c[:m.start()].count("\n") + 1
                trouves.append(f"{nom}:{ligne} {lib} « {m.group(0)} »")
    return trouves


def juger_mots(sources):
    return [f"{nom} « {mot} »" for nom, src in sources.items() for mot in MOTS if mot in code(src)]


def constante(src, nom):
    m = re.search(rf"\bconst\s+{nom}\s*=\s*([0-9.]+)\s*;", src)
    return float(m.group(1)) if m else None


SOURCES = {os.path.basename(f): lire(f) for f in FICHIERS}
PLAN = lire(os.path.join(JS, "plan.js"))
GESTES = SOURCES.get("sections_gestes.js", "")

print("=== 1 · R3 : aucun calcul de section dans js/sections_*.js")
chk("les quatre modules de l'éditeur sont là", set(SOURCES) == {"sections_apercu.js", "sections_editeur.js", "sections_gestes.js", "sections_vue.js"}, sorted(SOURCES))
t = juger_calculs(SOURCES)
chk("aucun motif de calcul (Green, intégration, inertie, aire, moment statique, W, anneau, puissance 4)", not t, t)

print("=== 2 · R2 : les mots viennent de la réponse")
t = juger_mots(SOURCES)
chk("aucun texte de cote ni de phrase composé en JS", not t, t)

print("=== 3 · R2 : les copies nommées de js/plan.js")
chk("TOLERANCE_SOURIS (sections_gestes.js) = TOLERANCE_PX (plan.js) = 9 px",
    constante(GESTES, "TOLERANCE_SOURIS") is not None and constante(GESTES, "TOLERANCE_SOURIS") == constante(PLAN, "TOLERANCE_PX") == 9.0,
    (constante(GESTES, "TOLERANCE_SOURIS"), constante(PLAN, "TOLERANCE_PX")))
chk("CLIC_AVALE_MS (sections_gestes.js) = CLIC_AVALE_MS (plan.js) = 500 ms",
    constante(GESTES, "CLIC_AVALE_MS") is not None and constante(GESTES, "CLIC_AVALE_MS") == constante(PLAN, "CLIC_AVALE_MS") == 500.0,
    (constante(GESTES, "CLIC_AVALE_MS"), constante(PLAN, "CLIC_AVALE_MS")))
chk("les deux copies sont NOMMÉES comme telles dans leur commentaire",
    GESTES.count("COPIE NOMMÉE de TOLERANCE_PX de js/plan.js") == 1 and GESTES.count("COPIE NOMMÉE de CLIC_AVALE_MS de js/plan.js") == 1)
chk("AIMANT et accrocher sont importés de plan.js (source unique), pas recopiés",
    re.search(r'import\s*\{[^}]*\baccrocher\b[^}]*\bAIMANT\b[^}]*\}\s*from\s*"\./plan\.js"', GESTES) is not None and constante(GESTES, "AIMANT") is None)

print("=== 4 · Le pavé du site, la couture gatée de js/biblio.js")
ED = SOURCES.get("sections_editeur.js", "")
BIB = lire(os.path.join(JS, "biblio.js"))
chk("l'éditeur importe le pavé partagé (js/pave.js)", re.search(r'from\s*"\./pave\.js"', ED) is not None)
chk("js/biblio.js : import DYNAMIQUE de sections_editeur.js, seulement quand la réponse porte « editeur »",
    BIB.count('await import("./sections_editeur.js")') == 1 and "if (r.editeur) monterEditeur(r);" in BIB and "import { monterEditeur" not in BIB)
chk("js/biblio.js passe la demande (et son option « note ») à l'éditeur", "demander: (p, o) => demander(courante, p, o)" in BIB)
chk("l'éditeur demande sa note PDF avec « note » (le travailleur charge le paquet de la note)", 'sorte === "note" ? { note: true } : undefined' in ED)

print("=== 5 · Mutations")
mut = dict(SOURCES, **{"sections_editeur.js": ED + "\nconst aire = (r) => Math.PI * r * r;\n"})
chk("MUTATION : un calcul d'aire glissé dans l'éditeur → le contrôle R3 rougit", bool(juger_calculs(mut)))
mut = dict(SOURCES, **{"sections_vue.js": SOURCES["sections_vue.js"] + '\nconst t = `${v} au-dessus des centres`;\n'})
chk("MUTATION : un texte de cote composé en JS → le contrôle R2 rougit", bool(juger_mots(mut)))
chk("MUTATION : une copie qui diverge (TOLERANCE_SOURIS = 10) → le contrôle rougit",
    constante(GESTES.replace("export const TOLERANCE_SOURIS = 9;", "export const TOLERANCE_SOURIS = 10;"), "TOLERANCE_SOURIS") != constante(PLAN, "TOLERANCE_PX"))
chk("un commentaire qui cite un mot n'est pas du code (la garde ne lit que le code)", not juger_calculs({"x.js": "// l'aire et l'inertie viennent du moteur\nconst a = 1;"}))

print(f"\nRÉSULTAT : {len(OK)} OK, {len(KO)} échec(s)")
for nom, info in KO:
    print("   -", nom, "|", str(info)[:200])
sys.exit(1 if KO else 0)
