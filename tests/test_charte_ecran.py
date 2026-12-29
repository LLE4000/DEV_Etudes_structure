# -*- coding: utf-8 -*-
"""LA CHARTE DE L'ÉCRAN : une famille, une graisse et une taille de police s'écrivent à UN endroit (migration, étape 4,
livraison 4-C, 28/12/2026).

Pourquoi : le propriétaire veut pouvoir changer la police « pour les titres, les sous-titres et tout ça, partout », à un
seul endroit. Les 28 feuilles du site écrivaient 1 179 tailles et 619 graisses en dur. Elles passent par les jetons de
``site/web/css/charte.css`` ; cette suite garde le passage (``outils/charte_ecran.py``, ``docs/site/CHARTE_GRAPHIQUE.md``) :

  1. LE LECTEUR lit une feuille comme le navigateur : les commentaires, les chaînes, les règles @, « !important » ; la
     place qu'il rend pour une valeur est sa place dans le fichier ; ce qu'il ne sait pas lire, il le REFUSE ;
  2. LES JETONS — chacun est défini UNE fois, dans la règle ``:root`` de la charte, par une valeur écrite (jamais par un
     autre jeton) : aucun thème, aucune largeur d'écran, aucun script ne le redéfinit. C'est ce qui rend exact le
     remplacement d'un jeton par sa valeur, donc la preuve. Chaque taille est en pixels, chaque graisse est une de
     celles que le site sert — UNE par fichier servi —, chaque jeton est employé, et le champ au téléphone ne descend
     pas sous 16 px ;
  3. LES FEUILLES n'écrivent plus rien en dur — sauf les écarts du REGISTRE, qui ne peut que rétrécir : une écriture en
     dur qui n'y est pas rougit, une entrée que les feuilles ne portent plus aussi (le registre dit vrai) ;
  4. LA CHARTE EST PARTOUT où une feuille est lue : chaque page du site la charge, avant toute autre feuille ; elle
     existe en UN fichier ; hors des feuilles, une page n'écrit qu'UNE police, celle du bandeau de secours du
     démarrage (il doit s'afficher même si aucune feuille ne se charge : il ne peut pas lire un jeton) ;
  5. LE DOCUMENT dit vrai : chaque jeton y est, avec sa valeur ;
  6. LA PREUVE sait voir : une valeur changée, une règle retirée, un jeton redéfini, une valeur de jeton changée.

    python3 tests/test_charte_ecran.py
"""
import importlib.util
import os
import re
import subprocess
import sys

RACINE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
WEB = os.path.join(RACINE, "site", "web")
OK, KO = [], []


def chk(nom, cond, info=""):
    (OK if cond else KO).append((nom, info))
    print(("  OK  " if cond else "  KO  ") + nom + ("" if cond else f"  {str(info)[:700]}"))


def charger(nom, *chemin):
    spec = importlib.util.spec_from_file_location(nom, os.path.join(RACINE, *chemin))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


C = charger("charte_ecran", "outils", "charte_ecran.py")
PO = charger("polices", "site", "web", "outils", "polices.py")
TEXTES = {nom: C.lire(nom) for nom in C.feuilles()}
CHARTE = TEXTES[C.CHARTE]
JETONS = C.jetons(CHARTE)


# ------------------------------------------------------------------ 1. le lecteur
FEUILLE = ('/* un commentaire { font-size: 99px; } */\n'
           '.a { font-size: 12px; content: "; } /* pas un commentaire */"; }\n'
           '@media (max-width: 700px) {\n  .b, .c > i { font-weight: 650 !important; background: url("a;b.png") }\n'
           '  @container pave (min-width: 600px) { .d { font-size:\n      min(16px, 4.4cqi) } }\n}\n'
           '@font-face { font-family: "Inter"; font-weight: 650 799; }\n')
_d = C.declarations(FEUILLE)
chk("1. le lecteur rend chaque déclaration avec son contexte, son sélecteur et sa valeur ; un commentaire et une chaîne ne trompent pas",
    [(d["contexte"], d["selecteur"], d["propriete"], d["valeur"]) for d in _d] == [
        ((), ".a", "font-size", "12px"), ((), ".a", "content", '"; } /* pas un commentaire */"'),
        (("@media (max-width: 700px)",), ".b, .c > i", "font-weight", "650 !important"),
        (("@media (max-width: 700px)",), ".b, .c > i", "background", 'url("a;b.png")'),
        (("@media (max-width: 700px)", "@container pave (min-width: 600px)"), ".d", "font-size", "min(16px, 4.4cqi)"),
        ((), "@font-face", "font-family", '"Inter"'), ((), "@font-face", "font-weight", "650 799")], _d)
chk("1. la place rendue pour une valeur est sa place dans le fichier (« !important » compris), et sa ligne celle de la propriété",
    [FEUILLE[d["debut"]:d["fin"]] for d in _d][:3] == ["12px", '"; } /* pas un commentaire */"', "650 !important"]
    and [d["ligne"] for d in _d] == [2, 2, 4, 4, 5, 8, 8])
_places = [(nom, d["ligne"]) for nom, t in TEXTES.items() for nu in [C.sans_commentaires(t)] for d in C.declarations(t)
           if len(nu) != len(t) or " ".join(nu[d["debut"]:d["fin"]].split()) != d["valeur"]]
chk(f"1. dans les {len(TEXTES)} feuilles du site, chaque place lue rend la valeur lue "
    f"({sum(len(C.declarations(t)) for t in TEXTES.values())} déclarations)", not _places, _places[:5])


def refuse(css):
    try:
        C.declarations(css)
    except ValueError:
        return True
    return False


chk("1. une règle imbriquée dans une règle, ou une déclaration sans « : », est REFUSÉE (jamais lue de travers)",
    refuse(".a { color: red; .b { color: blue; } }") and refuse(".a { color }"))
chk("1. une instruction @ sans bloc (@import…) est lue : la preuve la compare",
    [(d["selecteur"], d["propriete"]) for d in C.declarations('@import "x.css";\n.a { top: 0 }')] == [('@import "x.css"', ""), (".a", "top")])

# ------------------------------------------------------------------ 2. les jetons
_f = C.fautes_jetons(TEXTES)
chk(f"2. les {len(JETONS)} jetons de la typographie sont définis une fois, dans la règle :root de la charte, par une valeur écrite ; "
    "aucune feuille n'en emploie un qui n'existe pas", JETONS and not _f, _f[:5])
_faux = dict(TEXTES)
_faux[C.CHARTE] = CHARTE.replace('[data-theme="dark"] {', '[data-theme="dark"] { --t-texte: 14px;', 1)
_faux2 = dict(TEXTES)
_faux2["site.css"] = TEXTES["site.css"] + "\n.x { font-size: var(--t-inconnu); }\n@media (max-width: 700px) { :root { --t-texte: 14px; } }\n"
_faux3 = dict(TEXTES)
_faux3[C.CHARTE] = CHARTE.replace(":root {", ":root {\n  --t-alias: var(--t-texte);\n  --t-texte: 99px;", 1)
chk("2. … et ce contrôle sait rougir : un jeton redéfini au thème sombre, redéfini dans une autre feuille, employé sans exister, "
    "défini à partir d'un autre, défini deux fois",
    [x.split(" : ", 1)[1] for x in C.fautes_jetons(_faux)] == ["le jeton --t-texte est défini hors de la règle :root de la charte"]
    and [x.split(" : ", 1)[1] for x in C.fautes_jetons(_faux2)] == ["var(--t-inconnu) nomme un jeton que la charte ne définit pas",
                                                                 "le jeton --t-texte est défini hors de la règle :root de la charte"]
    and [x.split(" : ", 1)[1] for x in C.fautes_jetons(_faux3)] == ["le jeton --t-alias est défini à partir d'un autre (var(--t-texte))",
                                                                 "le jeton --t-texte est défini deux fois"],
    (C.fautes_jetons(_faux), C.fautes_jetons(_faux2), C.fautes_jetons(_faux3)))
_hors = subprocess.run(["git", "grep", "-n", "-E", r"(setProperty|style\.cssText|style=).{0,80}--(t|g|font)-|[\"'`]--(t|g)-[a-z0-9-]+[\"'`]",
                        "--", "site/web/js", "api_web", "site/web/construire.py", "site/web/modules_site.py", "site/maquettes"],
                       cwd=RACINE, capture_output=True, text=True).stdout.strip().split("\n")
chk("2. aucun script et aucune page n'écrit un jeton de la typographie (un style posé sur un élément le redéfinirait pour sa descendance)",
    _hors == [""], _hors[:5])
_tailles = {j: v for j, v in JETONS.items() if j.startswith("--t-")}
_graisses = {j: v for j, v in JETONS.items() if j.startswith("--g-")}
chk(f"2. les {len(_tailles)} jetons de taille sont des pixels écrits ; l'échelle va en croissant, sans deux marches égales "
    "(le champ au téléphone mis à part)",
    all(re.fullmatch(r"\d+(\.5)?px", v) for v in _tailles.values())
    and (lambda e: e == sorted(set(e)))([float(v[:-2]) for j, v in _tailles.items() if j != "--t-saisie-tactile"]), _tailles)
chk("2. le champ au téléphone ne descend pas sous 16 px (en dessous, iOS agrandit la page à chaque saisie)",
    float(JETONS.get("--t-saisie-tactile", "0px")[:-2]) >= 16)
# les graisses que le site sert : une règle @font-face par plage, pour la police du texte (site/web/outils/polices.py)
_plages = [tuple(int(x) for x in g.split()) for fam, _s, _n, g, st in PO.FICHES if fam == "Inter" and st == "normal"]
chk(f"2. les {len(_graisses)} jetons de graisse sont des nombres, chacun dans UNE plage que le site sert, et vont en croissant",
    all(v.isdigit() and sum(1 for p in _plages if p[0] <= int(v) <= p[-1]) == 1 for v in _graisses.values())
    and (lambda e: e == sorted(set(e)))([int(v) for v in _graisses.values()]), (_graisses, _plages))


# (29/12/2026, second temps) UNE graisse par fichier servi. Deux jetons d'une même plage se dessinent avec le même fichier : 650, 700
# et 750 l'ont fait jusqu'au 29/12/2026 — trois noms pour un seul rendu (mesures/2026-12-29_charte_ecran_echelle.md, la preuve au pixel).
def jetons_par_plage(graisses: dict) -> dict:
    return {p: sorted(j for j, v in graisses.items() if p[0] <= int(v) <= p[-1]) for p in _plages}


chk(f"2. une graisse par fichier servi : chacune des {len(_plages)} plages porte UN jeton, pas deux (deux se dessineraient pareil) — "
    "et ce contrôle sait rougir : un jeton à 650 à côté de celui de 700",
    all(len(js) == 1 for js in jetons_par_plage(_graisses).values())
    and [js for js in jetons_par_plage({**_graisses, "--g-fort": "650"}).values() if len(js) != 1] == [["--g-fort", "--g-gras"]],
    jetons_par_plage(_graisses))
_emp = C.emplois(TEXTES)
chk("2. chaque jeton est employé (un jeton que rien n'emploie ne gouverne rien)", all(_emp.values()), [j for j, n in _emp.items() if not n])

# ------------------------------------------------------------------ 3. les feuilles et le registre
REG = C.lire_registre()
EC = C.ecarts(TEXTES)
_nes = [f"{nom} · {cle}" for nom, d in sorted(EC.items()) for cle, k in sorted(d.items()) if k > REG["ecarts"].get(nom, {}).get(cle, 0)]
chk(f"3. hors des jetons, les feuilles n'écrivent en dur que les {REG['total']} familles, graisses et tailles du registre : "
    "aucune écriture nouvelle (passer par un jeton de la charte)", not _nes, _nes[:6])
_partis = [f"{nom} · {cle}" for nom, d in sorted(REG["ecarts"].items()) for cle, k in sorted(d.items()) if k > EC.get(nom, {}).get(cle, 0)]
chk("3. le registre dit vrai : chaque écart inscrit est encore dans sa feuille (sinon : outils/charte_ecran.py --registre) ; "
    "son total est le compte de ses entrées", not _partis and REG["total"] == sum(sum(d.values()) for d in REG["ecarts"].values()), _partis[:6])
chk("3. une entrée entrée au registre après sa naissance porte sa raison écrite",
    all(v.strip() for v in REG["raisons"].values()), REG["raisons"])
_d = [dict(d) for d in C.declarations(".a { font-size: var(--t-texte) !important; font-weight: var(--g-gras); font-family: var(--font-display); "
                                      "font: inherit; font-size: inherit; font-weight: normal; font-size: var(--g-gras); font-size: 12px; "
                                      "font-size: calc(var(--t-texte) + 1px); font: 600 13px var(--font); font-family: Inter; --t-x: 9px; line-height: 1.2; "
                                      "font: var(--g-demi) var(--t-corps)/1 var(--font-mono); font: var(--t-texte) var(--font); "
                                      "font: var(--g-demi) 22px/1 var(--font) }\n"
                                      "@font-face { font-family: \"Inter\"; font-weight: 650 799; }")]
chk("3. ce qui est « en dur » : une valeur écrite, un calcul, un jeton d'une autre sorte, un raccourci « font » qui écrit une valeur, "
    "« normal » pour une graisse ; pas un jeton de la bonne sorte, pas « inherit », pas la définition d'un jeton, pas un raccourci "
    "« font » écrit tout en jetons (l'interligne reste libre), ni les descripteurs d'un @font-face",
    [C.en_dur(d) for d in _d] == [False, False, False, False, False, True, True, True, True, True, True, False, False,
                                  False, False, True, False, False],
    [(d["propriete"], d["valeur"], C.en_dur(d)) for d in _d])

# ------------------------------------------------------------------ 4. la charte est partout, et en un fichier
_pages = sorted(n for n in os.listdir(WEB) if n.endswith(".html"))
_sans = [n for n in _pages if (re.findall(r'<link rel="stylesheet" href="([^"]+)"', open(os.path.join(WEB, n), encoding="utf-8").read()) or [""])[0] != "css/charte.css"]
chk(f"4. chacune des {len(_pages)} pages du site charge la charte, avant toute autre feuille (un jeton existe partout où une feuille est lue)",
    len(_pages) >= 28 and not _sans, _sans)
chk("4. la charte existe en UN fichier, site/web/css/charte.css (la copie de site/maquettes est partie)",
    not os.path.exists(os.path.join(RACINE, "site", "maquettes", "charte.css")))


def polices_hors_feuilles(page: str) -> list:
    """Ce qu'une page écrit comme police HORS des feuilles : les déclarations de ses blocs <style>, ses styles en ligne."""
    ecrit = []
    for bloc in re.findall(r"<style[^>]*>(.*?)</style>", page, flags=re.S):
        ecrit += [(d["selecteur"], d["propriete"]) for d in C.declarations(bloc)
                  if d["propriete"] == "font" or d["propriete"] in C.GOUVERNEES or C.est_jeton(d["propriete"])]
    ecrit += [("style en ligne", m) for m in re.findall(r'style="[^"]*?(font(?:-size|-weight|-family)?\s*:[^;"]*)', page)]
    return ecrit


_hors = {n: polices_hors_feuilles(open(os.path.join(WEB, n), encoding="utf-8").read()) for n in _pages}
chk("4. hors des feuilles, une page n'écrit qu'UNE police : le bandeau de secours du démarrage (voulu sans feuille, donc sans jeton)",
    all(v == [(".secours-demarrage", "font")] for v in _hors.values()), {n: v for n, v in _hors.items() if v != [(".secours-demarrage", "font")]})
chk("4. … et ce contrôle sait rougir : un style en ligne, un jeton redéfini dans la page",
    polices_hors_feuilles('<p style="color:red;font-size:11px">x</p><style>:root{--t-texte:14px}</style>')
    == [(":root", "--t-texte"), ("style en ligne", "font-size:11px")])

# ------------------------------------------------------------------ 5. le document
DOC = open(os.path.join(RACINE, "docs", "site", "CHARTE_GRAPHIQUE.md"), encoding="utf-8").read()
_abs = [j for j, v in JETONS.items() if not re.search(r"\| `" + re.escape(j) + r"` \| " + re.escape(v.replace(".", ",").replace("px", " px") if j.startswith("--t-") else v if j.startswith("--g-") else ""), DOC)]
chk(f"5. docs/site/CHARTE_GRAPHIQUE.md porte une ligne par jeton, avec sa valeur ({len(JETONS)} jetons)", not _abs, _abs)
chk("5. … et le nombre d'écarts du registre",
    re.search(r"\b" + str(REG["total"]) + r" écritures? en dur", DOC), REG["total"])

# ------------------------------------------------------------------ 6. la preuve sait voir
chk("6. la preuve ne trouve rien entre les feuilles et elles-mêmes", C.prouver(TEXTES, TEXTES) == [])
_j = next(j for j in _tailles if f"var({j})" in TEXTES["site.css"])
_autre = next(j for j in _tailles if _tailles[j] != _tailles[_j])
_faux = dict(TEXTES)
_faux["site.css"] = TEXTES["site.css"].replace(f"var({_j})", f"var({_autre})", 1)
_v1 = C.prouver(TEXTES, _faux)
_faux = dict(TEXTES)
_faux["site.css"] = TEXTES["site.css"].replace(f"var({_j})", _tailles[_j], 1)
_v0 = C.prouver(TEXTES, _faux)
_faux = dict(TEXTES)
_faux[C.CHARTE] = re.sub(re.escape(_j) + r": [^;]+;", f"{_j}: 99px;", CHARTE, count=1)
_v2 = C.prouver(TEXTES, _faux)
_d1 = C.declarations(TEXTES["site.css"])[0]
_faux = dict(TEXTES)
_faux["site.css"] = TEXTES["site.css"][:_d1["debut"]] + ("initial" if _d1["valeur"] == "inherit" else "inherit") + TEXTES["site.css"][_d1["fin"]:]
_v3 = C.prouver(TEXTES, _faux)
# … et une règle retirée, un commentaire changé (lui ne compte pas)
_faux = dict(TEXTES)
_faux["pave.css"] = TEXTES["pave.css"][:TEXTES["pave.css"].rindex("}", 0, TEXTES["pave.css"].rindex("{"))]
_v4 = C.prouver(TEXTES, _faux)
_faux = dict(TEXTES)
_faux["pave.css"] = "/* un commentaire de plus */\n" + TEXTES["pave.css"]
_v5 = C.prouver(TEXTES, _faux)
chk("6. un jeton remplacé par sa propre valeur ne change rien ; un jeton changé pour un autre, la valeur d'un jeton changée, "
    "une valeur quelconque changée, une règle retirée : chacun est vu, et la feuille est nommée ; un commentaire ajouté ne compte pas",
    _v0 == [] and len(_v1) == 1 and _v1[0].startswith("site.css") and len(_v2) >= 1 and len(_v3) == 1 and _v3[0].startswith("site.css")
    and len(_v4) == 1 and _v4[0].startswith("pave.css") and _v5 == [], (_v0, _v1, _v2[:2], _v3, _v4, _v5))
_faux = {n: t for n, t in TEXTES.items() if n != "pave.css"}
chk("6. une feuille qui part ou qui naît est dite", [x.split(" : ")[1] for x in C.prouver(TEXTES, _faux)] == ["la feuille part"]
    and [x.split(" : ")[1] for x in C.prouver(_faux, TEXTES)] == ["la feuille naît"])

print(f"\nRÉSULTAT : {len(OK)} OK, {len(KO)} échec(s)")
for nom, info in KO:
    print("   -", nom, "|", str(info)[:500])
sys.exit(1 if KO else 0)
