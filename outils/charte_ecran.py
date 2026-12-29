# -*- coding: utf-8 -*-
"""La CHARTE DE L'ÉCRAN : une famille, une graisse et une taille de police ne s'écrivent qu'à UN endroit — les jetons de
``site/web/css/charte.css`` (migration vers le seul site, étape 4, livraison 4-C ; ``docs/site/CHARTE_GRAPHIQUE.md``).

Ce que fait cet outil :

    /usr/bin/python3.12 outils/charte_ecran.py                     # le relevé : les jetons, leurs emplois, les écarts
    /usr/bin/python3.12 outils/charte_ecran.py --prouver <commit>  # les feuilles d'aujourd'hui, une fois chaque jeton
                                                                   # remplacé par sa valeur, sont celles du commit
    /usr/bin/python3.12 outils/charte_ecran.py --registre          # réécrit le registre des écarts (il ne grandit pas)

- LE LECTEUR (``declarations``) rend, dans l'ordre d'une feuille, chaque déclaration avec son contexte (les règles @ qui
  l'entourent), son sélecteur, sa propriété, sa valeur et sa place dans le fichier. Les commentaires sont lus comme des
  blancs de même longueur : une place lue vaut dans le fichier.
- LES JETONS de la typographie sont les propriétés ``--font…``, ``--g-…`` (graisses) et ``--t-…`` (tailles) que la règle
  ``:root`` de la charte définit. Ils ne dépendent ni du thème ni de l'écran : aucune autre règle ne les redéfinit
  (``fautes_jetons``), et remplacer ``var(--t-texte)`` par sa valeur est donc EXACT.
- UN ÉCART est une famille, une graisse ou une taille écrite en dur : hors de la charte, ou dans une règle de la charte
  qui n'est pas la définition d'un jeton. Le registre (``tests/donnees/registres/charte_ecran.json``) les compte, feuille
  par feuille ; ``tests/test_charte_ecran.py`` refuse qu'il grandisse.
- LA PREUVE (``prouver``) : pour chaque feuille, les DÉCLARATIONS d'aujourd'hui — le contexte, le sélecteur, la
  propriété, la valeur où chaque ``var(--jeton)`` de la typographie est remplacé par la valeur du jeton — sont celles
  d'avant, une à une et dans l'ordre (la charte reçoit en plus les définitions des jetons nouveaux, mises à part). Un
  commentaire peut changer ; une règle, non. Elle vaut pour tous les états de l'écran, y compris ceux qu'aucun parcours
  n'affiche. ``memes_textes`` ajoute un constat plus fort, feuille par feuille : le même texte à l'octet.
"""
import json
import os
import re
import subprocess
import sys

RACINE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CSS = os.path.join("site", "web", "css")
CHARTE = "charte.css"
REGISTRE = os.path.join("tests", "donnees", "registres", "charte_ecran.json")
# les propriétés de la typographie que la charte gouverne, et le préfixe des jetons de chacune
GOUVERNEES = {"font-family": ("--font",), "font-weight": ("--g-",), "font-size": ("--t-",)}
PREFIXES = ("--font", "--g-", "--t-")
# ce qu'une valeur peut être sans rien écrire en dur : hériter, ou revenir à la valeur de départ
NEUTRES = ("inherit", "initial", "unset", "normal")
# un raccourci « font: » écrit tout en jetons : la graisse (facultative), la taille, la famille ; l'interligne reste libre
_RACCOURCI = re.compile(r"(?:var\(--g-[\w-]+\)\s+)?var\(--t-[\w-]+\)(?:\s*/\s*[\d.]+)?\s+var\(--font[\w-]*\)")


# ------------------------------------------------------------------ le lecteur
def sans_commentaires(css: str) -> str:
    """La feuille, chaque commentaire remplacé par des blancs (les retours à la ligne gardés) : même longueur."""
    out, i, n = [], 0, len(css)
    while i < n:
        c = css[i]
        if c in "\"'":
            j = i + 1
            while j < n and css[j] != c:
                j += 2 if css[j] == "\\" else 1
            out.append(css[i:j + 1])
            i = j + 1
        elif css.startswith("/*", i):
            j = css.find("*/", i + 2)
            j = n if j < 0 else j + 2
            out.append(re.sub(r"[^\n]", " ", css[i:j]))
            i = j
        else:
            out.append(c)
            i += 1
    return "".join(out)


def _fin(css: str, i: int, arrets: str) -> int:
    """La place du premier des ``arrets`` à partir de ``i``, hors chaînes et hors parenthèses (len(css) si aucun)."""
    n, quote, prof = len(css), None, 0
    while i < n:
        c = css[i]
        if quote:
            if c == "\\":
                i += 1
            elif c == quote:
                quote = None
        elif c in "\"'":
            quote = c
        elif c == "(":
            prof += 1
        elif c == ")":
            prof -= 1
        elif prof == 0 and c in arrets:
            return i
        i += 1
    return n


def declarations(css: str) -> list:
    """Les déclarations d'une feuille, dans l'ordre : des dictionnaires ``contexte`` (les règles @ qui entourent),
    ``selecteur``, ``propriete``, ``valeur`` (blancs réduits), ``debut`` et ``fin`` (la place de la valeur dans le
    fichier, « !important » compris), ``ligne``."""
    nu = sans_commentaires(css)
    n, res = len(nu), []

    def bloc(i: int, contexte: tuple) -> int:
        while i < n:
            j = _fin(nu, i, "{};")
            if j >= n:
                return n
            prelude = " ".join(nu[i:j].split())
            if nu[j] == "}":
                return j + 1
            if nu[j] == ";":                      # une instruction sans bloc (@import, @charset…) : lue, pour être comparée
                if prelude:
                    res.append({"contexte": contexte, "selecteur": prelude, "propriete": "", "valeur": "",
                                "debut": j, "fin": j, "ligne": nu.count("\n", 0, j) + 1})
                i = j + 1
                continue
            if re.match(r"@(media|supports|layer|container|keyframes|-webkit-keyframes)\b", prelude):
                i = bloc(j + 1, contexte + (prelude,))
                continue
            k = _fin(nu, j + 1, "{}")             # un bloc de déclarations
            if k < n and nu[k] == "{":
                raise ValueError(f"un bloc dans le bloc de « {prelude} » (ligne {nu.count(chr(10), 0, k) + 1}) : "
                                 "le lecteur ne lit pas les règles imbriquées")
            p = j + 1
            while p < k:
                q = min(_fin(nu, p, ";"), k)
                morceau = nu[p:q]
                if morceau.strip():
                    deux = morceau.find(":")
                    if deux < 0:
                        raise ValueError(f"déclaration sans « : » dans « {prelude} » : {morceau.strip()[:60]!r}")
                    brut = morceau[deux + 1:]
                    debut = p + deux + 1 + (len(brut) - len(brut.lstrip()))
                    fin = p + deux + 1 + len(brut.rstrip())
                    res.append({"contexte": contexte, "selecteur": prelude, "propriete": morceau[:deux].strip(),
                                "valeur": " ".join(brut.split()), "debut": debut, "fin": fin,
                                "ligne": nu.count("\n", 0, p + len(morceau) - len(morceau.lstrip())) + 1})
                p = q + 1
            i = k + 1
        return n

    bloc(0, ())
    return res


def feuilles(racine: str = RACINE) -> list:
    """Les feuilles du site (chemins relatifs à site/web/css, la charte d'abord)."""
    base = os.path.join(racine, CSS)
    noms = sorted(os.path.relpath(os.path.join(dp, f), base).replace(os.sep, "/")
                  for dp, _dn, fn in os.walk(base) for f in fn if f.endswith(".css"))
    return [CHARTE] + [x for x in noms if x != CHARTE]


def lire(nom: str, racine: str = RACINE) -> str:
    with open(os.path.join(racine, CSS, nom), encoding="utf-8") as f:
        return f.read()


# ------------------------------------------------------------------ les jetons
def est_jeton(propriete: str) -> bool:
    return propriete.startswith(PREFIXES)


def jetons(charte: str) -> dict:
    """{nom: valeur} des jetons de la typographie : ceux que la règle ``:root`` de la charte définit."""
    return {d["propriete"]: d["valeur"] for d in declarations(charte)
            if d["selecteur"] == ":root" and not d["contexte"] and est_jeton(d["propriete"])}


def fautes_jetons(textes: dict) -> list:
    """Ce qui rendrait le remplacement d'un jeton par sa valeur INEXACT : un jeton défini deux fois, défini ailleurs que
    dans ``:root`` de la charte, défini à partir d'un autre jeton ; un jeton employé que la charte ne définit pas."""
    fautes, connus, vus = [], jetons(textes[CHARTE]), set()
    for nom, texte in textes.items():
        for d in declarations(texte):
            if est_jeton(d["propriete"]):
                ici = f"{nom}:{d['ligne']}"
                if nom != CHARTE or d["selecteur"] != ":root" or d["contexte"]:
                    fautes.append(f"{ici} : le jeton {d['propriete']} est défini hors de la règle :root de la charte")
                elif d["propriete"] in vus:
                    fautes.append(f"{ici} : le jeton {d['propriete']} est défini deux fois")
                vus.add(d["propriete"])
                if "var(" in d["valeur"]:
                    fautes.append(f"{ici} : le jeton {d['propriete']} est défini à partir d'un autre ({d['valeur']})")
            for j in re.findall(r"var\(\s*(--[\w-]+)", d["valeur"]):
                if est_jeton(j) and j not in connus:
                    fautes.append(f"{nom}:{d['ligne']} : var({j}) nomme un jeton que la charte ne définit pas")
    return fautes


_VAR = re.compile(r"var\(\s*(--[\w-]+)\s*\)")


def resolue(texte: str, valeurs: dict) -> str:
    """Le texte, chaque ``var(--jeton)`` de la typographie remplacé par la valeur du jeton."""
    return _VAR.sub(lambda m: valeurs[m.group(1)] if m.group(1) in valeurs else m.group(0), texte)


# ------------------------------------------------------------------ les écarts
def en_dur(d: dict) -> bool:
    """Vrai si la déclaration écrit EN DUR une famille, une graisse ou une taille que la charte gouverne. Ne sont pas en
    dur : la définition d'un jeton, une valeur qui n'est QUE des jetons de la bonne sorte (avec « !important »), une
    valeur neutre (``inherit``…), un raccourci ``font:`` écrit tout en jetons (``_RACCOURCI``), et les descripteurs
    d'une règle ``@font-face`` (ils décrivent un fichier)."""
    if d["selecteur"].startswith("@font-face"):
        return False
    p, v = d["propriete"], re.sub(r"\s*!important$", "", d["valeur"])
    if p == "font":
        return v not in NEUTRES and not _RACCOURCI.fullmatch(v)
    if p not in GOUVERNEES:
        return False
    if v in NEUTRES and not (p == "font-weight" and v == "normal"):
        return False
    m = _VAR.fullmatch(v)
    return not (m and m.group(1).startswith(GOUVERNEES[p]))


def ecarts(textes: dict) -> dict:
    """{feuille: {« sélecteur { propriété: valeur } »: nombre}} — chaque écriture en dur, le contexte @ en tête."""
    res = {}
    for nom, texte in textes.items():
        for d in declarations(texte):
            if en_dur(d):
                cle = (" ".join(d["contexte"]) + " " if d["contexte"] else "") + f"{d['selecteur']} {{ {d['propriete']}: {d['valeur']} }}"
                res.setdefault(nom, {})
                res[nom][cle] = res[nom].get(cle, 0) + 1
    return res


def emplois(textes: dict) -> dict:
    """{jeton: nombre d'emplois} dans toutes les feuilles (les jetons jamais employés y sont, à zéro)."""
    res = {j: 0 for j in jetons(textes[CHARTE])}
    for texte in textes.values():
        for d in declarations(texte):
            for j in _VAR.findall(d["valeur"]):
                if j in res:
                    res[j] += 1
    return res


# ------------------------------------------------------------------ la preuve
def _du_commit(commit: str, nom: str, racine: str):
    r = subprocess.run(["git", "show", f"{commit}:{CSS.replace(os.sep, '/')}/{nom}"], cwd=racine, capture_output=True)
    return r.stdout.decode("utf-8") if r.returncode == 0 else None


def _cle(d: dict, valeurs: dict) -> tuple:
    return (d["contexte"], d["selecteur"], d["propriete"], resolue(d["valeur"], valeurs))


def prouver(avant: dict, apres: dict) -> list:
    """Les différences entre deux états des feuilles ({nom: texte}), une fois chaque jeton de la typographie remplacé par
    sa valeur (celle de SON état) — une liste vide dit : rien de ce que le navigateur applique n'a changé.

    Ce sont les DÉCLARATIONS qui sont comparées, une à une et dans l'ordre : le contexte, le sélecteur, la propriété, la
    valeur résolue. Un commentaire peut changer ; une règle, non. Dans la charte, les définitions des jetons NOUVEAUX
    sont mises à part (un jeton qui existait garde sa valeur, et sa place)."""
    diffs = [f"jetons d'après : {f}" for f in fautes_jetons(apres)]
    v_avant, v_apres = jetons(avant.get(CHARTE, "")), jetons(apres[CHARTE])
    for nom in sorted(set(avant) | set(apres)):
        if nom not in avant or nom not in apres:
            diffs.append(f"{nom} : la feuille {'naît' if nom not in avant else 'part'}")
            continue
        da = [_cle(d, v_avant) for d in declarations(avant[nom])]
        db = [_cle(d, v_apres) for d in declarations(apres[nom])
              if not (nom == CHARTE and est_jeton(d["propriete"]) and d["propriete"] not in v_avant)]
        if da != db:
            i = next((k for k, (x, y) in enumerate(zip(da, db)) if x != y), min(len(da), len(db)))
            diffs.append(f"{nom} : les déclarations résolues diffèrent au rang {i + 1} : "
                         f"{da[i] if i < len(da) else '(fin)'} → {db[i] if i < len(db) else '(fin)'}")
    return diffs


def memes_textes(avant: dict, apres: dict) -> list:
    """Les feuilles, hors la charte, dont le TEXTE résolu est celui d'avant à l'octet (commentaires compris) : un constat
    plus fort que la preuve, vrai tant que seul le passage aux jetons a touché la feuille."""
    v_avant, v_apres = jetons(avant.get(CHARTE, "")), jetons(apres[CHARTE])
    return sorted(nom for nom in apres if nom != CHARTE and nom in avant
                  and resolue(avant[nom], v_avant) == resolue(apres[nom], v_apres))


# ------------------------------------------------------------------ le registre
def lire_registre(racine: str = RACINE) -> dict:
    with open(os.path.join(racine, REGISTRE), encoding="utf-8") as f:
        return json.load(f)


def ecrire_registre(textes: dict, racine: str = RACINE, raison: str = "") -> str:
    """Réécrit le registre d'après les feuilles. Il ne peut que RÉTRÉCIR : une écriture en dur qui n'y était pas est
    refusée, sauf avec une raison écrite (``--raison``), gardée dans le registre."""
    neuf = ecarts(textes)
    chemin = os.path.join(racine, REGISTRE)
    ancien = lire_registre(racine) if os.path.exists(chemin) else None
    raisons = dict(ancien.get("raisons", {})) if ancien else {}
    if ancien is not None:
        nes = [f"{nom} · {cle}" for nom, d in sorted(neuf.items()) for cle, k in sorted(d.items())
               if k > ancien["ecarts"].get(nom, {}).get(cle, 0)]
        if nes and not raison:
            return "REFUSÉ : le registre grandirait de " + str(len(nes)) + " écriture(s) en dur — " + " ; ".join(nes[:5])
        for x in nes:
            raisons[x] = raison
    doc = {"lire": "outils/charte_ecran.py --registre : les familles, graisses et tailles de police écrites EN DUR dans "
                   "les feuilles du site, hors des jetons de la charte. Ce registre ne peut que rétrécir "
                   "(tests/test_charte_ecran.py) ; c'est la liste de travail du second temps de la livraison 4-C.",
           "total": sum(sum(d.values()) for d in neuf.values()),
           "raisons": {k: v for k, v in sorted(raisons.items()) if any(k == f"{n} · {c}" for n, d in neuf.items() for c in d)},
           "ecarts": {nom: dict(sorted(d.items())) for nom, d in sorted(neuf.items())}}
    with open(chemin, "w", encoding="utf-8") as f:
        json.dump(doc, f, ensure_ascii=False, indent=1)
        f.write("\n")
    return f"registre écrit : {doc['total']} écriture(s) en dur dans {len(neuf)} feuille(s)"


# ------------------------------------------------------------------ la ligne de commande
def main(argv: list) -> int:
    textes = {nom: lire(nom) for nom in feuilles()}
    if "--prouver" in argv:
        commit = argv[argv.index("--prouver") + 1]
        avant = {}
        for nom in sorted(set(feuilles()) | set(
                x[len(CSS) + 1:] for x in subprocess.run(["git", "ls-tree", "-r", "--name-only", commit, CSS.replace(os.sep, "/")],
                                                         cwd=RACINE, capture_output=True, text=True).stdout.split("\n") if x.endswith(".css"))):
            t = _du_commit(commit, nom, RACINE)
            if t is not None:
                avant[nom] = t
        diffs = prouver(avant, textes)
        for x in diffs:
            print("  DIFFÈRE  " + x)
        print(f"PREUVE face à {commit} : {len(textes)} feuilles, {sum(len(declarations(t)) for t in textes.values())} déclarations — "
              + ("identiques une fois les jetons remplacés par leur valeur" if not diffs else f"{len(diffs)} différence(s)")
              + f" ; {len(memes_textes(avant, textes))} feuille(s) sur {len(textes) - 1} hors la charte ont le même texte à l'octet")
        return 1 if diffs else 0
    if "--registre" in argv:
        raison = argv[argv.index("--raison") + 1] if "--raison" in argv else ""
        msg = ecrire_registre(textes, raison=raison)
        print(msg)
        return 1 if msg.startswith("REFUSÉ") else 0
    val, emp, ec = jetons(textes[CHARTE]), emplois(textes), ecarts(textes)
    print(f"{len(textes)} feuilles, {sum(len(declarations(t)) for t in textes.values())} déclarations")
    print(f"{len(val)} jetons de typographie, {sum(emp.values())} emplois :")
    for j, v in val.items():
        print(f"  {j:24s} {v:60.60s} ×{emp[j]}")
    print(f"{sum(sum(d.values()) for d in ec.values())} écriture(s) en dur, dans {len(ec)} feuille(s) :")
    for nom, d in sorted(ec.items(), key=lambda kv: -sum(kv[1].values())):
        print(f"  {sum(d.values()):5d}  {nom}")
    for f in fautes_jetons(textes):
        print("  FAUTE  " + f)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
