# -*- coding: utf-8 -*-
"""Chaque import d'un fichier du dépôt VERS le dépôt aboutit à un fichier — et plus rien n'importe Streamlit.

Pourquoi (28/12/2026, migration vers le seul site, étape 3) : en retirant l'application Streamlit, une suite
(``tests/test_api_web_enrobage.py``) gardait, sous un ``try``, l'import de l'écran retiré ; elle sautait alors EN SILENCE
vingt-cinq contrôles et restait verte. Ni ruff ni la batterie ne le voient : l'import raté est attrapé. Cette suite lit
donc l'arbre de syntaxe de chaque fichier Python suivi et vérifie, sans rien exécuter :

  1. un ``import a.b`` ou ``from a.b import c`` dont ``a`` est un paquet ou un module du dépôt mène à un fichier :
     ``a/b.py`` ou le paquet ``a/b/`` ; et, quand ``a/b`` est un paquet, ``c`` en est un fichier, un sous-paquet ou un nom
     que son ``__init__.py`` pose (les imports relatifs aussi ; les imports sous ``try``, ``if``, fonction aussi) ;
  2. aucun fichier suivi n'importe ``streamlit`` (les sondes de pureté, qui le REFUSENT dans un sous-processus, l'écrivent
     dans un texte : ce ne sont pas des imports du fichier) ;
  3. le contrôle sait rougir, sur un petit dépôt fabriqué : module retiré, nom absent du paquet, import relatif, import
     sous ``try`` — et il se tait sur ce qui est juste.

Les racines d'un fichier : la racine du dépôt, son propre dossier (un script lancé par son chemin) et ``tests/`` pour un
fichier des tests. Un nom qui n'est sous aucune racine est une bibliothèque (standard ou installée) : hors sujet ici.

    python3 tests/test_imports_resolus.py
"""
import ast
import os
import shutil
import subprocess
import sys
import tempfile
import warnings

RACINE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

OK, KO = [], []


def chk(nom, cond, info=""):
    (OK if cond else KO).append((nom, info))
    print(("OK   " if cond else "KO   ") + nom + ("" if cond else f"  | {str(info)[:400]}"))


def sorte(racine, chemin):
    """« paquet » (un dossier qui porte du code Python — un dossier réduit à son cache n'en est pas un), « module »
    (un fichier .py) ou None."""
    p = os.path.join(racine, *chemin)
    if os.path.isfile(p + ".py"):
        return "module"
    if os.path.isdir(p) and any(n.endswith(".py") for _, _, noms in os.walk(p) for n in noms):
        return "paquet"
    return None


def noms_poses(fichier):
    """Les noms qu'un ``__init__.py`` pose à son niveau (définitions, affectations, imports)."""
    if not os.path.isfile(fichier):
        return set()
    with open(fichier, encoding="utf-8") as fh:
        arbre = ast.parse(fh.read(), fichier)
    noms = set()
    for x in ast.walk(arbre):
        if isinstance(x, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            noms.add(x.name)
        elif isinstance(x, ast.Name) and isinstance(x.ctx, ast.Store):
            noms.add(x.id)
        elif isinstance(x, (ast.Import, ast.ImportFrom)):
            noms.update((a.asname or a.name).split(".")[0] for a in x.names)
    return noms


def imports_d_un_fichier(racine, f):
    """(imports cassés, imports de streamlit) du fichier ``f`` (chemin relatif à ``racine``) : des triplets
    (fichier, ligne, cible)."""
    with open(os.path.join(racine, f), encoding="utf-8") as fh:
        texte = fh.read()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", SyntaxWarning)
        arbre = ast.parse(texte, f)
    ici = os.path.dirname(f)
    racines = [racine, os.path.join(racine, ici)] + ([os.path.join(racine, "tests")] if f.startswith("tests/") else [])
    casses, streamlit = [], []
    for n in ast.walk(arbre):
        if isinstance(n, ast.Import):
            cibles = [(a.name.split("."), [], racines) for a in n.names]
        elif isinstance(n, ast.ImportFrom) and n.level:
            base = ici.split("/") if ici else []
            base = base[:len(base) - (n.level - 1)]
            cibles = [(base + (n.module.split(".") if n.module else []), [a.name for a in n.names], [racine])]
        elif isinstance(n, ast.ImportFrom):
            cibles = [(n.module.split("."), [a.name for a in n.names], racines)]
        else:
            continue
        for chemin, noms, ou in cibles:
            if chemin[:1] == ["streamlit"]:
                streamlit.append((f, n.lineno, ".".join(chemin)))
            r = next((r for r in ou if chemin and sorte(r, chemin[:1])), None)
            if r is None:
                if isinstance(n, ast.ImportFrom) and n.level:
                    casses.append((f, n.lineno, "." * n.level + ".".join(chemin)))
                continue                                                # une bibliothèque : hors sujet
            s = sorte(r, chemin)
            if s is None:
                casses.append((f, n.lineno, ".".join(chemin)))
            elif s == "paquet":
                poses = noms_poses(os.path.join(r, *chemin, "__init__.py"))
                casses += [(f, n.lineno, ".".join(chemin) + " → " + nom) for nom in noms
                           if nom != "*" and nom not in poses and "__getattr__" not in poses and not sorte(r, chemin + [nom])]
    return casses, streamlit


def releve(racine, fichiers):
    casses, streamlit = [], []
    for f in fichiers:
        c, s = imports_d_un_fichier(racine, f)
        casses += c
        streamlit += s
    return casses, streamlit


# =================================================================== 1 et 2. le dépôt
print("=== 1 et 2. Chaque import du dépôt vers le dépôt aboutit ; plus rien n'importe Streamlit")
SUIVIS = [f for f in subprocess.run(["git", "ls-files", "*.py"], cwd=RACINE, capture_output=True, text=True, check=True).stdout.split("\n") if f]
casses, streamlit = releve(RACINE, SUIVIS)
chk(f"{len(SUIVIS)} fichiers Python suivis : au moins 900, dont les suites, le site, les outils (le relevé n'est pas vide)",
    len(SUIVIS) >= 900 and "api_web/routeur.py" in SUIVIS and "tests/test_imports_resolus.py" in SUIVIS and "lancer_tests.py" in SUIVIS)
chk("chaque import d'un fichier suivi vers un paquet ou un module du dépôt mène à un fichier (même sous un « try » : un import raté "
    "attrapé fait sauter des contrôles en silence)", not casses, casses)
chk("aucun fichier suivi n'importe streamlit : l'application est retirée (27/12/2026), et aucune suite ne peut plus dépendre d'elle",
    not streamlit, streamlit)

# =================================================================== 3. le contrôle sait rougir
print("\n=== 3. Le contrôle sait rougir (petit dépôt fabriqué)")
TMP = tempfile.mkdtemp(prefix="imports_")
FAUX = {
    "pkg/__init__.py": "from pkg.a import f as pose\nCONSTANTE = 1\n",
    "pkg/a.py": "def f():\n    return 1\n",
    "pkg/sous/__init__.py": "",
    "pkg/sous/b.py": "from . import voisin_absent\nfrom .. import a\nfrom ..a import f\nfrom . import b\n",
    "seul/c.py": "import json\nimport numpy\n",                                   # « seul » : un paquet sans __init__.py
    "tests/aide.py": "X = 1\n",
    "tests/test_juste.py": "import os\nfrom pkg import a, pose, CONSTANTE, sous\nimport pkg.sous.b\nfrom seul import c\nfrom aide import X\nimport aide\n"
                           "import bibliotheque_inconnue\n",
    "tests/test_casse.py": "try:\n    from pkg import retire\nexcept Exception:\n    retire = None\n\n\ndef g():\n    import pkg.absent\n"
                           "    from pkg.sous import rien\n    import streamlit\n    from streamlit.testing.v1 import AppTest\n",
    "outils/script.py": "import voisin\nfrom tests import aide\n",
    "outils/voisin.py": "",
}
try:
    for f, texte in FAUX.items():
        os.makedirs(os.path.dirname(os.path.join(TMP, f)), exist_ok=True)
        with open(os.path.join(TMP, f), "w", encoding="utf-8") as fh:
            fh.write(texte)
    os.makedirs(os.path.join(TMP, "pkg", "fantome", "__pycache__"))               # un dossier réduit à son cache n'est pas un paquet
    with open(os.path.join(TMP, "pkg", "fantome", "__pycache__", "x.cpython-312.pyc"), "wb") as fh:
        fh.write(b"\0")
    with open(os.path.join(TMP, "tests", "test_fantome.py"), "w", encoding="utf-8") as fh:
        fh.write("from pkg import fantome\n")
    casses, streamlit = releve(TMP, sorted(FAUX) + ["tests/test_fantome.py"])
    chk("les imports justes se taisent : module, nom posé par __init__, constante, sous-paquet, paquet sans __init__, aide des tests, "
        "voisin du script, imports relatifs (. et ..), bibliothèque inconnue",
        not [c for c in casses if c[0] in ("tests/test_juste.py", "seul/c.py", "outils/script.py", "pkg/__init__.py")]
        and len([c for c in casses if c[0] == "pkg/sous/b.py"]) == 1, casses)
    chk("les imports cassés sont NOMMÉS, ligne comprise : le module retiré sous « try », le sous-module absent dans une fonction, le nom "
        "absent d'un sous-paquet, l'import relatif d'un voisin absent, le paquet réduit à son cache",
        sorted(casses) == [("pkg/sous/b.py", 1, "pkg.sous → voisin_absent"), ("tests/test_casse.py", 2, "pkg → retire"),
                           ("tests/test_casse.py", 8, "pkg.absent"), ("tests/test_casse.py", 9, "pkg.sous → rien"),
                           ("tests/test_fantome.py", 1, "pkg → fantome")], casses)
    chk("les deux imports de streamlit sont vus (le module et son outil de test)",
        streamlit == [("tests/test_casse.py", 10, "streamlit"), ("tests/test_casse.py", 11, "streamlit.testing.v1")], streamlit)
finally:
    shutil.rmtree(TMP, ignore_errors=True)

print(f"\nRÉSULTAT : {len(OK)} OK, {len(KO)} échec(s)")
for nom, info in KO:
    print("   -", nom, "|", str(info)[:400])
sys.exit(1 if KO else 0)
