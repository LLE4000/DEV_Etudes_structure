# -*- coding: utf-8 -*-
"""LE CLIQUET DES TRONCATURES des notes (lot DH, étape 3, P5 ; décision D7 du chef de lot du 17/12/2026).

Un texte que le site compose lui-même ne prend jamais « … » : il se replie (``Doc.wrap``, ``riche.envelopper`` : LA
règle des coupures, ``ndc_pdf/coupures.py``). La troncature (``ndc_pdf.kit.fit`` et ``Doc.fit``, ``riche.ajuster``) reste
RÉSERVÉE à l'exception nommée — un champ LIBRE d'identification (projet, partie, chantier, nom du cas) abrégé dans un
cartouche et écrit en entier sur la page 1 (décision D6). Les sites qui tronquaient dans le corpus des notes replient
désormais chez leur appelant ; les autres appels restent, RECENSÉS ici : une liste, par FICHIER, qui ne fait que
rétrécir.

Un appel qui peut tronquer, c'est (lu dans le code, par l'arbre syntaxique — pas par une recherche de texte) :
- ``….fit(…)`` : ``Doc.fit``, ``kit.fit`` et leurs relais (``feuille.Ecriture.fit``) ;
- ``riche.ajuster(…)`` ;
- ``riche.texte(…)`` avec une largeur (elle appelle ``riche.ajuster``), et les enveloppes ``….rt(…, width=…)`` des
  notes qui la lui passent.

ROUGE : un fichier qui en a plus que la liste (un appel nouveau : replier chez l'appelant, ou, pour un champ libre du
cartouche, le dire ici) ; un fichier qui en a moins (la liste rétrécit avec lui, dans le même commit) ; une liste qui a
GRANDI depuis le commit qui l'a créée (lue par git).

    /usr/bin/python3.12 tests/test_troncatures.py
"""
import ast
import os
import subprocess
import sys
import warnings

RACINE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.chdir(RACINE)
ICI = os.path.relpath(os.path.abspath(__file__), RACINE).replace(os.sep, "/")

OK, KO = [], []


def chk(nom, cond, info=""):
    (OK if cond else KO).append((nom, info))
    print(("  OK    " if cond else "  ECHEC ") + nom + (f"   [{str(info)[:1200]}]" if info and not cond else ""))


# les dossiers qui ne font pas les notes du site (les suites, la doc, l'écran, les caches)
HORS = {"tests", "docs", "site", "node_modules", ".git", "__pycache__", ".temoin_tests", ".wrangler", ".ruff_cache"}

# LA LISTE : {fichier: appels qui peuvent tronquer} — mesurée le 18/12/2026 après le repli des sites qui tronquaient au
# corpus (kv_rows du kit, titre des fondations de grue, ligne des charges du plancher, garde du SAF, tableau du Prix des
# grues, « — gouverne » et cartouche du garde-corps) ; elle ne fait que RÉTRÉCIR
APPELS = {
    "acier/assemblages/poutre_poutre/doubles_cornieres/note.py": 8,
    "acier/assemblages/poutre_poutre/eclisses/note.py": 2,
    "acier/assemblages/poutre_poutre/plat_ame/note.py": 9,
    "acier/corniere/note.py": 11,
    "acier/corniere/note_a3_textes.py": 4,
    "acier/garde_corps/note.py": 9,
    "acier/note_a3/cartouche.py": 2,
    "acier/note_a3/feuille.py": 1,
    "acier/note_a3/recapitulatif.py": 2,
    "acier/rapport_projet.py": 1,
    "acier/soudures/note_a3_textes.py": 4,
    "api_web/biblio_sections_note.py": 1,
    "api_web/note_fondation_grue.py": 8,
    "api_web/note_poutre.py": 1,
    "api_web/note_profil_page.py": 4,
    "api_web/note_saf.py": 2,
    "api_web/prix_grues_rapport.py": 2,
    "bois/poutre/note.py": 1,
    "ndc_pdf/kit.py": 2,
    "ndc_pdf/riche.py": 1,
    "ndc_pdf/styles.py": 4,
    "plancher/charges/note.py": 9,
}


def _alias_riche(arbre, chemin):
    """Les noms sous lesquels un fichier importe ``ndc_pdf.riche`` (« RI »…) ; dans ``ndc_pdf/riche.py`` lui-même, ses
    fonctions s'appellent par leur nom."""
    noms = set()
    for n in ast.walk(arbre):
        if isinstance(n, ast.ImportFrom):
            mod = n.module or ""
            for a in n.names:
                if a.name == "riche" and (mod == "ndc_pdf" or (n.level and chemin.startswith("ndc_pdf/"))):
                    noms.add(a.asname or "riche")
        elif isinstance(n, ast.Import):
            for a in n.names:
                if a.name == "ndc_pdf.riche" and a.asname:
                    noms.add(a.asname)
    return noms


def _avec_largeur(appel, positionnels):
    """L'appel passe-t-il une largeur (le mot-clé ``width``, qui n'est pas None ; ou au moins ``positionnels`` arguments
    de position) ?"""
    for k in appel.keywords:
        if k.arg == "width":
            return not (isinstance(k.value, ast.Constant) and k.value.value is None)
    return len(appel.args) >= positionnels


def appels_source(source, chemin=""):
    """Le nombre d'appels qui peuvent tronquer dans un source Python (``chemin`` : son chemin dans le dépôt)."""
    with warnings.catch_warnings():                     # (une séquence d'échappement d'un autre fichier n'est pas l'affaire)
        warnings.simplefilter("ignore", SyntaxWarning)
        arbre = ast.parse(source)
    riche = _alias_riche(arbre, chemin)
    dans_riche = chemin == "ndc_pdf/riche.py"
    n = 0
    for c in ast.walk(arbre):
        if not isinstance(c, ast.Call):
            continue
        f = c.func
        if isinstance(f, ast.Attribute):
            nom = f.attr
            du_riche = isinstance(f.value, ast.Name) and f.value.id in riche
        elif isinstance(f, ast.Name):
            nom, du_riche = f.id, dans_riche
        else:
            continue
        if nom == "fit" and isinstance(f, ast.Attribute):
            n += 1
        elif nom == "ajuster" and du_riche:
            n += 1
        elif nom == "texte" and du_riche and _avec_largeur(c, 10):
            n += 1
        elif nom == "rt" and isinstance(f, ast.Attribute) and _avec_largeur(c, 10**6):
            n += 1
    return n


def releve():
    """{fichier: appels} de tout le dépôt (hors des dossiers qui ne font pas les notes)."""
    out = {}
    for d, ds, fs in os.walk(RACINE):
        ds[:] = sorted(x for x in ds if x not in HORS and not x.startswith(".cache"))
        for f in sorted(fs):
            if not f.endswith(".py"):
                continue
            chemin = os.path.relpath(os.path.join(d, f), RACINE).replace(os.sep, "/")
            with open(os.path.join(d, f), encoding="utf-8") as fh:
                n = appels_source(fh.read(), chemin)
            if n:
                out[chemin] = n
    return out


def a_la_creation():
    """La liste ``APPELS`` telle que le commit qui a CRÉÉ ce fichier l'a versée (git) ; None : pas encore versée."""
    try:
        p = subprocess.run(["git", "log", "--diff-filter=A", "--format=%H", "--", ICI], cwd=RACINE, capture_output=True,
                           text=True, timeout=30)
        h = [x for x in p.stdout.split() if x.strip()]
        if p.returncode != 0 or not h:
            return None
        q = subprocess.run(["git", "show", f"{h[0]}:{ICI}"], cwd=RACINE, capture_output=True, text=True, timeout=30)
        if q.returncode != 0:
            return None
        for n in ast.parse(q.stdout).body:
            if isinstance(n, ast.Assign) and any(isinstance(t, ast.Name) and t.id == "APPELS" for t in n.targets):
                return ast.literal_eval(n.value)
    except (OSError, ValueError, SyntaxError, subprocess.SubprocessError):
        return None
    return None


# ------------------------------------------------------------------ le lecteur lui-même (sans le dépôt)
ESSAIS = [
    ("d.fit(t, f, 8, 30)", "", 1),
    ("self._d.fit(unites(s), *a, **k)", "", 1),
    ("K.fit(nom, police, 14, w, mot=True)", "", 1),
    ("from ndc_pdf import riche as RI\nRI.ajuster(s, f, 8, ms, 40)", "", 1),
    ("from ndc_pdf import riche as RI\nRI.texte(d, x, y, s, f, 8, c, ms, 'left', 40)", "", 1),
    ("from ndc_pdf import riche as RI\nRI.texte(d, x, y, s, f, 8, c, ms, width=40)", "", 1),
    ("from ndc_pdf import riche as RI\nRI.texte(d, x, y, s, f, 8, c, ms)", "", 0),
    ("from ndc_pdf import riche as RI\nRI.texte(d, x, y, s, f, 8, c, ms, width=None)", "", 0),
    ("self.rt(d, x, y, t2, 8, S.ink, width=xr - x - 6)", "", 1),
    ("self.rt(d, x, y, t2, 8, S.ink)", "", 0),
    ("from acier.corniere import schemas as SC\nSC.ajuster(construire, (1, 2), 12, 9)", "", 0),
    ("def ajuster(s):\n    return ajuster(s)", "ndc_pdf/riche.py", 1),
    ("def fit(s):\n    return s", "", 0),
]
faux = [(src, att, appels_source(src, ch)) for src, ch, att in ESSAIS if appels_source(src, ch) != att]
chk(f"le lecteur des appels : {len(ESSAIS)} sources d'essai, chacune lue comme attendu (un appel de Doc.fit, de "
    "kit.fit, d'un relais, de riche.ajuster, de riche.texte avec une largeur, d'une enveloppe rt avec width — et ni "
    "riche.texte sans largeur, ni l'ajuster d'un autre module, ni une définition)", not faux, faux)

# ------------------------------------------------------------------ le dépôt
R = releve()
print(f"        {sum(R.values())} appels qui peuvent tronquer dans {len(R)} fichiers")
for f_, n_ in sorted(R.items()):
    print(f"          {n_:3d}  {f_}")
nouveaux = sorted((f_, n_, APPELS.get(f_, 0)) for f_, n_ in R.items() if n_ > APPELS.get(f_, 0))
chk(f"aucun appel nouveau qui peut tronquer ({sum(R.values())} appels, {sum(APPELS.values())} à la liste) — un texte "
    "composé par le site se replie chez son appelant", not nouveaux, nouveaux)
retires = sorted((f_, R.get(f_, 0), n_) for f_, n_ in APPELS.items() if R.get(f_, 0) < n_)
chk("chaque appel de la liste existe encore (un appel retiré la fait rétrécir, dans le même commit)", not retires, retires)
orig = a_la_creation()
if orig is None:
    print("        (la liste n'est pas encore versée : le contrôle « elle ne grandit pas » attend son commit)")
else:
    grandi = sorted((f_, n_, orig.get(f_, 0)) for f_, n_ in APPELS.items() if n_ > orig.get(f_, 0))
    chk(f"la liste n'a pas grandi depuis sa création (git : {sum(orig.values())} appels dans {len(orig)} fichiers)",
        not grandi, grandi)

# ------------------------------------------------------------------ mutation : un appel nouveau rougit
SOURCE_MUTEE = "from ndc_pdf.kit import Doc\n\ndef titre(d, t):\n    return d.fit(t, 'Carlito', 8, 120)\n"
R_m = dict(R)
R_m["api_web/note_mutee.py"] = appels_source(SOURCE_MUTEE, "api_web/note_mutee.py")
nouveaux_m = [(f_, n_) for f_, n_ in R_m.items() if n_ > APPELS.get(f_, 0)]
chk(f"mutation — un fichier qui tronque un titre par d.fit : le cliquet rougit ({nouveaux_m[:2]})",
    ("api_web/note_mutee.py", 1) in nouveaux_m, nouveaux_m)

print(f"\nRÉSULTAT : {len(OK)} OK, {len(KO)} échec(s)")
for nom, info in KO:
    print("  ÉCHEC :", nom, "|", str(info)[:600])
sys.exit(1 if KO else 0)
