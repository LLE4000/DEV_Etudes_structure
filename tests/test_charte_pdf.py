# -*- coding: utf-8 -*-
"""LA CHARTE DES NOTES PDF : une police et une taille de rôle s'écrivent à UN endroit (migration, étape 4, livraison 4-D,
29/12/2026).

Pourquoi : le propriétaire veut pouvoir changer la police « pour les titres, les sous-titres et tout ça, partout », à un
seul endroit. Les notes PDF écrivaient 140 noms de police en dur dans 24 fichiers, et la même table de tailles en deux
exemplaires. Tout passe par ``ndc_pdf/charte.py`` ; cette suite garde le passage (``docs/site/CHARTE_GRAPHIQUE.md``) :

  1. LA CHARTE : chaque rôle nomme une police que les notes savent écrire (un fichier de ``fonts.FONTS``, ou une police
     de base du format PDF), chaque taille est un nombre de points, un nom n'y est défini qu'une fois, et le module ne
     lit rien d'autre (aucun import : toute note peut le lire) ;
  2. AUCUN NOM DE POLICE hors de la charte et de la table des fichiers de police — sauf les fichiers EXEMPTÉS du
     registre, chacun avec sa raison ;
  3. LES TABLES DE TAILLES lisent la charte : la planche A4, les notes A3, le bandeau de deux notes d'assemblages ;
  4. LES TAILLES ÉCRITES À L'APPEL (un nombre juste après une police, dans un fichier qui lit le paquet des notes) sont
     comptées fichier par fichier : le registre ne peut que rétrécir, et il dit vrai ;
  5. LE DOCUMENT dit vrai : chaque rôle et chaque taille de la charte y sont, avec leur valeur ;
  6. LA PREUVE sait voir : un nom remis en dur, une taille de plus à l'appel.

    python3 tests/test_charte_pdf.py              la suite
    python3 tests/test_charte_pdf.py --liste      chaque taille écrite à l'appel : fichier, ligne, valeur
    python3 tests/test_charte_pdf.py --registre   réécrit le registre (une taille de PLUS demande --raison "…")
"""
import ast
import json
import os
import subprocess
import sys

RACINE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, RACINE)
from ndc_pdf import charte as CHARTE
from ndc_pdf import fonts as FT

REGISTRE = os.path.join(RACINE, "tests", "donnees", "registres", "charte_pdf.json")
DOC = os.path.join(RACINE, "docs", "site", "CHARTE_GRAPHIQUE.md")
LA_CHARTE, LA_TABLE = "ndc_pdf/charte.py", "ndc_pdf/fonts.py"
# les polices de base du format PDF : elles s'écrivent sans fichier
BASE = {"Helvetica", "Helvetica-Bold", "Helvetica-Oblique", "Helvetica-BoldOblique", "Times-Roman", "Times-Bold", "Times-Italic",
        "Times-BoldItalic", "Courier", "Courier-Bold", "Courier-Oblique", "Courier-BoldOblique", "Symbol", "ZapfDingbats"}
POLICES = set(FT.FONTS) | BASE
# ce qui, dans un appel, EST une police : un rôle de la charte, un rôle du style d'une note, un nom local d'une police
ROLES_STYLE = {"f_b", "f_h", "f_v", "m_var", "m_rom", "m_res"}
NOMS_LOCAUX = {"BOLD", "POLICE", "POLICE_G", "POLICE_GRAS", "F", "FB"}
OK, KO, _LUS = [], [], {}


def chk(nom, cond, info=""):
    (OK if cond else KO).append((nom, info))
    print(("  OK  " if cond else "  KO  ") + nom + ("" if cond else f"  {str(info)[:700]}"))


def fichiers():
    """Les fichiers Python du dépôt, hors tests : ceux que git suit, et ceux qu'il ne suit pas encore."""
    sortie = subprocess.run(["git", "ls-files", "-co", "--exclude-standard", "*.py"], cwd=RACINE, capture_output=True, text=True, check=True).stdout
    return sorted(f for f in sortie.split("\n") if f and not f.startswith("tests/") and os.path.exists(os.path.join(RACINE, f)))


def lire(f):
    if f not in _LUS:
        with open(os.path.join(RACINE, f), encoding="utf-8") as h:
            _LUS[f] = h.read()
    return _LUS[f]


def noms_en_dur(source):
    """Les chaînes égales à un nom de police : ``[(ligne, nom)]``."""
    return sorted((n.lineno, n.value) for n in ast.walk(ast.parse(source))
                  if isinstance(n, ast.Constant) and isinstance(n.value, str) and n.value in POLICES)


def _est_police(n):
    if isinstance(n, ast.Attribute):
        return (isinstance(n.value, ast.Name) and n.value.id == "CHARTE") or n.attr in ROLES_STYLE
    if isinstance(n, ast.Name):
        return n.id in NOMS_LOCAUX
    return isinstance(n, ast.IfExp) and (_est_police(n.body) or _est_police(n.orelse))


def lit_les_notes(source):
    """Le fichier lit-il le paquet des notes ? (Sinon ses nombres ne sont pas des tailles de police d'une note.)"""
    for n in ast.walk(ast.parse(source)):
        if isinstance(n, ast.ImportFrom) and not n.level and (n.module or "").split(".")[0] == "ndc_pdf":
            return True
        if isinstance(n, ast.Import) and any(a.name.split(".")[0] == "ndc_pdf" for a in n.names):
            return True
    return False


def tailles_a_l_appel(source):
    """Les nombres écrits juste après une police dans un appel (``d.t(x, y, texte, CHARTE.GRAS, 8.6)``) :
    ``[(ligne, taille)]``."""
    return sorted((n.lineno, b.value) for n in ast.walk(ast.parse(source)) if isinstance(n, ast.Call)
                  for a, b in zip(n.args, n.args[1:])
                  if _est_police(a) and isinstance(b, ast.Constant) and isinstance(b.value, (int, float)) and not isinstance(b.value, bool))


def valeur_de(source, cible):
    """Ce qu'un fichier affecte au nom ``cible`` (au niveau du module ou d'une classe) : le texte de la valeur."""
    for n in ast.walk(ast.parse(source)):
        if isinstance(n, ast.Assign):
            t, v = n.targets[0], n.value
            if isinstance(t, ast.Name) and t.id == cible:
                return ast.unparse(v)
            if isinstance(t, ast.Tuple) and isinstance(v, ast.Tuple):
                for a, b in zip(t.elts, v.elts):
                    if isinstance(a, ast.Name) and a.id == cible:
                        return ast.unparse(b)
    return None


def releve():
    """``(noms, tailles)`` : par fichier, les noms de police en dur hors de la charte et de la table ; les tailles à l'appel
    des fichiers qui lisent le paquet des notes."""
    noms, tailles = {}, {}
    for f in fichiers():
        src = lire(f)
        if f not in (LA_CHARTE, LA_TABLE):
            n = noms_en_dur(src)
            if n:
                noms[f] = n
        if f.startswith("ndc_pdf/") or lit_les_notes(src):
            t = tailles_a_l_appel(src)
            if t:
                tailles[f] = t
    return noms, tailles


NOMS, LIGNES = releve()
TAILLES = {f: len(t) for f, t in LIGNES.items()}
with open(REGISTRE, encoding="utf-8") as _h:
    REG = json.load(_h)

if "--liste" in sys.argv:
    sys.exit(print("\n".join(f"{f}:{ligne}: {taille:g}" for f, t in sorted(LIGNES.items()) for ligne, taille in t)))
if "--registre" in sys.argv:
    raison = sys.argv[sys.argv.index("--raison") + 1] if "--raison" in sys.argv else None
    nes = sorted(f for f, n in TAILLES.items() if n > REG["tailles"].get(f, 0))
    if nes and not raison:
        sys.exit(f"REFUSÉ : des tailles à l'appel de PLUS dans {nes} — les nommer dans la charte, ou donner --raison \"…\"")
    REG["raisons"] = {f: r for f, r in REG.get("raisons", {}).items() if f in TAILLES}
    REG["raisons"].update({f: raison for f in nes})
    REG["tailles"], REG["total"] = dict(sorted(TAILLES.items())), sum(TAILLES.values())
    with open(REGISTRE, "w", encoding="utf-8") as _h:
        json.dump(REG, _h, ensure_ascii=False, indent=1)
        _h.write("\n")
    sys.exit(print(f"registre réécrit : {REG['total']} taille(s) à l'appel dans {len(TAILLES)} fichier(s)"))

# ------------------------------------------------------------------ 1. la charte
SRC = lire(LA_CHARTE)
ARBRE = ast.parse(SRC)
ROLES = {k: v for k, v in vars(CHARTE).items() if k.isupper() and isinstance(v, str)}
POINTS = {k: v for k, v in vars(CHARTE).items() if k.isupper() and not isinstance(v, str)}
_cibles = [c.id for n in ARBRE.body if isinstance(n, ast.Assign) for t in n.targets for c in (t.elts if isinstance(t, ast.Tuple) else [t])]
chk(f"1. chacun des {len(ROLES)} rôles de la charte nomme une police que les notes savent écrire : un fichier de la table, ou une police de base du PDF",
    ROLES and all(v in POLICES for v in ROLES.values()), {k: v for k, v in ROLES.items() if v not in POLICES})
chk(f"1. chacune des {len(POINTS)} tailles de la charte est un nombre de points, entre 4 et 30", POINTS and all(isinstance(v, (int, float)) and 4 <= v <= 30 for v in POINTS.values()), POINTS)
chk("1. un nom n'est défini qu'une fois dans la charte, et tout ce qu'elle définit est un rôle ou une taille",
    len(_cibles) == len(set(_cibles)) and set(_cibles) == set(ROLES) | set(POINTS), sorted(_cibles))
chk("1. la charte ne lit rien : aucun import (toute note peut la lire, dans le navigateur comme ici)",
    not [n for n in ast.walk(ARBRE) if isinstance(n, (ast.Import, ast.ImportFrom))])

# ------------------------------------------------------------------ 2. aucun nom de police ailleurs
EXEMPTES = REG["exemptes"]
chk("2. hors de la charte et de la table des fichiers de police, aucun fichier n'écrit un nom de police (sauf les exemptés du registre)",
    not {f: n for f, n in NOMS.items() if f not in EXEMPTES}, {f: n[:4] for f, n in NOMS.items() if f not in EXEMPTES})
chk("2. le registre des exemptés dit vrai : chaque fichier exempté existe, écrit encore un nom de police, et a sa raison",
    all(f in NOMS and len(r) > 20 for f, r in EXEMPTES.items()), [f for f in EXEMPTES if f not in NOMS])
_ailleurs = "\n".join(lire(f) for f in fichiers() if f != LA_CHARTE)
chk("2. chaque rôle de police de la charte est employé hors de la charte", all(f"CHARTE.{k}" in _ailleurs for k in ROLES),
    [k for k in ROLES if f"CHARTE.{k}" not in _ailleurs])

# ------------------------------------------------------------------ 3. les tables de tailles lisent la charte
TABLES = {
    "ndc_pdf/styles.py": {"s_form": "A4_FORMULE", "min_form": "A4_FORMULE_MIN", "s_kv": "A4_LIGNE", "s_lab": "A4_LIBELLE", "s_verd": "A4_VERDICT",
                          "s_tit": "A4_TITRE", "s_page": "A4_TITRE_PAGE", "s_tab": "A4_TABLEAU", "f_h": "TITRE", "f_b": "TEXTE", "f_v": "TITRE", "m_var": "ITALIQUE",
                          "m_rom": "TEXTE", "m_res": "GRAS"},
    "acier/note_a3/mise_en_page.py": {"S_CORPS": "A3_CORPS", "S_TITRE": "A3_TITRE", "S_REF": "A3_REFERENCE", "S_GROUPE": "A3_GROUPE",
                                      "S_TAB": "A3_TABLEAU", "S_SECTION": "A3_SECTION", "S_HYP": "A3_HYPOTHESES", "BOLD": "GRAS"},
}
# (29/12/2026, migration, étape 5) les deux notes d'assemblages ne lisent plus que la taille des données de leur bandeau : les
# quatre tailles de leurs tableaux A4 sont parties avec cette mise en page, de la charte comme de ces deux fichiers
for _f in ("acier/assemblages/poutre_poutre/doubles_cornieres/note.py", "acier/assemblages/poutre_poutre/plat_ame/note.py"):
    TABLES[_f] = {"S_DATA": "ASM_DONNEES"}
_ecarts = {(f, c): valeur_de(lire(f), c) for f, t in TABLES.items() for c, r in t.items() if valeur_de(lire(f), c) != f"CHARTE.{r}"}
chk(f"3. la planche A4, les notes A3 et le bandeau des deux notes d'assemblages lisent leurs polices et leurs tailles dans la charte "
    f"({sum(len(t) for t in TABLES.values())} lectures dans {len(TABLES)} fichiers)", not _ecarts, _ecarts)
_lues = {r for t in TABLES.values() for r in t.values()}
chk("3. chaque taille de la charte est lue par une table", set(POINTS) <= _lues, sorted(set(POINTS) - _lues))

# ------------------------------------------------------------------ 4. les tailles écrites à l'appel
chk(f"4. les tailles écrites à l'appel sont celles du registre, fichier par fichier ({REG['total']}) : une de plus rougit, une de moins aussi "
    "(le registre dit vrai : python3 tests/test_charte_pdf.py --registre)", TAILLES == REG["tailles"] and sum(TAILLES.values()) == REG["total"],
    {f: (REG["tailles"].get(f), TAILLES.get(f)) for f in sorted(set(TAILLES) | set(REG["tailles"])) if REG["tailles"].get(f) != TAILLES.get(f)})

# ------------------------------------------------------------------ 5. le document
with open(DOC, encoding="utf-8") as _h:
    TEXTE_DOC = _h.read()


def _fr(v):
    return (f"{v:g}".replace(".", ",") + " pt") if not isinstance(v, str) else v


_absents = [k for k, v in {**ROLES, **POINTS}.items() if f"| `{k}` | {'`' + v + '`' if isinstance(v, str) else _fr(v)} |" not in TEXTE_DOC]
chk("5. le document de la charte donne chaque rôle et chaque taille des notes PDF, avec sa valeur", not _absents, _absents)
chk("5. … et le nombre de tailles écrites à l'appel", f"{REG['total']} tailles écrites à l'appel" in TEXTE_DOC, REG["total"])

# ------------------------------------------------------------------ 6. la preuve sait voir
_avec = 'from ndc_pdf import charte as CHARTE\nd.t(x, y, s, CHARTE.GRAS, S_TAB)\nd.t(x, y, s, S.f_b if a else CHARTE.GRAS, taille)\n'
chk("6. un fichier propre : aucun nom, aucune taille ; un nom remis en dur est vu, à sa ligne ; une taille de plus à l'appel aussi, "
    "qu'elle suive un rôle de la charte, un rôle du style ou un choix entre deux",
    noms_en_dur(_avec) == [] and tailles_a_l_appel(_avec) == []
    and noms_en_dur(_avec + 'd.t(x, y, s, "Carlito-Bold", S_TAB)\n') == [(4, "Carlito-Bold")]
    and tailles_a_l_appel(_avec + "d.t(x, y, s, CHARTE.GRAS, 8.6)\nd.w(s, S.f_b, 7)\nd.t(x, y, s, S.f_b if a else CHARTE.GRAS, 6.2, c)\n")
    == [(4, 8.6), (5, 7), (6, 6.2)]
    and lit_les_notes(_avec) and not lit_les_notes("import math\nF = 3\nf(F, 2.0)\n"))

print(f"\nRÉSULTAT : {len(OK)} OK, {len(KO)} échec(s)")
for nom, info in KO:
    print("   -", nom, "|", str(info)[:500])
sys.exit(1 if KO else 0)
