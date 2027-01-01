# -*- coding: utf-8 -*-
"""La TAILLE DU CODE du site, module par module (demande du propriétaire, 13/11/2026 : « un petit tableau qui dit combien
de lignes de code pour le site, combien par module […] et après chaque lot, on voit la réduction »).

CE QUI EST COMPTÉ
- une LIGNE DE CODE est une ligne qui porte une instruction : ni vide, ni commentaire, ni docstring (Python : relevé par
  ``tokenize`` et ``ast`` ; JavaScript et CSS : les lignes de commentaire // et /* … */ mises à part). La colonne
  « avec commentaires » compte toutes les lignes du fichier ;
- le SITE est ce que la page charge : les fichiers Python du paquet du moteur (``site/web/moteur/manifeste.json``, la
  liste que la construction écrit), ceux du paquet de la note PDF (``site/web/moteur/note.zip`` : les générateurs des
  notes — ``acier/**/note.py``, ``plancher/charges/note.py``… —, ``ndc_pdf/``,
  ``site/note_pdf/``), le JavaScript et les feuilles de style de ``site/web``, et la construction des pages
  (``site/web/construire.py``, ``site/web/modules_site.py``) ;
- HORS DU SITE, compté à part : les OUTILS (lanceur, outils, maquettes, scripts des docs) et les TESTS (``tests/``, le
  harnais du navigateur). Le code des bibliothèques déposées (``site/web/vendor/``) n'est pas le nôtre : il n'est pas
  compté. Deux autres groupes ont existé jusqu'au 27/12/2026 — l'ancien logiciel Streamlit (le code que LUI SEUL
  chargeait : les écrans de ``modules/``, ``streamlit_app.py``, leurs morceaux d'interface dans ``acier/``) et le code
  que seuls des TESTS chargeaient (l'ancien moteur du choix de profilé, une aide de parité). L'application Streamlit est
  retirée (migration vers le seul site, étape 3) : ces deux groupes sont VIDES. Leurs règles restent — un fichier de
  ``modules/`` ou d'``acier/`` que la page ne charge pas y retomberait, et ``tests/test_taille_du_code.py`` le refuse :
  ce serait du code que rien ne charge. Un groupe vide n'a plus de ligne au tableau ; ``--comparer`` la garde tant que
  la mesure de référence en avait, et le retrait se lit dans la colonne des écarts.

Chaque fichier de code suivi tombe dans UN groupe — un module de l'accueil, les bibliothèques, le code commun, ou l'un
des groupes hors du site ; un fichier qu'aucune règle ne range fait échouer le comptage (``ValueError``) : le tableau ne
peut pas oublier du code en silence.

LA RÈGLE DE COMPTE a changé le 28/11/2026 (``REGLE``, gardée avec chaque mesure) : jusque-là, les 21 générateurs de notes
de ``note.zip`` hors de ``ndc_pdf`` et de ``modules/export_pdf*`` étaient rangés dans « Streamlit » (19 fichiers) ou nulle
part (2), l'ancien moteur du choix de profilé était mêlé aux écrans, et les outils n'étaient pas comptés. ``--comparer``
compare donc à la première mesure de la MÊME règle : un changement de règle n'est pas un écart de code.

    /usr/bin/python3.12 outils/taille_du_code.py                      # le tableau d'aujourd'hui (Markdown)
    /usr/bin/python3.12 outils/taille_du_code.py --enregistrer "texte" # ajoute la mesure, datée, à l'historique
    /usr/bin/python3.12 outils/taille_du_code.py --comparer            # aujourd'hui face à la première mesure (même règle)

L'historique (``docs/site/taille_du_code.json``) est une suite de MESURES datées : on en ajoute, on n'en réécrit pas.
"""
import ast
import datetime
import io
import json
import os
import re
import subprocess
import sys
import tokenize
import warnings
import zipfile

RACINE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MANIFESTE = os.path.join(RACINE, "site", "web", "moteur", "manifeste.json")
NOTE = os.path.join(RACINE, "site", "web", "moteur", "note.zip")
HISTORIQUE = os.path.join(RACINE, "docs", "site", "taille_du_code.json")
# la règle de compte : 1 jusqu'au 27/11/2026 (les mesures d'alors ne la portent pas) ; 2 depuis l'audit du 28/11/2026
# (la note PDF entière dans le site, le code que seul Streamlit charge à part, les outils comptés)
REGLE = 2

# (clé, libellé) dans l'ordre de l'accueil (site/web/modules_site.FAMILLES), puis les groupes du site qui ne sont pas
# des modules ; la Prédalle est absorbée par les Dalles (une page, DALLES_FUSION.md § 2.4) : un seul groupe
GROUPES = (
    ("poutre", "Poutres béton armé"),
    ("dalle", "Dalles et prédalles"),
    ("plancher", "Charges sur plancher"),
    ("fondation_grue", "Fondations de grues"),
    ("taux", "Taux d'armature"),
    ("enrobage", "Enrobage"),
    ("age", "Maturité du béton"),
    ("armatures", "Tableau des armatures"),
    ("donnees_beton", "Données béton"),
    ("profil", "Choix de profilé"),
    ("catalogue", "Catalogue des profilés"),
    ("corniere", "Cornières"),
    ("flambement", "Flambement"),
    ("assemblages", "Assemblages métalliques"),
    ("soudures", "Soudures"),
    ("garde_corps", "Garde-corps"),
    ("bois", "Poutres bois"),
    ("sol", "Rigidité du sol"),
    ("saf", "Générateur SAF"),
    ("prix_grues", "Prix des grues"),
    ("bibliotheques", "Bibliothèques (béton, acier, autres)"),
    ("commun", "Code commun (écran, note PDF, construction)"),
)
# (les deux premiers : VIDES depuis le retrait de l'application Streamlit, le 27/12/2026 — voir l'en-tête)
HORS_SITE = (("streamlit", "Ancien logiciel Streamlit, le code que lui seul chargeait (hors site, retiré le 27/12/2026)"),
             ("tests_seuls", "Code que seuls des tests chargeaient : ancien moteur du choix de profilé, aide de parité (hors site, retiré le 27/12/2026)"),
             ("outils", "Outils, maquettes et scripts des docs (hors site)"),
             ("tests", "Tests (hors site)"))

# les règles, dans l'ordre : la première qui reconnaît le chemin (relatif à la racine, « / ») range le fichier
_R = re.compile
REGLES = (
    ("poutre", _R(r"^(beton/poutre/|api_web/(poutre|note_poutre|dessin_poutre|coupe_ba)\.py$|"
                  r"site/web/css/modules/poutre\.css$)")),
    ("dalle", _R(r"^(beton/(dalle|predalle)/|beton/treillis\.py$|api_web/(dalle|dalle_nappes|dalle_positions|dessin_dalle|"
                 r"note_dalle|plaque_compact|dalle_predalle|dessin_predalle)\.py$|"
                 r"site/web/css/modules/dalle\.css$)")),
    ("plancher", _R(r"^(plancher/|api_web/(plancher\w*|dessin_plancher)\.py$|site/web/css/modules/plancher\.css$)")),
    ("fondation_grue", _R(r"^(beton/fondation_grue/|api_web/(fondation_grue|note_fondation_grue)\.py$|"
                          r"site/web/css/modules/fondation_grue\.css$|site/web/js/(plans|plans-travailleur)\.js$)")),
    ("taux", _R(r"^(beton/taux/|api_web/(taux|dessin_taux|note_taux)\.py$|site/web/css/modules/taux\.css$)")),
    ("enrobage", _R(r"^(beton/enrobage/|api_web/(enrobage|dessin_enrobage|note_enrobage)\.py$|site/web/css/modules/enrobage\.css$)")),
    ("age", _R(r"^(beton/maturite/|api_web/(age|dessin_age|note_age)\.py$|site/web/css/modules/age\.css$|site/web/js/meteo\.js$)")),
    ("armatures", _R(r"^(beton/armatures/|api_web/(armatures|note_armatures)\.py$|site/web/css/modules/armatures\.css$)")),
    ("donnees_beton", _R(r"^(beton/donnees/|api_web/(donnees_beton|note_donnees_beton)\.py$|site/web/css/modules/donnees_beton\.css$|"
                         r"beton_classes\.json$|docs/validation/exemples_publies\.json$)")),
    ("profil", _R(r"^(acier/barre/|api_web/(profil\w*|dessin_profil|dessin_barre|note_profil\w*)\.py$|site/web/css/modules/profil\.css$)")),
    ("catalogue", _R(r"^(acier/profiles/|api_web/(catalogue|dessin_catalogue|note_catalogue)\.py$|site/web/css/modules/catalogue\.css$)")),
    ("corniere", _R(r"^(acier/corniere/|api_web/(corniere|dessin_corniere|note_corniere)\.py$|"
                    r"site/web/css/modules/corniere\.css$)")),
    ("flambement", _R(r"^(acier/flambement/|api_web/(flambement|dessin_flambement|note_flambement)\.py$|"
                      r"site/web/css/modules/flambement\.css$)")),
    # (acier/rapport_projet.py : le rapport d'un projet d'assemblages, réuni dans la note — note.zip)
    ("assemblages", _R(r"^(acier/assemblages/|acier/rapport_projet\.py$|api_web/(assemblages|assemblages_pied|assemblages_poteau|"
                       r"assemblages_poutre|assemblages_continuite|assemblages_corriger|dessin_assemblages|note_assemblages)\.py$|"
                       r"site/web/css/modules/assemblages\.css$)")),
    # (04/12/2026, l'écran « phrase ») la phrase, la carte et le dessin de l'écran (api_web/soudures_*.py), sa couche
    # d'interaction (js/soudures*.js, que l'établi ne charge que pour cette page)
    ("soudures", _R(r"^(acier/soudures/|api_web/soudures\w*\.py$|site/web/css/modules/soudures\.css$|site/web/js/soudures\w*\.js$)")),
    ("garde_corps", _R(r"^(acier/garde_corps/|api_web/garde_corps(_dessin)?\.py$|site/web/css/modules/garde_corps\.css$)")),
    ("bois", _R(r"^(bois/|api_web/(bois|dessin_bois|note_bois)\.py$|site/web/css/modules/bois\.css$)")),
    ("sol", _R(r"^(sol/|api_web/(sol|sol_\w+|dessin_sol|note_sol)\.py$|site/web/css/modules/sol\.css$)")),
    # le Générateur SAF : le moteur et l'écriture des fichiers (saf/), l'écran, la note, et les gestes du plan (plan.js :
    # glisser, tourner, cote à taper), que lui seul câble aujourd'hui. Les châssis de grue (grues/) sont une bibliothèque
    ("saf", _R(r"^(saf/|api_web/(saf|saf_saisie|saf_resultat|saf_armatures|saf_bandes|dessin_saf|dessin_armatures|dessin_efforts_saf|note_saf)\.py$|"
               r"site/web/css/modules/saf\.css$|site/web/js/plan\.js$)")),
    # le Prix des grues : son moteur (grues/prix/, avant la bibliothèque des châssis), l'écran, sa feuille
    ("prix_grues", _R(r"^(grues/prix/|api_web/prix_grues\w*\.py$|site/web/css/modules/prix_grues\.css$)")),
    ("bibliotheques", _R(r"^(beton/(bibliotheque|hourdis)/|grues/|api_web/(biblio_\w+|dessin_biblio_\w+)\.py$|"
                         r"site/web/css/bibliotheque[\w-]*\.css$|site/web/js/(biblio|biblio_note|bibliotheque)\.js$)")),
    # (lot DH, étape 4, 19/12/2026 : beton/refus.py, l'écriture de la valeur refusée que répètent les moteurs béton — la
    #  poutre, les dalles, la prédalle, le taux — et leurs écrans, est du code commun, comme beton/position.py)
    # (lot DH, 17/12/2026 : api_web/fleche.py, l'écriture UNIQUE du rapport de flèche — le choix de profilé, la bibliothèque
    #  « Autres », le bois — est du code commun, comme api_web/commun.py)
    # (lot DH, étape 5, 24/12/2026 : api_web/dessin_formats.py et api_web/dessin_kit.py, les compositions d'un dessin de l'écran — dix-neuf
    #  modules et les bibliothèques — sont du code commun)
    # (30/12/2026 : elements.py, les gestes sur la liste d'une note ; note_commune.py, le nom et l'identification d'une note
    #  PDF ; note_planches.py, la note faite de planches à figures ; traits.py, les traits et les textes d'un dessin ; formules_ba.py, les formules que la dalle et la poutre partagent)
    ("commun", _R(r"^(api_web/(__init__|commun|etabli_compact|routeur|registre|parcours|fiches|icones|note_cas|pdf_reunion|gabarit|"
                  r"fleche|dessin_formats|dessin_kit|elements|formules_ba|note_commune|note_planches|traits)\.py$|"
                  r"beton/__init__\.py$|beton/position\.py$|beton/refus\.py$|acier/|rdm/|ndc_pdf/|site/note_pdf/|site/web/js/|site/web/css/|"
                  r"site/web/construire\.py$|site/web/constantes_site\.py$|site/web/modules_site\.py$)")),
)

# HORS DU SITE (un fichier de code suivi que la page ne charge pas) : la première règle qui reconnaît le chemin le range
REGLES_HORS_SITE = (
    ("tests", _R(r"^(tests/.+\.py|site/web/verifier_[\w-]+\.js|outils/oracle_[\w-]+\.js)$")),
    # (l'ancien moteur du choix de profilé, que le site ne chargeait plus depuis le lot 6 des barres, et l'aide de parité
    # des doubles cornières : seuls des tests les importaient. Retirés le 27/12/2026 avec l'application Streamlit — le
    # groupe est vide, tests/test_taille_du_code.py le vérifie)
    ("tests_seuls", _R(r"^(acier/choix_profil/.+\.py|acier/assemblages/poutre_poutre/doubles_cornieres/parite\.py)$")),
    # (ce qui resterait de modules/ et d'acier/ hors du site : c'étaient les écrans Streamlit et leurs morceaux
    # d'interface, retirés le 27/12/2026. Le groupe est vide et doit le rester — un fichier qui y retombe est du code
    # que rien ne charge, tests/test_taille_du_code.py le refuse)
    ("streamlit", _R(r"^(modules/[^/]+\.py|streamlit_app\.py|acier/.+\.py)$")),
    # (le lanceur des tests et son suivi, les outils, les maquettes, les scripts des docs et des captures, la référence
    # livrée de la bibliothèque des châssis de grue, que le site ne charge pas)
    ("outils", _R(r"^(lancer_tests\.py|outils/.+\.py|tools/.+\.(py|js)|site/maquettes/.+\.(py|js|css)|"
                  r"site/web/outils/.+\.(py|js)|docs/.+\.(py|js|mjs)|grues/chassis/(src|tests)/.+\.js)$")),
)
# le code des bibliothèques DÉPOSÉES (pyodide, rbar-plans) : pas le nôtre, pas compté
TIERS = _R(r"^site/web/vendor/")
CODE = (".py", ".js", ".mjs", ".css")


# ------------------------------------------------------------------ compter
def _lignes_python(texte: str) -> int:
    """Les lignes qui portent une instruction : celles d'un jeton autre qu'un commentaire ou une fin de ligne, moins
    celles des docstrings (module, classe, fonction)."""
    porteuses = set()
    for t in tokenize.generate_tokens(io.StringIO(texte).readline):
        if t.type in (tokenize.COMMENT, tokenize.NL, tokenize.NEWLINE, tokenize.INDENT, tokenize.DEDENT, tokenize.ENDMARKER):
            continue
        porteuses.update(range(t.start[0], t.end[0] + 1))
    docs = set()
    with warnings.catch_warnings():               # (un « \( » d'un fichier compté n'est pas l'affaire du comptage)
        warnings.simplefilter("ignore")
        arbre = ast.parse(texte)
    for n in ast.walk(arbre):
        if isinstance(n, (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)) and n.body:
            p = n.body[0]
            if isinstance(p, ast.Expr) and isinstance(p.value, ast.Constant) and isinstance(p.value.value, str):
                docs.update(range(p.lineno, p.end_lineno + 1))
    return len(porteuses - docs)


def _lignes_js_css(texte: str, js: bool) -> int:
    """Les lignes qui ne sont ni vides, ni des commentaires (// en tête de ligne pour le JavaScript, /* … */ partout)."""
    n, dans_bloc = 0, False
    for ligne in texte.splitlines():
        s = ligne.strip()
        if dans_bloc:
            if "*/" not in s:
                continue
            s, dans_bloc = s.split("*/", 1)[1].strip(), False
        while s.startswith("/*"):
            if "*/" in s:
                s = s.split("*/", 1)[1].strip()
            else:
                s, dans_bloc = "", True
        if not s or (js and s.startswith("//")):
            continue
        n += 1
    return n


def compter(chemin: str):
    """(lignes de code, lignes du fichier) d'un fichier du dépôt."""
    with open(os.path.join(RACINE, chemin), encoding="utf-8") as f:
        texte = f.read()
    total = len(texte.splitlines())
    if chemin.endswith(".py"):
        return _lignes_python(texte), total
    if chemin.endswith((".js", ".mjs")):
        return _lignes_js_css(texte, True), total
    if chemin.endswith(".css"):
        return _lignes_js_css(texte, False), total
    return 0, 0                                   # (les données JSON du paquet : rangées, pas comptées comme du code)


# ------------------------------------------------------------------ ce qui est le site, ce qui ne l'est pas
def _suivis() -> list:
    out = subprocess.run(["git", "ls-files"], cwd=RACINE, capture_output=True, text=True, check=True).stdout
    return [x for x in out.splitlines() if x]


def fichiers_de_la_note(suivis: list) -> list:
    """Les fichiers Python du DÉPÔT que le paquet de la note PDF expédie (``site/web/moteur/note.zip``, la liste que la
    construction relève en faisant chaque note) : les générateurs des notes, leurs méthodes et leurs aides. reportlab et
    le Pillow factice (``site/note_pdf/PIL``, rangé dans le zip sous ``PIL/``) n'y répondent à aucun fichier suivi."""
    suivis_ = set(suivis)
    with zipfile.ZipFile(NOTE) as z:
        return sorted(n for n in z.namelist() if n.endswith(".py") and n in suivis_)


def fichiers_du_site(suivis: list) -> list:
    with open(MANIFESTE, encoding="utf-8") as f:
        moteur = [x for x in json.load(f)["fichiers"]]
    note = [x for x in suivis if re.match(r"^(ndc_pdf/[^/]+\.py|site/note_pdf/.+\.py)$", x)]
    note += fichiers_de_la_note(suivis)
    ecran = [x for x in suivis if re.match(r"^site/web/(js/[^/]+\.js|css/.+\.css)$", x)]
    construction = [x for x in ("site/web/construire.py", "site/web/constantes_site.py", "site/web/modules_site.py")
                    if x in suivis]   # (constantes_site.py : les listes du générateur, sorties de construire.py le 28/11/2026 ;
    #                                    modules_site.py : ce que la construction prenait au générateur des maquettes, 29/12/2026)
    return sorted(set(moteur) | set(note) | set(ecran) | set(construction))


def groupe_de(chemin: str) -> str:
    for cle, motif in REGLES:
        if motif.search(chemin):
            return cle
    raise ValueError(f"aucune règle ne range « {chemin} » : ajouter une règle dans outils/taille_du_code.py")


def groupe_hors_site(chemin: str):
    """Le groupe d'un fichier suivi que le site ne charge pas ; None s'il n'est pas du code (données, images, pages) ou
    s'il est d'un tiers (``site/web/vendor/``) ; ``ValueError`` pour du code qu'aucune règle ne range."""
    if not chemin.endswith(CODE) or TIERS.search(chemin):
        return None
    for cle, motif in REGLES_HORS_SITE:
        if motif.search(chemin):
            return cle
    raise ValueError(f"aucune règle hors du site ne range « {chemin} » : ajouter une règle dans outils/taille_du_code.py")


def mesurer() -> dict:
    """{groupe: [lignes de code, lignes avec commentaires, fichiers]} pour le site et, à part, hors du site."""
    suivis = _suivis()
    site = fichiers_du_site(suivis)
    out = {cle: [0, 0, 0] for cle, _ in GROUPES + HORS_SITE}
    for f in site:
        g = groupe_de(f)
        c, t = compter(f)
        out[g][0] += c
        out[g][1] += t
        out[g][2] += 1
    dans_le_site = set(site)
    for f in suivis:
        if f in dans_le_site:
            continue
        g = groupe_hors_site(f)
        if g is None:
            continue
        c, t = compter(f)
        out[g][0] += c
        out[g][1] += t
        out[g][2] += 1
    return out


# ------------------------------------------------------------------ dire
def _nb(n: int) -> str:
    return f"{n:,}".replace(",", " ")


def tableau(m: dict, ref: dict = None, titre_ref: str = "") -> str:
    """Le tableau Markdown : chaque module de l'accueil, le code commun, le total du site ; puis, à part, hors du site.
    Avec ``ref`` (une mesure d'avant), une colonne « écart » en lignes de code. Un groupe hors du site qui n'a plus un
    seul fichier n'a pas de ligne — sauf face à une référence qui en avait : son retrait se lit alors dans l'écart."""
    total = [sum(m[cle][k] for cle, _ in GROUPES) for k in range(3)]
    m = dict(m, total=total)
    if ref is not None:
        ref = dict(ref, total=[sum(ref.get(cle, [0])[0] for cle, _ in GROUPES)])

    def ligne(cle, nom, gras=False):
        c, t, n = m[cle]
        ecart = ""
        if ref is not None:
            d = c - ref.get(cle, [0])[0]
            ecart = " | " + ("—" if d == 0 else f"{'+' if d > 0 else '−'}{_nb(abs(d))}")
        cases = [nom, _nb(c), _nb(t), str(n)] + ([ecart[3:]] if ecart else [])
        if gras:
            cases = [f"**{x}**" for x in cases]
        return "| " + " | ".join(cases) + " |"
    tete = "| Module | Lignes de code | Avec commentaires | Fichiers" + (f" | Écart depuis {titre_ref}" if ref else "") + " |"
    sep = "|---|---:|---:|---:" + ("|---:" if ref else "") + "|"
    return "\n".join([tete, sep] + [ligne(cle, nom) for cle, nom in GROUPES] + [ligne("total", "Total du site", True)]
                     + [ligne(cle, nom) for cle, nom in HORS_SITE
                        if m[cle][2] or (ref is not None and ref.get(cle, [0])[0])])


def _historique() -> list:
    if not os.path.exists(HISTORIQUE):
        return []
    with open(HISTORIQUE, encoding="utf-8") as f:
        return json.load(f)["mesures"]


def reference(h: list):
    """La mesure à laquelle ``--comparer`` compare : la première de la règle de compte d'aujourd'hui (``REGLE`` ; une
    mesure sans règle est de la règle 1) — None s'il n'y en a pas encore."""
    return next((x for x in h if x.get("regle", 1) == REGLE), None)


def enregistrer(etiquette: str) -> dict:
    m = mesurer()
    commit = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=RACINE, capture_output=True, text=True).stdout.strip()
    h = _historique()
    h.append({"date": datetime.date.today().isoformat(), "commit": commit, "etiquette": etiquette, "regle": REGLE,
              "groupes": m})
    with open(HISTORIQUE, "w", encoding="utf-8") as f:
        json.dump({"lire": "outils/taille_du_code.py : une MESURE datée par lot ; on en ajoute, on n'en réécrit pas",
                   "mesures": h}, f, ensure_ascii=False, indent=1)
        f.write("\n")
    return m


def main(argv) -> int:
    if "--enregistrer" in argv:
        i = argv.index("--enregistrer")
        etiquette = argv[i + 1] if i + 1 < len(argv) else ""
        if not etiquette:
            print("--enregistrer demande une étiquette (« avant l'unification », « lot 2 »…)")
            return 2
        print(tableau(enregistrer(etiquette)))
        return 0
    m = mesurer()
    if "--comparer" in argv:
        ref = reference(_historique())
        if ref is None:
            print(f"aucune mesure enregistrée selon la règle de compte {REGLE} : lancer d'abord --enregistrer")
            return 2
        print(tableau(m, ref["groupes"], f"le {ref['date']} ({ref['etiquette']})"))
        return 0
    print(tableau(m))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
