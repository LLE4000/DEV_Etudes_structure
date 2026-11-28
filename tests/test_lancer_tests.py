# -*- coding: utf-8 -*-
"""Le LANCEUR de suites (lancer_tests.py) et son SUIVI des dépendances (outils/suivi_tests/sitecustomize.py), vérifiés
sur un petit dépôt fabriqué dans un dossier temporaire :

1. premier passage : toutes les suites sont jouées (jamais vues), la rouge est rouge, le témoin n'est écrit que pour
   les vertes ; le suivi a vu le module importé, le fichier lu, le dossier listé — et pas les dossiers que le
   mécanisme d'import liste pour lui-même ;
2. rien n'a bougé : les suites suivies sont INCHANGÉES ; une suite dont un fils Python échappe au suivi (« -I ») est
   « non suivie » et toujours rejouée ; un fils Python ordinaire est suivi (ses lectures comptent) ;
3. un fichier de données change → seules les suites qui l'ont lu sont rejouées ; un fichier ajouté dans un dossier
   listé → la suite qui le liste ; un module importé change → la suite qui l'importe ; un nouveau test → lui seul ;
4. une suite rouge qui devient verte reçoit son témoin, puis est inchangée ; une verte qui devient rouge perd le sien ;
5. « --tout » rejoue tout ; « -j 1 » rend le même total ;
6. mutations : sans l'événement « open » dans le suivi, le changement d'un fichier lu passe inaperçu (le contrôle 3
   rougit) ; sans l'appariement des fils Python, la suite au fils « -I » serait crue suivie ; sans « os.listdir »,
   le fichier ajouté passe inaperçu ;
7. ``pdftotext`` suivi (un outil pur) ;
8. un fichier chargé PAR SON CHEMIN (``spec_from_file_location``, hors de ``sys.modules``) dont le .pyc est à jour :
   Python ne lit que le .pyc, et le témoin doit pourtant nommer la SOURCE — la modifier rejoue la suite ; mutation :
   la traduction du .pyc faite après le filtre de ``__pycache__`` (le suivi d'avant le 28/11/2026), la source manque
   et sa modification passe inaperçue.

    python3 tests/test_lancer_tests.py
"""
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile

RACINE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
LANCEUR = os.path.join(RACINE, "lancer_tests.py")
SUIVI = os.path.join(RACINE, "outils", "suivi_tests", "sitecustomize.py")

import importlib.util  # noqa: E402

_spec_l = importlib.util.spec_from_file_location("lancer_tests", LANCEUR)
L = importlib.util.module_from_spec(_spec_l)
_spec_l.loader.exec_module(L)

OK, KO = [], []


def chk(nom, cond, info=""):
    (OK if cond else KO).append((nom, info))
    print(("OK   " if cond else "KO   ") + nom + ("" if cond else f"  | {str(info)[:300]}"))


SUITE_A = '''import json, os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import pkg.a
v = json.load(open(os.path.join(os.path.dirname(__file__), "..", "data", "a.json")))
print(f"RÉSULTAT : {2 + pkg.a.Y + v['a']} OK, 0 échec(s)")
'''
SUITE_B = '''import os, glob
racine = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
print(f"RÉSULTAT : {len(glob.glob(os.path.join(racine, 'data', '*')))} OK, 0 échec(s)")
'''
SUITE_C = '''import subprocess, sys
p = subprocess.run([sys.executable, "-I", "-c", "print(1)"], capture_output=True, text=True)
print(f"RÉSULTAT : {int(p.stdout)} OK, 0 échec(s)")
'''
SUITE_D = '''import subprocess, sys, os
racine = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
p = subprocess.run([sys.executable, "-c", "import json,sys; print(json.load(open(sys.argv[1]))['a'])", os.path.join(racine, "data", "a.json")], capture_output=True, text=True)
print(f"RÉSULTAT : {int(p.stdout)} OK, 0 échec(s)")
'''
ROUGE = 'print("RÉSULTAT : 1 OK, 1 échec(s)"); raise SystemExit(1)\n'
VERTE = 'print("RÉSULTAT : 1 OK, 0 échec(s)")\n'


def fabriquer(dossier, suivi=SUIVI):
    for d in ("tests", "pkg", "data", os.path.join("outils", "suivi_tests")):
        os.makedirs(os.path.join(dossier, d), exist_ok=True)
    shutil.copy(suivi, os.path.join(dossier, "outils", "suivi_tests", "sitecustomize.py"))
    ecrire(dossier, "pkg/__init__.py", "X = 1\n")
    ecrire(dossier, "pkg/a.py", "Y = 2\n")
    ecrire(dossier, "data/a.json", '{"a": 1}\n')
    ecrire(dossier, "data/b.txt", "b\n")
    ecrire(dossier, "tests/test_a.py", SUITE_A)
    ecrire(dossier, "tests/test_b.py", SUITE_B)
    ecrire(dossier, "tests/test_c.py", SUITE_C)
    ecrire(dossier, "tests/test_d.py", SUITE_D)
    ecrire(dossier, "tests/test_e.py", ROUGE)


def ecrire(dossier, rel, texte):
    with open(os.path.join(dossier, rel), "w", encoding="utf-8") as fh:
        fh.write(texte)


def lancer(dossier, *args, lanceur=LANCEUR):
    """Rend (code, {suite: état}, dernière ligne)."""
    p = subprocess.run([sys.executable, lanceur, "--racine", dossier, *args], capture_output=True, text=True, cwd=RACINE)
    etats = {}
    for l in p.stdout.splitlines():
        m = re.match(r"(INCHANGÉ|VERT|ROUGE|IGNORÉ)\s+tests/(test_\w+\.py)", l)
        if m:
            etats[m.group(2)] = m.group(1)
    return p.returncode, etats, (p.stdout.strip().splitlines() or [""])[-1], p.stdout + p.stderr


def temoin(dossier, suite):
    chemin = os.path.join(dossier, ".temoin_tests", suite + ".json")
    if not os.path.exists(chemin):
        return None
    with open(chemin, encoding="utf-8") as fh:
        return json.load(fh)


# ------------------------------------------------------------------ 1. premier passage
chk("le lanceur et le suivi existent", os.path.exists(LANCEUR) and os.path.exists(SUIVI))
tmp = tempfile.mkdtemp(prefix="lanceur_")
fabriquer(tmp)
code, etats, fin, sortie = lancer(tmp)
chk("1. premier passage : cinq suites jouées, code 1 (une rouge)", code == 1 and len(etats) == 5, (code, etats))
chk("1. a, b, c, d vertes, e rouge", all(etats.get(s) == "VERT" for s in ("test_a.py", "test_b.py", "test_c.py", "test_d.py")) and etats.get("test_e.py") == "ROUGE", etats)
chk("1. total 10 OK, 1 échec", "TOTAL : 10 OK, 1 échec(s)" in fin, fin)
ta, tb, tc, td, te = (temoin(tmp, s) for s in ("test_a.py", "test_b.py", "test_c.py", "test_d.py", "test_e.py"))
chk("1. témoins des vertes écrits, pas de la rouge", all(t is not None for t in (ta, tb, tc, td)) and te is None)
chk("1. suite a : le module, le fichier lu et la suite elle-même sont des dépendances",
    ta and {"pkg/a.py", "pkg/__init__.py", "data/a.json", "tests/test_a.py"} <= set(ta["fichiers"]), ta and sorted(ta["fichiers"]))
chk("1. suite a : les dossiers listés par le mécanisme d'import ne sont pas des dépendances", ta and ta["dossiers"] == {}, ta and ta["dossiers"])
chk("1. suite b : le dossier listé (glob) est une dépendance, avec ses noms", tb and tb["dossiers"] == {"data": ["a.json", "b.txt"]}, tb and tb["dossiers"])
chk("1. suite c (fils « -I ») : non suivie, raison dite", tc and tc["suivie"] is False and "fils Python" in tc["raison"], tc and (tc["suivie"], tc["raison"]))
chk("1. suite d (fils Python ordinaire) : suivie, la lecture du fils compte", td and td["suivie"] is True and "data/a.json" in td["fichiers"], td and (td["suivie"], td["fichiers"]))
chk("1. le témoin note la durée et le Python", ta and isinstance(ta["duree"], float) and ta["python"] == sys.version.split()[0])

# ------------------------------------------------------------------ 2. rien n'a bougé
code, etats, fin, sortie = lancer(tmp, "--pourquoi")
chk("2. a, b, d inchangées ; c rejouée (non suivie) ; e rejouée (rouge)",
    etats.get("test_a.py") == "INCHANGÉ" and etats.get("test_b.py") == "INCHANGÉ" and etats.get("test_d.py") == "INCHANGÉ"
    and etats.get("test_c.py") == "VERT" and etats.get("test_e.py") == "ROUGE", etats)
chk("2. --pourquoi dit la raison", "non suivie" in sortie and "jamais vue verte" in sortie)
chk("2. le total compte les inchangées comme vertes", "4/5 suites vertes" in fin and "3 inchangées" in fin, fin)

# ------------------------------------------------------------------ 3. ce qui change rejoue ce qui en dépend
ecrire(tmp, "data/a.json", '{"a": 2}\n')
code, etats, fin, sortie = lancer(tmp, "--pourquoi")
chk("3. data/a.json change → a et d rejouées, b inchangée", etats.get("test_a.py") == "VERT" and etats.get("test_d.py") == "VERT" and etats.get("test_b.py") == "INCHANGÉ", etats)
chk("3. la raison nomme le fichier", "data/a.json a changé" in sortie)
ecrire(tmp, "data/c.txt", "c\n")
code, etats, fin, sortie = lancer(tmp, "--pourquoi")
chk("3. fichier ajouté dans data/ → b rejouée (listage), a et d inchangées", etats.get("test_b.py") == "VERT" and etats.get("test_a.py") == "INCHANGÉ" and etats.get("test_d.py") == "INCHANGÉ", etats)
chk("3. la raison nomme le dossier", "dossier data/ a changé" in sortie)
# (une taille différente : le .pyc de Python se fie à la taille et à l'horodatage à la seconde — même taille dans la
# même seconde, il resservirait l'ancien code ; le lanceur, lui, compare le contenu)
ecrire(tmp, "pkg/a.py", "Y = 3  # modifié\n")
code, etats, fin, sortie = lancer(tmp)
chk("3. pkg/a.py change → a rejouée seule (hors c et e)", etats.get("test_a.py") == "VERT" and etats.get("test_b.py") == "INCHANGÉ" and etats.get("test_d.py") == "INCHANGÉ", etats)
chk("3. le compte de a suit la nouvelle valeur (7 OK)", re.search(r"VERT\s+tests/test_a\.py\s+7 OK", sortie) is not None)
ecrire(tmp, "tests/test_f.py", VERTE)
code, etats, fin, sortie = lancer(tmp)
chk("3. nouveau test → lui seul est joué (et c, e)", etats.get("test_f.py") == "VERT" and all(etats.get(s) == "INCHANGÉ" for s in ("test_a.py", "test_b.py", "test_d.py")), etats)

# ------------------------------------------------------------------ 4. rouge ↔ verte
ecrire(tmp, "tests/test_e.py", VERTE)
code, etats, fin, sortie = lancer(tmp)
chk("4. e devient verte : jouée, code 0, témoin écrit", code == 0 and etats.get("test_e.py") == "VERT" and temoin(tmp, "test_e.py") is not None, (code, etats))
code, etats, fin, sortie = lancer(tmp)
chk("4. puis inchangée", etats.get("test_e.py") == "INCHANGÉ", etats)
ecrire(tmp, "tests/test_e.py", ROUGE)
code, etats, fin, sortie = lancer(tmp)
chk("4. e redevient rouge (sa propre source a changé) : jouée, rouge, témoin retiré", code == 1 and etats.get("test_e.py") == "ROUGE" and temoin(tmp, "test_e.py") is None, (code, etats))

# ------------------------------------------------------------------ 5. --tout, -j 1
code, etats, fin, sortie = lancer(tmp, "--tout")
chk("5. --tout rejoue les six", len(etats) == 6 and "INCHANGÉ" not in etats.values() and "6 jouées" in fin, (etats, fin))
code1, etats1, fin1, _ = lancer(tmp, "--tout", "-j", "1")
chk("5. -j 1 : même total", fin1.split("(")[0] == fin.split("(")[0] and "1 processus" in fin1, (fin, fin1))
chk("5. filtre par nom : seule la suite nommée", set(lancer(tmp, "test_b")[1]) == {"test_b.py"})

# ------------------------------------------------------------------ 6. mutations
with open(SUIVI, encoding="utf-8") as fh:
    suivi_src = fh.read()
with open(LANCEUR, encoding="utf-8") as fh:
    lanceur_src = fh.read()


def mutation(nom, texte_suivi, texte_lanceur, scenario):
    d = tempfile.mkdtemp(prefix="lanceur_mut_")
    chemin_suivi = os.path.join(d, "suivi_mut.py")
    with open(chemin_suivi, "w", encoding="utf-8") as fh:
        fh.write(texte_suivi)
    chemin_lanceur = os.path.join(d, "lancer_mut.py")
    with open(chemin_lanceur, "w", encoding="utf-8") as fh:
        fh.write(texte_lanceur)
    depot = os.path.join(d, "depot")
    os.makedirs(depot)
    fabriquer(depot, chemin_suivi)
    chk(nom, scenario(depot, chemin_lanceur))
    shutil.rmtree(d, ignore_errors=True)


def sans_open(depot, lanceur):
    lancer(depot, lanceur=lanceur)
    ecrire(depot, "data/a.json", '{"a": 2}\n')
    etats = lancer(depot, lanceur=lanceur)[1]
    return etats.get("test_a.py") == "INCHANGÉ"           # à tort : le contrôle 3 rougirait


def sans_appariement(depot, lanceur):
    lancer(depot, lanceur=lanceur)
    return lancer(depot, lanceur=lanceur)[1].get("test_c.py") == "INCHANGÉ"   # à tort : le fils « -I » n'est pas suivi


def sans_listdir(depot, lanceur):
    lancer(depot, lanceur=lanceur)
    ecrire(depot, "data/c.txt", "c\n")
    return lancer(depot, lanceur=lanceur)[1].get("test_b.py") == "INCHANGÉ"  # à tort


mut1 = suivi_src.replace('if evenement == "open":', 'if evenement == "open" and False:')
chk("6. mutation 1 préparée", mut1 != suivi_src)
mutation("6. sans l'événement « open », un fichier lu qui change passe inaperçu (le contrôle 3 le verrait)", mut1, lanceur_src, sans_open)
mut2 = lanceur_src.replace("if ecrits < python_lances:", "if False:")
chk("6. mutation 2 préparée", mut2 != lanceur_src)
mutation("6. sans l'appariement des fils Python, la suite au fils « -I » serait crue suivie", suivi_src, mut2, sans_appariement)
mut3 = suivi_src.replace('elif evenement in ("os.listdir", "os.scandir"):', 'elif evenement in ("os.listdir_", "os.scandir_"):')
chk("6. mutation 3 préparée", mut3 != suivi_src)
mutation("6. sans « os.listdir », un fichier ajouté dans un dossier listé passe inaperçu", mut3, lanceur_src, sans_listdir)

# ------------------------------------------------------------------ 7. pdftotext suivi (13/11/2026)
# Un fils « pdftotext » (la relecture d'une note PDF que la suite vient d'écrire) ne lit que ce qu'on lui donne : la suite
# reste SUIVIE ; un fichier du dépôt qu'on lui nomme devient une dépendance ; sa version est gardée au témoin.
PDF = (b"%PDF-1.4\n1 0 obj<</Type/Catalog/Pages 2 0 R>>endobj\n2 0 obj<</Type/Pages/Kids[3 0 R]/Count 1>>endobj\n"
       b"3 0 obj<</Type/Page/Parent 2 0 R/MediaBox[0 0 200 100]/Contents 4 0 R/Resources<</Font<</F1 5 0 R>>>>>>endobj\n"
       b"4 0 obj<</Length 38>>stream\nBT /F1 18 Tf 20 40 Td (Bonjour) Tj ET\nendstream endobj\n"
       b"5 0 obj<</Type/Font/Subtype/Type1/BaseFont/Helvetica>>endobj\ntrailer<</Root 1 0 R>>\n%%EOF\n")
SUITE_G = """import os, subprocess
racine = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
pdf = open(os.path.join(racine, "data", "x.pdf"), "rb").read()
p = subprocess.run(["pdftotext", "-layout", "-", "-"], input=pdf, capture_output=True)
ok = b"Bonjour" in p.stdout
print(f"RÉSULTAT : {int(ok)} OK, {int(not ok)} échec(s)")
"""
SUITE_H = """import os, subprocess
racine = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
p = subprocess.run(["pdftotext", "-layout", os.path.join("data", "y.pdf"), "-"], capture_output=True, cwd=racine)
ok = b"Bonjour" in p.stdout
print(f"RÉSULTAT : {int(ok)} OK, {int(not ok)} échec(s)")
"""


def depot_pdf(dossier, suivi=SUIVI):
    fabriquer(dossier, suivi)
    for f in ("test_a.py", "test_b.py", "test_c.py", "test_d.py", "test_e.py"):
        os.remove(os.path.join(dossier, "tests", f))
    for f in ("x.pdf", "y.pdf"):
        with open(os.path.join(dossier, "data", f), "wb") as fh:
            fh.write(PDF)
    ecrire(dossier, "tests/test_g.py", SUITE_G)
    ecrire(dossier, "tests/test_h.py", SUITE_H)


if shutil.which("pdftotext"):
    d7 = tempfile.mkdtemp(prefix="lanceur_pdf_")
    depot_pdf(d7)
    code, etats, fin, _ = lancer(d7)
    tg, th = temoin(d7, "test_g.py"), temoin(d7, "test_h.py")
    chk("7. un fils pdftotext (sur l'entrée standard) : la suite est SUIVIE, la version de pdftotext gardée au témoin",
        code == 0 and tg is not None and tg["suivie"] is True and tg["outils"].get("pdftotext", "").startswith("pdftotext version"), tg)
    chk("7. pdftotext sur un fichier du dépôt : ce fichier devient une dépendance",
        th is not None and th["suivie"] is True and "data/y.pdf" in th["fichiers"], th and th["fichiers"])
    chk("7. pdffonts et pdfinfo, de la même famille (poppler), sont des outils purs eux aussi",
        {"pdftotext", "pdffonts", "pdfinfo"} <= set(L.OUTILS_PURS))
    code, etats, fin, _ = lancer(d7)
    chk("7. puis les deux sont inchangées : plus rejouées pour rien", etats.get("test_g.py") == "INCHANGÉ" and etats.get("test_h.py") == "INCHANGÉ", etats)
    with open(os.path.join(d7, "data", "y.pdf"), "ab") as fh:
        fh.write(b"% change\n")
    code, etats, fin, sortie = lancer(d7, "--pourquoi")
    chk("7. le PDF nommé change → la suite qui le relit est rejouée, l'autre non (la raison nomme le fichier)",
        etats.get("test_h.py") == "VERT" and etats.get("test_g.py") == "INCHANGÉ" and "data/y.pdf a changé" in sortie, etats)
    tg = temoin(d7, "test_g.py")
    tg["outils"]["pdftotext"] = "pdftotext version 0.0"
    with open(os.path.join(d7, ".temoin_tests", "test_g.py.json"), "w", encoding="utf-8") as fh:
        json.dump(tg, fh)
    code, etats, fin, sortie = lancer(d7, "--pourquoi")
    chk("7. une autre version de pdftotext → la suite est rejouée, et la raison le dit",
        etats.get("test_g.py") == "VERT" and "pdftotext version 0.0 →" in sortie, (etats, sortie[-300:]))
    shutil.rmtree(d7, ignore_errors=True)

    def sans_outils_purs(depot, lanceur):
        for f in os.listdir(os.path.join(depot, "tests")):
            os.remove(os.path.join(depot, "tests", f))
        for f in ("x.pdf", "y.pdf"):
            with open(os.path.join(depot, "data", f), "wb") as fh:
                fh.write(PDF)
        ecrire(depot, "tests/test_g.py", SUITE_G)
        lancer(depot, lanceur=lanceur)
        return lancer(depot, lanceur=lanceur)[1].get("test_g.py") != "INCHANGÉ"   # le contrôle 7 rougirait

    mut4 = lanceur_src.replace("            if nom in OUTILS_PURS:\n", "            if False:\n")
    chk("7. mutation 4 préparée", mut4 != lanceur_src)
    mutation("7. sans les outils purs, la suite qui relit son PDF redevient « non suivie », rejouée à chaque fois", suivi_src, mut4,
             sans_outils_purs)
else:
    print("     (pdftotext absent : le suivi de pdftotext n'est pas rejoué sur cette machine)")

# ------------------------------------------------------------------ 8. un fichier chargé par son CHEMIN (28/11/2026)
# Des suites du dépôt chargent un fichier par son chemin (importlib.util.spec_from_file_location : le gel des calculs,
# tests/reference_refonte/cas.py ; outils/taille_du_code.py ; outils/parcours_parallele.py ; modules/choix_profile.py…) :
# le module ne reste pas dans sys.modules, et quand son .pyc est à jour Python ne lit QUE le .pyc. Le suivi doit alors
# noter la SOURCE (audit du 28/11/2026 : cinq témoins sur six l'omettaient).
SUITE_I = """import importlib.util, os
racine = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
spec = importlib.util.spec_from_file_location("cible", os.path.join(racine, "outil", "cible.py"))
m = importlib.util.module_from_spec(spec)
spec.loader.exec_module(m)
print(f"RÉSULTAT : {m.Z} OK, 0 échec(s)")
"""


def depot_chemin(dossier, suivi=SUIVI):
    """Un dépôt d'une suite : test_i charge outil/cible.py par son chemin, dont le .pyc est compilé d'avance (hors du
    suivi), à jour (horodatage) : la suite ne lira que lui."""
    import py_compile
    fabriquer(dossier, suivi)
    for f in os.listdir(os.path.join(dossier, "tests")):
        os.remove(os.path.join(dossier, "tests", f))
    os.makedirs(os.path.join(dossier, "outil"), exist_ok=True)
    ecrire(dossier, "outil/cible.py", "Z = 1\n")
    source = os.path.join(dossier, "outil", "cible.py")
    py_compile.compile(source, cfile=importlib.util.cache_from_source(source), doraise=True,
                       invalidation_mode=py_compile.PycInvalidationMode.TIMESTAMP)
    ecrire(dossier, "tests/test_i.py", SUITE_I)


def modifier_cible(dossier):
    # (une autre taille : le .pyc se fie à la taille et à l'horodatage, il ne resservira pas l'ancien code)
    ecrire(dossier, "outil/cible.py", "Z = 2  # modifié\n")


d8 = tempfile.mkdtemp(prefix="lanceur_chemin_")
depot_chemin(d8)
code, etats, fin, sortie = lancer(d8)
ti = temoin(d8, "test_i.py")
chk("8. une suite qui charge un fichier par son chemin, .pyc à jour : verte, suivie, et son témoin nomme la SOURCE "
    "(outil/cible.py)", code == 0 and ti is not None and ti["suivie"] is True and "outil/cible.py" in ti["fichiers"],
    ti and (ti["suivie"], ti["fichiers"]))
chk("8. le .pyc n'est pas une dépendance (le cache n'est que du bruit)", ti is not None and not any("__pycache__" in f for f in ti["fichiers"]),
    ti and ti["fichiers"])
modifier_cible(d8)
code, etats, fin, sortie = lancer(d8, "--pourquoi")
chk("8. la source modifiée → la suite est rejouée (2 OK), et la raison nomme le fichier",
    etats.get("test_i.py") == "VERT" and re.search(r"VERT\s+tests/test_i\.py\s+2 OK", sortie) is not None
    and "outil/cible.py a changé" in sortie, (etats, sortie[-300:]))
shutil.rmtree(d8, ignore_errors=True)


def chemin_sans_traduction(depot, lanceur):
    for f in os.listdir(os.path.join(depot, "tests")):
        os.remove(os.path.join(depot, "tests", f))
    shutil.rmtree(os.path.join(depot, "outil"), ignore_errors=True)
    os.makedirs(os.path.join(depot, "outil"))
    ecrire(depot, "outil/cible.py", "Z = 1\n")
    import py_compile
    source = os.path.join(depot, "outil", "cible.py")
    py_compile.compile(source, cfile=importlib.util.cache_from_source(source), doraise=True,
                       invalidation_mode=py_compile.PycInvalidationMode.TIMESTAMP)
    ecrire(depot, "tests/test_i.py", SUITE_I)
    lancer(depot, lanceur=lanceur)
    modifier_cible(depot)
    return lancer(depot, lanceur=lanceur)[1].get("test_i.py") == "INCHANGÉ"   # à tort : le contrôle 8 le verrait


mut5 = suivi_src.replace("                s = _source(c, cwd)\n                r = _relatif(s, cwd) if s else None\n",
                         "                r = _relatif(c, cwd)\n                r = _source(r, cwd) if r else None\n")
chk("8. mutation 5 préparée (la traduction du .pyc remise après le filtre de __pycache__)", mut5 != suivi_src)
mutation("8. la traduction après le filtre : la source d'un fichier chargé par son chemin manque au témoin, sa "
         "modification passe inaperçue", mut5, lanceur_src, chemin_sans_traduction)

shutil.rmtree(tmp, ignore_errors=True)
print(f"\nRÉSULTAT : {len(OK)} OK, {len(KO)} échec(s)")
sys.exit(1 if KO else 0)
