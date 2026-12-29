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
7. le suivi de pdftotext (13/11/2026) ;
8. (28/11/2026) la VERSION d'un interprète Python lancé par une suite (un faux « python3.99 » dont la version change) est
   gardée au témoin et rejoue la suite ; mutation : sans la comparaison, la suite resterait INCHANGÉE ;
9. les NOMS des contrôles (leurs quatre formes, en multiensemble, mesures neutralisées) sont gardés au témoin ; un compte
   qui ne s'accorde pas au « RÉSULTAT » est dit ; « --comparer » nomme un contrôle retiré et reconnaît un contrôle déplacé
   d'une suite à l'autre ; un témoin après PÉRIMÉ (la suite a changé sans être rejouée) ne prouve rien ; les noms d'une
   suite RETIRÉE doivent se retrouver ailleurs ; plusieurs filtres ; une suite qui sort sans écrire son suivi ne fait pas
   tomber le lanceur ; mutations : sans les noms, le retrait passerait ; sans la règle du témoin périmé, un vieux vert
   servirait de preuve ;
10. « --module » sur un petit dépôt à quatre modules (un registre, un module absorbé) : les suites d'un module par leur nom,
   par le nom du module absorbé, par leurs fichiers lus ; celles qui le touchent (un consommateur) ; les transversales
   dites et non jouées (sauf « --avec-transversales ») ; un fichier commun (lu par les suites de plus de la moitié des
   modules) n'attache personne ; mutations : sans les fichiers lus, sans la règle du commun, sans les modules absorbés,
   sans la règle des transversales — chacune fait rougir le contrôle qui la garde ;
11. (28/11/2026) un module chargé par ``spec_from_file_location`` (hors de sys.modules) dont le .pyc est À JOUR — le
   chargeur ne lit alors que le .pyc, que le suivi écartait (__pycache__) : le module est une dépendance, et son changement
   rejoue la suite ; mutation : sans la conversion du .pyc en sa source, la suite resterait INCHANGÉE (vert périmé) ;
12. (28/11/2026) la sélection d'un module, sur une carte écrite à la main (D1, D2) ;
13. (03/12/2026) une suite qui MEURT sans « RÉSULTAT » est ROUGE, même si un nom de contrôle imprimé avant porte le mot
   « ignorée » ; une suite sortie proprement en se disant ignorée reste IGNORÉE ; chaque suite est jouée avec UN fil de
   calcul (OPENBLAS_NUM_THREADS=1), la valeur posée par qui lance est gardée ; mutations : sans le code de sortie, la suite
   morte serait dite IGNORÉE et le lanceur rendrait 0 ; sans le fil unique, la suite hériterait des fils de la machine.
14. (29/12/2026) une suite qui écrit un OCTET HORS UTF-8 sur sa sortie (le message brut d'une bibliothèque) est lue :
   verte, ses noms au témoin ; et une suite dont le JEU lève est ROUGE, elle seule — les autres sont rendues, le total
   est dit ; mutations : sans la lecture tolérante, la suite à l'octet est rouge ; sans la garde du jeu non plus, le
   lanceur tombe sans verdict ni total (l'état trouvé le 29/12/2026).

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

# ------------------------------------------------------------------ 8. la version des interprètes lancés (28/11/2026)
# Une suite SUIVIE qui lance un autre Python (python3.13, python3.11 : test_api_web_bois, test_flambement_moteur…) : la
# version de cet interprète est gardée au témoin ; une mise à jour rejoue la suite (sinon : un vert périmé).
FAUX_PYTHON = """#!/bin/sh
if [ "$1" = "-c" ] && [ "$2" = %s ]; then cat "$(dirname "$0")/version.txt"; exit 0; fi
exec %s "$@"
"""
SUITE_I = """import os, subprocess
racine = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
p = subprocess.run([os.path.join(racine, "bin", "python3.99"), "-c", "print(1)"], capture_output=True, text=True)
print("OK   le faux interprète répond")
print(f"RÉSULTAT : {int(p.stdout)} OK, 0 échec(s)")
"""


def depot_interprete(dossier, suivi=SUIVI):
    fabriquer(dossier, suivi)
    for f_ in os.listdir(os.path.join(dossier, "tests")):
        os.remove(os.path.join(dossier, "tests", f_))
    os.makedirs(os.path.join(dossier, "bin"))
    chemin = os.path.join(dossier, "bin", "python3.99")
    ecrire(dossier, "bin/python3.99", FAUX_PYTHON % ("'" + L.VERSION_PYTHON + "'", sys.executable))
    os.chmod(chemin, 0o755)
    ecrire(dossier, "bin/version.txt", "3.99.0 (faux, construit le 1er janvier)\n")
    ecrire(dossier, "tests/test_i.py", SUITE_I)


d8 = tempfile.mkdtemp(prefix="lanceur_interp_")
depot_interprete(d8)
code, etats, fin, sortie = lancer(d8)
ti = temoin(d8, "test_i.py")
chk("8. une suite qui lance un autre Python (son propre suivi écrit) est SUIVIE, et la version de cet interprète est au témoin",
    code == 0 and ti is not None and ti["suivie"] is True
    and ti.get("interpretes", {}).get(os.path.join(d8, "bin", "python3.99")) == "3.99.0 (faux, construit le 1er janvier)", ti)
chk("8. un seul interprète gardé : celui que la suite lance", len(ti.get("interpretes", {})) == 1, ti)
code, etats, fin, sortie = lancer(d8)
chk("8. puis rien n'a bougé : inchangée", etats.get("test_i.py") == "INCHANGÉ", etats)
ecrire(d8, "bin/version.txt", "3.99.1 (faux, mis à jour)\n")
code, etats, fin, sortie = lancer(d8, "--pourquoi")
chk("8. l'interprète est mis à jour (sa version change) → la suite est rejouée, et la raison le dit",
    etats.get("test_i.py") == "VERT" and "3.99.0 (faux, construit le 1er janvier) → 3.99.1 (faux, mis à jour)" in sortie, (etats, sortie[-400:]))
chk("8. le témoin porte la version nouvelle", temoin(d8, "test_i.py")["interpretes"].get(os.path.join(d8, "bin", "python3.99")) == "3.99.1 (faux, mis à jour)")
shutil.rmtree(d8, ignore_errors=True)


def sans_interpretes(depot, lanceur):
    depot_interprete(depot, os.path.join(os.path.dirname(depot), "suivi_mut.py"))
    lancer(depot, lanceur=lanceur)
    ecrire(depot, "bin/version.txt", "3.99.1 (faux, mis à jour)\n")
    return lancer(depot, lanceur=lanceur)[1].get("test_i.py") == "INCHANGÉ"      # à tort : le contrôle 8 rougirait


mut5 = lanceur_src.replace("    for commande, v in (temoin.get(\"interpretes\") or {}).items():\n",
                           "    for commande, v in ():\n")
chk("8. mutation 5 préparée", mut5 != lanceur_src)
mutation("8. sans la comparaison des interprètes, une mise à jour de python3.99 laisserait la suite INCHANGÉE (vert périmé)",
         suivi_src, mut5, sans_interpretes)

# ------------------------------------------------------------------ 9. les NOMS des contrôles (28/11/2026)
SUITE_N = """print("OK   premier contrôle")
print("  OK    deuxième contrôle (3.2 s)")
print("  OK   troisième contrôle")
print("OK  quatrième contrôle")
print("OK   premier contrôle")
print("KO   jamais vu (une ligne de texte, pas un contrôle vert)")
print("RÉSULTAT : 5 OK, 0 échec(s)")
"""
SUITE_P = """print("OK   un contrôle de p")
print("RÉSULTAT : 2 OK, 0 échec(s)")
"""
SUITE_X = """import os
print("OK   la suite sort sans passer par atexit")
print("RÉSULTAT : 1 OK, 0 échec(s)", flush=True)
os._exit(0)
"""


def depot_noms(dossier, suivi=SUIVI):
    fabriquer(dossier, suivi)
    for f_ in os.listdir(os.path.join(dossier, "tests")):
        os.remove(os.path.join(dossier, "tests", f_))
    ecrire(dossier, "tests/test_n.py", SUITE_N)
    ecrire(dossier, "tests/test_p.py", SUITE_P)


chk("9. les quatre formes d'une ligne de contrôle vert se lisent, le détail neutralisé (« 3.2 s » → « # s »)",
    L.noms_controles(SUITE_N.replace('print("', "").replace('")', "")) ==
    ["premier contrôle", "deuxième contrôle (3.2 s)", "troisième contrôle", "quatrième contrôle", "premier contrôle"]
    and L.cle_controle("deuxième contrôle (3.2 s)") == "deuxième contrôle (# s)")
d9 = tempfile.mkdtemp(prefix="lanceur_noms_")
depot_noms(d9)
code, etats, fin, sortie = lancer(d9)
tn = temoin(d9, "test_n.py")
chk("9. le témoin garde les noms, en multiensemble (« premier contrôle » deux fois), triés, mesures neutralisées",
    tn is not None and tn["noms"] == sorted(["premier contrôle", "deuxième contrôle (# s)", "troisième contrôle", "quatrième contrôle",
                                             "premier contrôle"]), tn and tn["noms"])
chk("9. un compte de noms lus qui n'est pas celui du « RÉSULTAT » est dit (1 nom lu pour 2 OK), et seulement celui-là",
    re.search(r"VERT\s+tests/test_p\.py.*1 noms lus pour 2 OK", sortie) is not None and "noms lus pour 5 OK" not in sortie, sortie[-600:])
avant = tempfile.mkdtemp(prefix="lanceur_avant_")
shutil.copytree(os.path.join(d9, ".temoin_tests"), os.path.join(avant, ".temoin_tests"))
code_c, _, fin_c, sortie_c = lancer(d9, "--comparer", avant)
chk("9. --comparer, rien n'a changé : mêmes noms, code 0", code_c == 0 and "0 perdu(s)" in sortie_c and "MÊMES" in sortie_c, sortie_c[-400:])
ecrire(d9, "tests/test_n.py", SUITE_N.replace('print("  OK   troisième contrôle")\n', "").replace("5 OK", "4 OK"))
lancer(d9)
code_c, _, fin_c, sortie_c = lancer(d9, "--comparer", avant)
chk("9. un contrôle retiré : --comparer le nomme (« perdu : troisième contrôle »), code 1",
    code_c == 1 and "perdu : troisième contrôle" in sortie_c and "1 perdu(s)" in sortie_c, sortie_c[-500:])
ecrire(d9, "tests/test_p.py", SUITE_P.replace('print("RÉSULTAT', 'print("OK   troisième contrôle")\nprint("RÉSULTAT'))
lancer(d9)
code_c, _, fin_c, sortie_c = lancer(d9, "--comparer", avant)
chk("9. le même contrôle déplacé dans une autre suite : « déplacé », pas perdu — code 0",
    code_c == 0 and "0 perdu(s), 1 déplacé(s)" in sortie_c and "(déplacé dans une autre suite)" in sortie_c, sortie_c[-500:])
os.remove(os.path.join(d9, ".temoin_tests", "test_p.py.json"))
code_c, _, fin_c, sortie_c = lancer(d9, "--comparer", avant)
chk("9. une suite d'avant sans témoin vert après : on ne peut rien prouver — elle est dite, code 1",
    code_c == 1 and "après : pas de témoin vert" in sortie_c, sortie_c[-400:])
chk("9. plusieurs filtres : les suites dont le nom contient l'un d'eux", set(lancer(d9, "test_n", "test_p")[1]) == {"test_n.py", "test_p.py"}
    and set(lancer(d9, "test_n")[1]) == {"test_n.py"})
ecrire(d9, "tests/test_x.py", SUITE_X)
code, etats, fin, sortie = lancer(d9)
chk("9. une suite qui sort sans écrire son suivi (os._exit) : verte, « non suivie », et le lanceur ne tombe pas",
    etats.get("test_x.py") == "VERT" and temoin(d9, "test_x.py") is not None and temoin(d9, "test_x.py")["suivie"] is False
    and "TOTAL" in fin, (etats, sortie[-400:]))
lancer(d9)                                            # (test_p rejouée : son témoin revient)
ecrire(d9, "tests/test_p.py", SUITE_P.replace('print("RÉSULTAT', 'print("OK   troisième contrôle")\nprint("RÉSULTAT') + "# changée\n")
code_c, _, fin_c, sortie_c = lancer(d9, "--comparer", avant)
chk("9. un témoin après PÉRIMÉ (la suite a changé depuis, sans être rejouée) ne prouve rien : il est dit, code 1",
    code_c == 1 and "témoin périmé (tests/test_p.py a changé)" in sortie_c, sortie_c[-500:])
lancer(d9)
os.remove(os.path.join(d9, "tests", "test_p.py"))
code_c, _, fin_c, sortie_c = lancer(d9, "--comparer", avant)
chk("9. une suite RETIRÉE (son vieux témoin traîne encore) : ses noms comptent — introuvables ailleurs, ils sont perdus, code 1",
    code_c == 1 and "perdu : un contrôle de p" in sortie_c and "perdu : troisième contrôle" in sortie_c, sortie_c[-500:])
shutil.rmtree(d9, ignore_errors=True)
shutil.rmtree(avant, ignore_errors=True)


def sans_perime(depot, lanceur):
    depot_noms(depot, os.path.join(os.path.dirname(depot), "suivi_mut.py"))
    lancer(depot, lanceur=lanceur)
    av = os.path.join(os.path.dirname(depot), "avant")
    shutil.copytree(os.path.join(depot, ".temoin_tests"), os.path.join(av, ".temoin_tests"))
    ecrire(depot, "tests/test_n.py", SUITE_N.replace('print("  OK   troisième contrôle")\n', "").replace("5 OK", "4 OK"))
    return lancer(depot, "--comparer", av, lanceur=lanceur)[0] == 0      # à tort : le vieux vert sert de preuve


mut11 = lanceur_src.replace("                    perimes[s] = r\n", "                    pass\n")
chk("9. mutation 11 préparée", mut11 != lanceur_src)
mutation("9. sans la règle du témoin périmé, le vert d'avant le changement prouverait que rien n'est perdu", suivi_src, mut11, sans_perime)


def sans_noms(depot, lanceur):
    depot_noms(depot, os.path.join(os.path.dirname(depot), "suivi_mut.py"))
    lancer(depot, lanceur=lanceur)
    av = os.path.join(os.path.dirname(depot), "avant")
    shutil.copytree(os.path.join(depot, ".temoin_tests"), os.path.join(av, ".temoin_tests"))
    ecrire(depot, "tests/test_n.py", SUITE_N.replace('print("  OK   troisième contrôle")\n', "").replace("5 OK", "4 OK"))
    lancer(depot, lanceur=lanceur)
    return lancer(depot, "--comparer", av, lanceur=lanceur)[0] == 0      # à tort : le retrait passe, le contrôle 9 rougirait


mut6 = lanceur_src.replace("        noms = sorted(cle_controle(n) for n in noms_controles(p.stdout))\n", "        noms = []\n")
chk("9. mutation 6 préparée", mut6 != lanceur_src)
mutation("9. sans les noms au témoin, un contrôle retiré passerait inaperçu de --comparer", suivi_src, mut6, sans_noms)

# ------------------------------------------------------------------ 10. --module (28/11/2026)
# Un petit dépôt à QUATRE modules (alpha, beta, delta, epsilon : un registre), un module absorbé (« vieux » → alpha), un
# fichier d'alpha que les suites des quatre modules lisent (alpha/partage.py : COMMUN), un noyau qu'alpha seul lit.
LIT = """import os
racine = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
for f in %r:
    open(os.path.join(racine, f)).read()
print("OK   %s : un contrôle")
print("RÉSULTAT : 1 OK, 0 échec(s)")
"""
SUITES_M = {
    "test_alpha.py": ["alpha/moteur.py", "alpha/partage.py", "noyau/lourd.py"],
    "test_vieux_moteur.py": ["alpha/partage.py"],                 # (par le NOM du module absorbé, seulement)
    "test_noyau.py": ["noyau/lourd.py"],                          # (par ses FICHIERS : noyau/ n'est lu que par alpha)
    "test_beta.py": ["beta/calcul.py", "alpha/moteur.py", "alpha/partage.py"],   # (beta, et il TOUCHE alpha)
    "test_page_beta.py": ["beta/calcul.py"],                      # (par l'adresse de l'établi de beta)
    "test_delta.py": ["delta/x.py", "alpha/partage.py"],
    "test_epsilon.py": ["epsilon/y.py", "alpha/partage.py"],
    "test_tout.py": ["alpha/moteur.py", "beta/calcul.py", "delta/x.py", "epsilon/y.py"],   # (TRANSVERSALE)
    "test_outil.py": ["alpha/partage.py"],                        # (le seul fichier commun : sans module)
}


def depot_modules(dossier, suivi=SUIVI):
    fabriquer(dossier, suivi)
    for f_ in os.listdir(os.path.join(dossier, "tests")):
        os.remove(os.path.join(dossier, "tests", f_))
    for d in ("api_web", "alpha", "beta", "delta", "epsilon", "noyau", os.path.join("site", "web")):
        os.makedirs(os.path.join(dossier, d), exist_ok=True)
    shutil.copy(os.path.join(RACINE, "api_web", "registre.py"), os.path.join(dossier, "api_web", "registre.py"))
    ecrire(dossier, "api_web/__init__.py", "")
    for cle, page in (("alpha", "alpha"), ("beta", "page-beta"), ("delta", "delta"), ("epsilon", "epsilon")):
        ecrire(dossier, f"api_web/{cle}.py", f'MODULE = "{cle}"\nPAGE = "{page}"\n')
    ecrire(dossier, "site/web/constantes_site.py", 'REDIRECTIONS = {"vieux": "alpha"}\n')
    for f_ in ("alpha/moteur.py", "alpha/partage.py", "beta/calcul.py", "delta/x.py", "epsilon/y.py", "noyau/lourd.py"):
        ecrire(dossier, f_, "X = 1\n")
    for s_, fs in SUITES_M.items():
        ecrire(dossier, "tests/" + s_, LIT % (fs, s_))


def classement(sortie):
    """{suite : « propre » | « le touche » | « transversale »} des lignes que « --module <clé> » écrit."""
    return {m.group(2): m.group(1) for m in re.finditer(r"^   (propre|le touche|transversale)\s+tests/(test_\w+\.py)", sortie, re.M)}


d10 = tempfile.mkdtemp(prefix="lanceur_modules_")
depot_modules(d10)
lancer(d10)                                           # (les témoins : ce que chaque suite lit)
code, etats, fin, sortie = lancer(d10, "--module", "alpha", "--tout")
cl = classement(sortie)
chk("10. --module alpha : ses suites par le nom (test_alpha), par le nom du module absorbé (test_vieux_moteur), par ses fichiers lus "
    "(test_noyau : noyau/ n'est lu que par les suites d'alpha)",
    cl.get("test_alpha.py") == "propre" and cl.get("test_vieux_moteur.py") == "propre" and cl.get("test_noyau.py") == "propre", cl)
chk("10. --module alpha : la raison est dite (par son nom, par ses fichiers lus : noyau/lourd.py)",
    re.search(r"test_noyau\.py\s+par ses fichiers lus : noyau/lourd\.py", sortie) is not None and "par son nom" in sortie, sortie[:900])
chk("10. --module alpha : un consommateur (test_beta lit alpha/moteur.py) le touche, et il est joué",
    cl.get("test_beta.py") == "le touche" and etats.get("test_beta.py") == "VERT", (cl, etats))
chk("10. --module alpha : la transversale (test_tout lit les fichiers des quatre modules) est dite, et NON jouée",
    cl.get("test_tout.py") == "transversale" and "test_tout.py" not in etats, (cl, etats))
chk("10. --module alpha : les autres modules et le fichier commun n'y sont pas (delta, epsilon, outil, page_beta)",
    not {"test_delta.py", "test_epsilon.py", "test_outil.py", "test_page_beta.py"} & (set(cl) | set(etats))
    and set(etats) == {"test_alpha.py", "test_vieux_moteur.py", "test_noyau.py", "test_beta.py"}, (cl, etats))
code, etats, fin, sortie = lancer(d10, "--module", "alpha", "--avec-transversales", "--tout")
chk("10. --avec-transversales : la transversale est jouée aussi", etats.get("test_tout.py") == "VERT", etats)
code, etats, fin, sortie = lancer(d10, "--module", "alpha")
chk("10. --module respecte le témoin : sans changement, les suites du module sont INCHANGÉES",
    set(etats.values()) == {"INCHANGÉ"} and len(etats) == 4, etats)
code, etats, fin, sortie = lancer(d10, "--module", "vieux", "--tout")
chk("10. --module vieux (le module absorbé) : c'est alpha", "module alpha :" in sortie and set(etats) == {"test_alpha.py", "test_vieux_moteur.py",
                                                                                                         "test_noyau.py", "test_beta.py"}, sortie[:300])
code, etats, fin, sortie = lancer(d10, "--module", "beta", "--tout")
chk("10. --module beta : test_beta et test_page_beta (l'adresse de son établi) ; ni alpha ni ses suites",
    set(classement(sortie)) - {"test_tout.py"} == {"test_beta.py", "test_page_beta.py"}, classement(sortie))
code, etats, fin, sortie = lancer(d10, "--module")
chk("10. --module sans clé : chaque module et ses suites, les transversales, les suites sans module — rien n'est joué",
    code == 0 and not etats and "alpha  (vieux) : 3 suites propres, 1 qui le touchent" in sortie
    and re.search(r"transversales \(1.*: tout", sortie) and re.search(r"sans module \(1\) : outil", sortie), sortie)
p_ = subprocess.run([sys.executable, LANCEUR, "--racine", d10, "--module", "inconnu"], capture_output=True, text=True)
chk("10. un module inconnu est refusé, et le registre est dit", p_.returncode != 0 and "module inconnu" in p_.stderr and "alpha" in p_.stderr, p_.stderr)
shutil.rmtree(d10, ignore_errors=True)


def scenario_module(attendu):
    def sc(depot, lanceur):
        depot_modules(depot, os.path.join(os.path.dirname(depot), "suivi_mut.py"))
        lancer(depot, lanceur=lanceur)
        sortie = lancer(depot, "--module", "alpha", "--tout", lanceur=lanceur)[3]
        return attendu(classement(sortie))
    return sc


mut7 = lanceur_src.replace("    lus = {s: fichiers_lus(racine, s) for s in suites}\n", "    lus = {s: None for s in suites}\n")
chk("10. mutation 7 préparée", mut7 != lanceur_src)
# (28/11/2026 : depuis la relecture D1, une suite dont on ne sait pas ce qu'elle lit est jouée « par prudence » ; sans les
#  fichiers lus, test_noyau n'est donc plus PROPRE à alpha — elle n'y est plus que par prudence)
mutation("10. sans les fichiers lus (le nom seul), test_noyau n'est plus une suite propre d'alpha",
         suivi_src, mut7, scenario_module(lambda c: c.get("test_noyau.py") != "propre"))
mut8 = lanceur_src.replace("    communs = {x for x, m in lecteurs.items() if len(m) > moitie}\n", "    communs = set()\n")
chk("10. mutation 8 préparée", mut8 != lanceur_src)
mutation("10. sans la règle du commun, alpha/partage.py attacherait delta, epsilon et outil à alpha",
         suivi_src, mut8, scenario_module(lambda c: {"test_delta.py", "test_epsilon.py", "test_outil.py"} <= set(c)))
mut9 = lanceur_src.replace("    for ancien, vers in modules_absorbes(racine).items():\n", "    for ancien, vers in {}.items():\n")
chk("10. mutation 9 préparée", mut9 != lanceur_src)
mutation("10. sans les modules absorbés, test_vieux_moteur n'est plus d'alpha", suivi_src, mut9,
         scenario_module(lambda c: "test_vieux_moteur.py" not in c))
mut10 = lanceur_src.replace("    transversales = {s for s, d in modules_de.items() if len(d) > moitie}\n", "    transversales = set()\n")
chk("10. mutation 10 préparée", mut10 != lanceur_src)
mutation("10. sans la règle des transversales, test_tout serait joué comme s'il touchait alpha seul", suivi_src, mut10,
         scenario_module(lambda c: c.get("test_tout.py") == "le touche"))

# ------------------------------------------------------------------ 11. un module chargé à la main, son .pyc à jour (28/11/2026)
SUITE_S = """import importlib.util, os
racine = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
s = importlib.util.spec_from_file_location("charge", os.path.join(racine, "pkg", "charge.py"))
m = importlib.util.module_from_spec(s)
s.loader.exec_module(m)
print("OK   le module chargé à la main répond")
print(f"RÉSULTAT : {m.N} OK, 0 échec(s)")
"""


def depot_spec(dossier, suivi=SUIVI):
    fabriquer(dossier, suivi)
    for f_ in os.listdir(os.path.join(dossier, "tests")):
        os.remove(os.path.join(dossier, "tests", f_))
    ecrire(dossier, "pkg/charge.py", "N = 1\n")
    ecrire(dossier, "tests/test_s.py", SUITE_S)
    # (le .pyc À JOUR avant le premier passage : le chargeur ne relira pas la source)
    subprocess.run([sys.executable, "-c", "import py_compile, sys; py_compile.compile(sys.argv[1], doraise=True)",
                    os.path.join(dossier, "pkg", "charge.py")], check=True)


d11 = tempfile.mkdtemp(prefix="lanceur_spec_")
depot_spec(d11)
code, etats, fin, sortie = lancer(d11)
chk("11. un module chargé par spec_from_file_location, son .pyc à jour : il est une dépendance de la suite (sa source, pas le .pyc)",
    code == 0 and "pkg/charge.py" in (temoin(d11, "test_s.py") or {}).get("fichiers", {})
    and not any("__pycache__" in x for x in (temoin(d11, "test_s.py") or {}).get("fichiers", {})), temoin(d11, "test_s.py"))
ecrire(d11, "pkg/charge.py", "N = 2  # changé\n")
code, etats, fin, sortie = lancer(d11, "--pourquoi")
chk("11. le module change → la suite est rejouée (la raison le nomme), et son compte suit (2 OK)",
    etats.get("test_s.py") == "VERT" and "pkg/charge.py a changé" in sortie and re.search(r"VERT\s+tests/test_s\.py\s+2 OK", sortie), sortie[-400:])
shutil.rmtree(d11, ignore_errors=True)


def sans_pyc(depot, lanceur):
    depot_spec(depot, os.path.join(os.path.dirname(depot), "suivi_mut.py"))
    lancer(depot, lanceur=lanceur)
    ecrire(depot, "pkg/charge.py", "N = 2  # changé\n")
    return lancer(depot, lanceur=lanceur)[1].get("test_s.py") == "INCHANGÉ"      # à tort : le contrôle 11 rougirait


mut12 = suivi_src.replace("                r = _relatif(_source(c, cwd), cwd)\n", "                r = _relatif(c, cwd)\n")
chk("11. mutation 12 préparée", mut12 != suivi_src)
mutation("11. sans la conversion du .pyc en sa source, le module chargé à la main échappe au suivi : sa suite resterait INCHANGÉE",
         mut12, lanceur_src, sans_pyc)

# 12. relecture du 28/11/2026 : la sélection d'un module (fonction pure, sur une carte écrite à la main)
#  D1 — une suite SANS témoin (rouge au dernier passage, ou jamais jouée) n'est jamais oubliée : on ne sait pas ce qu'elle lit ;
#  D2 — une suite qui NOMME un module et lit les fichiers du module demandé le touche, même si elle lit beaucoup de modules.
carte_ = {"par_nom": {"tests/test_alpha.py": "alpha", "tests/test_beta.py": "beta", "tests/test_gamma.py": "gamma",
                      "tests/test_tout.py": None},
          "lus": {"tests/test_alpha.py": {"alpha/m.py"}, "tests/test_beta.py": None, "tests/test_gamma.py": {"alpha/m.py", "x"},
                  "tests/test_tout.py": {"alpha/m.py", "x"}},
          "modules_de": {"tests/test_alpha.py": {"alpha": ["alpha/m.py"]}, "tests/test_beta.py": {},
                         "tests/test_gamma.py": {"alpha": ["alpha/m.py"]}, "tests/test_tout.py": {"alpha": ["alpha/m.py"], "beta": ["beta/m.py"], "gamma": ["gamma/m.py"]}},
          "transversales": {"tests/test_gamma.py", "tests/test_tout.py"}}
r_ = L.suites_du_module(carte_, "alpha")
chk("12. D1 : une suite sans témoin (test_beta, rouge au dernier passage) est jouée par prudence avec le module",
    "tests/test_beta.py" in r_["touchent"] and "sans témoin" in r_["touchent"]["tests/test_beta.py"], r_)
chk("12. D2 : une suite qui nomme un autre module et lit celui-ci le touche, même transversale ; une transversale sans nom reste à part",
    "tests/test_gamma.py" in r_["touchent"] and "tests/test_tout.py" in r_["transversales"] and "tests/test_alpha.py" in r_["propres"], r_)
src_ = open(LANCEUR, encoding="utf-8").read()
for nom_, a_, b_ in (("D1", 'elif carte["lus"].get(s) is None:', 'elif False:'),
                     ("D2", '(s in carte["transversales"] and nomme is None)', 's in carte["transversales"]')):
    chk(f"12. mutation {nom_} préparée (le texte existe une fois)", src_.count(a_) == 1)
    ns_ = {}
    exec(compile(src_.replace(a_, b_), "lancer_mute", "exec"), ns_)
    rm_ = ns_["suites_du_module"](carte_, "alpha")
    chk(f"12. mutation {nom_} : le contrôle la voit", ("tests/test_beta.py" not in rm_["touchent"]) if nom_ == "D1" else ("tests/test_gamma.py" not in rm_["touchent"]), rm_)

# ------------------------------------------------------------------ 13. une suite qui meurt ; un fil de calcul par suite (03/12/2026)
# Trouvés par le passage de fin de lot du 03/12/2026. tests/test_moteur_partage.py, tombée sur un délai dépassé, a été dite
# IGNORÉE — trois de ses noms de contrôle portent « ignorée » — et n'a pas compté comme rouge. Et quatre suites de front,
# chacune avec les quatre fils d'OpenBLAS, ont mis 1 641 s là où l'une d'elles en met 22 seule (docs/TESTS.md).
SUITE_MORTE = 'print("OK   une clé mal formée est ignorée")\nraise RuntimeError("délai dépassé")\n'
SUITE_IGNOREE = 'print("suite ignorée : l\'outil manque")\n'
SUITE_FILS = 'import os\nprint("RÉSULTAT : " + os.environ.get("OPENBLAS_NUM_THREADS", "0") + " OK, 0 échec(s)")\n'
ETAT_SUITE = re.compile(r"(INCHANGÉ|VERT|ROUGE|IGNORÉ)\s+tests/(test_\w+\.py)")


def depot_13(dossier, suivi=SUIVI):
    fabriquer(dossier, suivi)
    for f_ in os.listdir(os.path.join(dossier, "tests")):
        os.remove(os.path.join(dossier, "tests", f_))
    ecrire(dossier, "tests/test_morte.py", SUITE_MORTE)
    ecrire(dossier, "tests/test_ignoree.py", SUITE_IGNOREE)
    ecrire(dossier, "tests/test_fils.py", SUITE_FILS)


def lancer_fils(dossier, *filtres, valeur=None, lanceur=LANCEUR):
    """Le lanceur dans un environnement où OPENBLAS_NUM_THREADS est ABSENT (None) ou posé à ``valeur`` — la suite du lanceur
    peut elle-même être jouée par le lanceur, qui la pose ; rend (code, {suite: état}, sortie)."""
    env = {k: v for k, v in os.environ.items() if k != "OPENBLAS_NUM_THREADS"}
    if valeur is not None:
        env["OPENBLAS_NUM_THREADS"] = valeur
    p = subprocess.run([sys.executable, lanceur, "--racine", dossier, "--tout", *filtres], capture_output=True, text=True, cwd=RACINE, env=env)
    trouves = (ETAT_SUITE.match(l) for l in p.stdout.splitlines())
    return p.returncode, {m.group(2): m.group(1) for m in trouves if m}, p.stdout + p.stderr


d13 = tempfile.mkdtemp(prefix="lanceur_fils_")
depot_13(d13)
code, etats, sortie = lancer_fils(d13)
chk("13. une suite qui MEURT sans « RÉSULTAT » est ROUGE (le lanceur rend 1, pas de témoin), même si un nom de contrôle imprimé avant porte « ignorée »",
    code == 1 and etats.get("test_morte.py") == "ROUGE" and temoin(d13, "test_morte.py") is None, (code, etats, sortie[-300:]))
chk("13. chaque suite est jouée avec UN fil de calcul (OPENBLAS_NUM_THREADS=1) quand rien n'est posé",
    re.search(r"VERT\s+tests/test_fils\.py\s+1 OK", sortie) is not None, sortie[-400:])
code, etats, sortie = lancer_fils(d13, "ignoree", "fils", valeur="3")
chk("13. une suite sortie proprement en se disant ignorée reste IGNORÉE : sans témoin, et le lanceur ne rougit pas pour elle (code 0)",
    code == 0 and etats.get("test_ignoree.py") == "IGNORÉ" and temoin(d13, "test_ignoree.py") is None and "test_morte.py" not in etats, (code, etats))
chk("13. la valeur déjà posée par qui lance est gardée (3 fils demandés, 3 fils reçus)",
    re.search(r"VERT\s+tests/test_fils\.py\s+3 OK", sortie) is not None, sortie[-400:])
shutil.rmtree(d13, ignore_errors=True)


def sans_code_de_sortie(depot, lanceur):
    depot_13(depot, os.path.join(os.path.dirname(depot), "suivi_mut.py"))
    code, etats, _ = lancer_fils(depot, lanceur=lanceur)
    return code == 0 and etats.get("test_morte.py") == "IGNORÉ"      # à tort : le contrôle 13 rougirait


def sans_fil_unique(depot, lanceur):
    depot_13(depot, os.path.join(os.path.dirname(depot), "suivi_mut.py"))
    return re.search(r"VERT\s+tests/test_fils\.py\s+0 OK", lancer_fils(depot, lanceur=lanceur)[2]) is not None


mut13 = lanceur_src.replace(" and not m and p.returncode == 0\n", " and not m\n")
chk("13. mutation 13 préparée", mut13 != lanceur_src)
mutation("13. sans le code de sortie, la suite morte serait dite IGNORÉE et le lanceur rendrait 0", suivi_src, mut13, sans_code_de_sortie)
mut14 = lanceur_src.replace('    env.setdefault(FILS_DE_CALCUL, "1")\n', "")
chk("13. mutation 14 préparée", mut14 != lanceur_src)
mutation("13. sans le fil unique, la suite hériterait des fils de la machine (variable absente)", suivi_src, mut14, sans_fil_unique)

# ------------------------------------------------------------------ 14. un octet hors UTF-8 ; un jeu qui lève (29/12/2026)
# Trouvés par la porte de l'étape 5 de la migration, le 29/12/2026. tests/test_note_assemblages.py abîme exprès les pages
# d'un rapport (une mutation) : MuPDF écrit alors ses messages bruts sur la sortie, et l'un d'eux portait l'octet 0xB0. Lu
# strictement, cet octet a fait TOMBER le lanceur : les suites encore à rendre ont tourné sept minutes pour rien, sans
# verdict, sans témoin, sans total.
SUITE_OCTET = ('import os, sys\nprint("OK   premier contrôle")\nsys.stdout.flush()\n'
               'os.write(1, b"MuPDF error: syntax error: unknown keyword: \'+YY#\\xb0\'\\n")\n'
               'print("OK   second contrôle")\nprint("RÉSULTAT : 2 OK, 0 échec(s)")\n')


def depot_14(dossier, suivi=SUIVI):
    fabriquer(dossier, suivi)
    for f_ in os.listdir(os.path.join(dossier, "tests")):
        os.remove(os.path.join(dossier, "tests", f_))
    ecrire(dossier, "tests/test_octet.py", SUITE_OCTET)
    ecrire(dossier, "tests/test_autre.py", VERTE)


d14 = tempfile.mkdtemp(prefix="lanceur_octet_")
depot_14(d14)
code, etats, sortie = lancer_fils(d14)
t14 = temoin(d14, "test_octet.py")
chk("14. une suite qui écrit un octet hors UTF-8 sur sa sortie (le message brut d'une bibliothèque) est LUE : verte, ses deux noms "
    "au témoin, l'autre suite rendue, le total dit — le lanceur ne tombe pas",
    code == 0 and etats == {"test_octet.py": "VERT", "test_autre.py": "VERT"} and t14 is not None and len(t14["noms"]) == 2
    and "TOTAL : 3 OK, 0 échec(s)" in sortie and "Traceback" not in sortie, (code, etats, sortie[-300:]))
shutil.rmtree(d14, ignore_errors=True)


def sans_lecture_toleree(depot, lanceur):
    depot_14(depot, os.path.join(os.path.dirname(depot), "suivi_mut.py"))
    code, etats, sortie = lancer_fils(depot, lanceur=lanceur)
    # la suite à l'octet n'est plus verte (le contrôle 14 rougirait) — ELLE SEULE : l'autre est rendue, le total est dit
    return (code == 1 and etats == {"test_octet.py": "ROUGE", "test_autre.py": "VERT"} and "UnicodeDecodeError" in sortie
            and "TOTAL : 1 OK, 1 échec(s)" in sortie and "Traceback" not in sortie)


def sans_garde_du_jeu(depot, lanceur):
    depot_14(depot, os.path.join(os.path.dirname(depot), "suivi_mut.py"))
    code, etats, sortie = lancer_fils(depot, lanceur=lanceur)
    return code not in (0, 1) or ("TOTAL :" not in sortie and "Traceback" in sortie)    # le lanceur tombe : aucun total


mut15 = lanceur_src.replace(', encoding="utf-8", errors="replace",\n', ",\n")
chk("14. mutation 15 préparée", mut15 != lanceur_src)
mutation("14. sans la lecture tolérante, la suite à l'octet est ROUGE, sa raison dite (UnicodeDecodeError) — elle seule : l'autre "
         "suite est rendue et le total est dit", suivi_src, mut15, sans_lecture_toleree)
mut16 = mut15.replace("            except Exception as e:\n", "            except ZeroDivisionError as e:\n")
chk("14. mutation 16 préparée", mut16 != mut15)
mutation("14. sans la garde du jeu non plus, le lanceur TOMBE : ni verdict, ni total (l'état trouvé le 29/12/2026)",
         suivi_src, mut16, sans_garde_du_jeu)

shutil.rmtree(tmp, ignore_errors=True)
print(f"\nRÉSULTAT : {len(OK)} OK, {len(KO)} échec(s)")
sys.exit(1 if KO else 0)
