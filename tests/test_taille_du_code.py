# -*- coding: utf-8 -*-
"""La TAILLE DU CODE (``outils/taille_du_code.py``, demande du propriétaire du 13/11/2026 : voir, lot après lot, la
réduction du code module par module).

1. Le COMPTE d'une ligne de code, sur des extraits connus : ni ligne vide, ni commentaire, ni docstring (Python) ; ni
   commentaire // ou /* … */ (JavaScript, CSS) ; une chaîne sur plusieurs lignes qui n'est pas une docstring compte.
2. Le SITE est entièrement rangé : chaque fichier que la page charge tombe dans un groupe (un fichier sans règle lève
   ValueError — le tableau ne peut pas oublier du code) ; un fichier inventé hors des règles est bien refusé ; la note PDF
   ENTIÈRE est du site (chaque fichier du dépôt que ``note.zip`` expédie — les générateurs ne sont pas du Streamlit).
3. Le TABLEAU dit le total du site = la somme des modules et du code commun ; hors du site, à part : les outils, les
   tests ; chaque ligne de code suivie (hors des bibliothèques déposées) est comptée UNE fois. Un groupe vide n'a pas de
   ligne, sauf face à une mesure de référence qui en avait (son retrait se lit dans l'écart).
4. HORS DU SITE, les groupes disent vrai : « Streamlit » et « seuls des tests » sont VIDES depuis le retrait de
   l'application Streamlit (27/12/2026, migration vers le seul site, étape 3) et doivent le rester — un fichier de
   modules/ ou d'acier/ que la page ne charge pas est du code que rien ne charge.
5. L'HISTORIQUE (``docs/site/taille_du_code.json``) : des mesures datées, la première est celle d'avant l'unification ;
   la règle de compte a changé le 28/11/2026, et ``--comparer`` compare à la première mesure de la même règle.

    python3 tests/test_taille_du_code.py
"""
import ast
import importlib.util
import json
import os
import sys
import warnings

RACINE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, RACINE)
_spec = importlib.util.spec_from_file_location("taille_du_code", os.path.join(RACINE, "outils", "taille_du_code.py"))
T = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(T)

OK, KO = [], []


def chk(nom, cond, info=""):
    (OK if cond else KO).append((nom, info))
    print(("OK   " if cond else "KO   ") + nom + ("" if cond else f"  | {str(info)[:300]}"))


print("=== 1 · Ce qui compte pour une ligne de code")
PY = '''"""La docstring du module,
sur deux lignes."""
import os  # un commentaire en bout de ligne : la ligne compte


# un commentaire seul
def f(x):
    """La docstring de la fonction."""
    texte = """une chaîne
sur deux lignes"""
    return x + 1


class A:
    """La docstring de la classe."""
    y = 2
'''
chk("Python : 7 lignes de code (import, def, la chaîne « texte » sur 2 lignes, return, class, y) — docstrings, "
    "commentaires et lignes vides ôtés", T._lignes_python(PY) == 7, T._lignes_python(PY))
JS = """// un commentaire
const a = 1;  // en bout de ligne : compte

/* un bloc
   sur deux lignes */
function f() { return a; }
/* court */ const b = 2;
"""
chk("JavaScript : 3 lignes de code (const a, function, const b après un bloc fermé)", T._lignes_js_css(JS, True) == 3,
    T._lignes_js_css(JS, True))
CSS = """/* titre */
.a { color: red; }

/* bloc
   long */
.b {
  margin: 0;
}
"""
chk("CSS : 4 lignes de code (les deux règles, leur contenu ; les blocs /* */ ôtés)", T._lignes_js_css(CSS, False) == 4,
    T._lignes_js_css(CSS, False))

print("=== 2 · Le site est entièrement rangé")
suivis = T._suivis()
site = T.fichiers_du_site(suivis)
sans = []
for f in site:
    try:
        T.groupe_de(f)
    except ValueError:
        sans.append(f)
chk(f"chacun des {len(site)} fichiers du site tombe dans un groupe (un module de l'accueil, les bibliothèques, le commun)",
    not sans and len(site) > 300, sans[:5])
try:
    T.groupe_de("api_web/module_invente.py")
    refuse = False
except ValueError:
    refuse = True
chk("un fichier qu'aucune règle ne range est REFUSÉ (ValueError) : le tableau ne l'oublie pas en silence", refuse)
chk("la dalle et la prédalle sont un seul groupe ; la poutre le sien (les moteurs, l'écran, la note PDF)",
    T.groupe_de("beton/predalle/moteur.py") == T.groupe_de("api_web/dalle.py") == T.groupe_de("api_web/note_dalle.py") == "dalle"
    and T.groupe_de("beton/poutre/moteur.py") == T.groupe_de("api_web/note_poutre.py") == "poutre")
chk("la règle de position des armatures (beton/position.py, lot 3 du 13/11/2026), partagée par la poutre et les dalles, est du "
    "code COMMUN — comme api_web/commun.py qui la lit", T.groupe_de("beton/position.py") == T.groupe_de("api_web/commun.py") == "commun")
chk("le Générateur SAF a son groupe (le moteur saf/, l'écran, la note, les gestes du plan) ; les châssis de grue sont rangés "
    "avec les bibliothèques ; le carnet d'un module est du code commun ; les plans des fondations de grues gardent le leur",
    T.groupe_de("saf/fondation_grue/plaque.py") == T.groupe_de("api_web/saf_resultat.py") == T.groupe_de("site/web/js/plan.js")
    == T.groupe_de("site/web/css/modules/saf.css") == "saf" and T.groupe_de("grues/chassis/acces.py") == "bibliotheques"
    and T.groupe_de("site/web/js/carnet.js") == "commun" and T.groupe_de("site/web/js/plans.js") == "fondation_grue")
# la note PDF entière (audit du 28/11/2026 : 19 de ses fichiers étaient rangés « Streamlit », 2 nulle part)
note = T.fichiers_de_la_note(suivis)
dans_site = set(site)
chk(f"la NOTE PDF est du site : chacun des {len(note)} fichiers du dépôt que note.zip expédie (les générateurs des notes, "
    "leurs méthodes, ndc_pdf) est compté dans le site",
    len(note) >= 30 and set(note) <= dans_site and {"acier/corniere/note_a3.py", "acier/garde_corps/note.py",
                                                     "acier/soudures/note.py", "plancher/charges/note.py"} <= set(note),
    (len(note), sorted(set(note) - dans_site)[:5]))
# (29/12/2026, étape 5 — la suite SUIT : la note des dalles était modules/export_pdf_dalle.py, retiré avec le second calcul)
chk("chaque générateur de note est rangé avec son module : celui des dalles (api_web/note_dalle.py) avec les dalles, "
    "le rapport d'un projet d'assemblages avec les assemblages, la note du plancher et son peintre avec le plancher, celle "
    "des soudures avec les soudures",
    T.groupe_de("api_web/note_dalle.py") == "dalle" and T.groupe_de("acier/rapport_projet.py") == "assemblages"
    and T.groupe_de("plancher/charges/note.py") == T.groupe_de("plancher/charges/peintre.py") == "plancher"
    and T.groupe_de("acier/soudures/note.py") == "soudures" and T.groupe_de("acier/corniere/note_a3.py") == "corniere"
    and T.groupe_de("acier/garde_corps/note.py") == "garde_corps")

print("=== 3 · Le tableau")
with warnings.catch_warnings():
    warnings.simplefilter("ignore")
    m = T.mesurer()
tab = T.tableau(m)
total = sum(m[c][0] for c, _ in T.GROUPES)
# (27/12/2026, étape 3 de la migration — la suite SUIT : « Streamlit seul » et « seuls des tests » sont vides, un groupe
#  vide n'a plus de ligne)
chk("le total du site = la somme des modules et du code commun ; hors du site à part (outils, tests), hors du total ; un "
    "groupe hors du site n'a sa ligne que s'il a des fichiers",
    f"**{T._nb(total)}**" in tab and all(nom in tab for _, nom in T.GROUPES)
    and all((nom in tab) == (m[c][2] > 0) for c, nom in T.HORS_SITE)
    and all(m[c][0] > 0 for c in ("outils", "tests")), tab[-600:])
chk("chaque module de l'accueil a du code (aucun groupe vide : une règle qui ne reconnaîtrait plus ses fichiers se voit)",
    all(m[c][0] > 0 for c, _ in T.GROUPES), [c for c, _ in T.GROUPES if m[c][0] == 0])
code_suivi = [f for f in suivis if f.endswith(T.CODE) and not T.TIERS.search(f)]
attendu = sum(T.compter(f)[0] for f in code_suivi)
chk(f"chaque ligne de code suivie est comptée UNE fois : la somme de tous les groupes = celle des {len(code_suivi)} fichiers "
    "de code du dépôt (hors des bibliothèques déposées, site/web/vendor)", sum(v[0] for v in m.values()) == attendu,
    (sum(v[0] for v in m.values()), attendu))
sans_groupe = []
for f in suivis:
    if f not in dans_site:
        try:
            T.groupe_hors_site(f)
        except ValueError:
            sans_groupe.append(f)
try:
    T.groupe_hors_site("dossier_invente/outil.py")
    refuse_hors = False
except ValueError:
    refuse_hors = True
chk("hors du site aussi, un fichier de code qu'aucune règle ne range est REFUSÉ (ValueError) ; aucun ne l'est aujourd'hui ; "
    "les bibliothèques déposées et les données ne sont pas du code compté",
    refuse_hors and not sans_groupe and T.groupe_hors_site("site/web/vendor/pyodide-0.29.5/pyodide.js") is None
    and T.groupe_hors_site("beton_classes.json") is None, sans_groupe[:5])

print("=== 4 · Hors du site, les groupes disent vrai")
SUIVIS = set(suivis)


def importes(chemin):
    """Les fichiers du dépôt qu'un fichier Python importe, d'après son arbre (import, from … import, relatifs compris ;
    les imports paresseux dans une fonction aussi)."""
    with open(os.path.join(RACINE, chemin), encoding="utf-8") as f_:
        texte = f_.read()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        arbre = ast.parse(texte)
    paquet = chemin.split("/")[:-1]
    noms = set()
    for n in ast.walk(arbre):
        if isinstance(n, ast.Import):
            noms.update(a.name for a in n.names)
        elif isinstance(n, ast.ImportFrom):
            base = paquet[:len(paquet) - (n.level - 1)] if n.level else []
            mod = ".".join(base + ([n.module] if n.module else []))
            noms.add(mod)
            noms.update(f"{mod}.{a.name}" if mod else a.name for a in n.names)
    out = set()
    for nom in noms:
        p = nom.replace(".", "/")
        out.update(c for c in (p + ".py", p + "/__init__.py") if c in SUIVIS)
    return out


groupes_hs = {f: T.groupe_hors_site(f) for f in suivis if f not in dans_site and f.endswith(".py")}
streamlit = {f for f, g in groupes_hs.items() if g == "streamlit"}
tests_seuls = {f for f, g in groupes_hs.items() if g == "tests_seuls"}
# (27/12/2026, migration vers le seul site, étape 3 — la suite SUIT : les deux groupes rangeaient le code que seul
#  Streamlit chargeait, 66 fichiers, et celui que seuls des tests chargeaient, 5 fichiers ; l'application est retirée. Les
#  deux contrôles « aucun fichier du site ne les importe » deviennent « ils sont vides » : la règle attrape-tout de
#  modules/ et d'acier/ fait de ce groupe la garde du code que rien ne charge.)
chk("« Streamlit » est VIDE depuis le retrait de l'application : plus aucun fichier de modules/ ni d'acier/ que la page ne "
    "charge pas (un fichier qui y retombe est du code que rien ne charge) ; streamlit_app.py n'existe plus",
    not streamlit and "streamlit_app.py" not in SUIVIS, sorted(streamlit)[:5])
chk("« seuls des tests » est VIDE lui aussi : l'ancien moteur du choix de profilé est retiré, l'aide de parité des doubles "
    "cornières est rangée dans tests/", not tests_seuls and "tests/parite_double_corniere.py" in SUIVIS
    and not any(x.startswith("acier/choix_profil/") for x in SUIVIS), sorted(tests_seuls)[:5])
ref_ = T.reference(T._historique())
tab_c = T.tableau(m, ref_["groupes"], "essai")
chk("face à la première mesure de la règle, le tableau GARDE la ligne des deux groupes vidés : le retrait de Streamlit se "
    "lit dans la colonne des écarts (« −" + T._nb(ref_["groupes"]["streamlit"][0]) + " »)",
    all(nom in tab_c for c, nom in T.HORS_SITE) and ref_["groupes"]["streamlit"][0] > 15000
    and "−" + T._nb(ref_["groupes"]["streamlit"][0]) in tab_c and "−" + T._nb(ref_["groupes"]["tests_seuls"][0]) in tab_c,
    tab_c[-700:])
# (29/12/2026, étape 5 — la suite SUIT : la chaîne lue passait par modules/export_pdf_dalle.py, retiré ; une autre chaîne
#  réelle, dont le premier maillon est un import paresseux)
chk("le relevé des imports voit un import réel (contrôle du relevé lui-même : api_web/note_dalle.py importe "
    "ndc_pdf/data.py — dans une fonction —, qui importe acier/formats.py et ndc_pdf/riche.py)",
    "ndc_pdf/data.py" in importes("api_web/note_dalle.py")
    and {"acier/formats.py", "ndc_pdf/riche.py"} <= set(importes("ndc_pdf/data.py")),
    (sorted(importes("api_web/note_dalle.py"))[:8], sorted(importes("ndc_pdf/data.py"))))

print("=== 5 · L'historique des mesures")
with open(T.HISTORIQUE, encoding="utf-8") as f_:
    h = json.load(f_)["mesures"]
chk("l'historique est daté, la première mesure est celle d'avant l'unification (13/11/2026) et nomme son commit",
    h and h[0]["date"] == "2026-11-13" and "avant" in h[0]["etiquette"] and h[0]["commit"]
    and all(set(x) >= {"date", "commit", "etiquette", "groupes"} for x in h), h[:1])
ref = T.reference(h)
chk("la règle de compte d'aujourd'hui a sa première mesure, datée de l'audit du 28/11/2026 (« compteur corrigé ») ; "
    "les mesures d'avant n'ont pas de règle (règle 1), aucune de la règle d'aujourd'hui ne les précède",
    T.REGLE == 2 and ref is not None and ref["date"] == "2026-11-28" and "compteur corrigé" in ref["etiquette"]
    and all("regle" not in x for x in h[:h.index(ref)]), ref and (ref["date"], ref["etiquette"]))
synthese = [{"date": "a", "etiquette": "règle 1", "groupes": {}}, {"date": "b", "regle": 2, "etiquette": "deux", "groupes": {}},
            {"date": "c", "regle": 2, "etiquette": "trois", "groupes": {}}]
chk("--comparer compare à la première mesure de la MÊME règle (un changement de règle n'est pas un écart de code)",
    T.reference(synthese)["date"] == "b" and T.reference(synthese[:1]) is None)

print(f"\nRÉSULTAT : {len(OK)} OK, {len(KO)} échec(s)")
for nom, info in KO:
    print("   -", nom, "|", str(info)[:240])
sys.exit(1 if KO else 0)
