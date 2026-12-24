# -*- coding: utf-8 -*-
"""GARDE DE CLASSE « extrême lu sur une grille » côté CODE (lot DH, classe 7 ; plan G2) : l'arbre syntaxique des
fichiers EXPÉDIÉS (les moteurs, leurs adaptateurs et leurs dessins).

Le défaut de la classe : un maximum (un minimum, un signe) cherché aux seuls points d'une SUBDIVISION RÉGULIÈRE, au
lieu de l'extrême exact. Il sous-estime en silence : la flèche (−0,17 %), le M_Ed de (E.1) (−0,69 %), l'effort
tranchant d'une console (5,4 kN au lieu de 9,6), le δ de C_mi,0 ; et l'en-tête des vues contredit la vérification.
Une lecture sur une grille n'est pas toujours une faute (un dessin, la fidélité à un classeur) : elle doit alors être
DITE, avec sa raison.

CE QUE LA GARDE CHERCHE (``sites``), fonction par fonction, sans rien exécuter :
- une GRILLE : une subdivision régulière (« [a + (b − a)·i/n for i in range(n + 1)] », « {L·k/n for k in range(1, n)} »,
  linspace, une boucle « for i in range(n): x = i/20 », une boucle « while x <= L: … x += L/50 »), l'union ou la
  CONCATÉNATION d'une grille et d'une autre liste (« grille + sections »), une fonction du même fichier qui en RENVOIE
  une, ou une ENVELOPPE du moteur (« M_max », « V_min »… : les efforts lus sur la grille de la barre) ;
- ce qui en DÉRIVE : une liste faite sur une grille, remplie dans une boucle sur une grille, le résultat d'un appel qui
  prend une grille (« f(xs) », « np.abs(f(np.linspace(…))) »), ou reçue en paramètre d'une fonction du même fichier qui
  l'a reçue ainsi ;
- les SITES : un max, min, any, all pris sur une grille ou ce qui en dérive — appelé (« max(…) », « np.max(…) ») ou
  en MÉTHODE (« ….max() », « .argmax() ») —, « sorted(…)[0] » ou « [-1] » ; un maximum TENU À LA MAIN dans une boucle
  sur une grille (« if m > M: M = m », « m = max(m, f(x)) ») ; max ou min passé comme valeur à côté d'une grille
  (« for vals, choisir in ((hauts, max), (bas, min)) ») ; un SIGNE comparé entre deux points voisins d'une grille
  (« rs[j] * rs[j + 1] < 0 »). (Les formes en méthode, en concaténation, en « while » et en « sorted(…)[-1] » : constat
  de relecture du 16/12/2026.)
- (lot DH, part B, 16/12/2026) l'INDICE du plus grand point lu (« max(range(len(xs)), key=lambda k: abs(Ms[k])) »,
  « key=vals.__getitem__ ») ; une compréhension dont l'ÉLÉMENT lit un dérivé par un indice (« max((grille[j][i], i, j)
  for j in range(n + 1) for i in …) ») ; la branche d'un si (« grille(…) if r > 0 else [e] ») et « pts += grille(…) » ;
  et D'UN FICHIER À L'AUTRE : les fichiers expédiés sont analysés ensemble, une grille faite ou reçue dans l'un et passée
  à une fonction d'un autre (par un alias d'import, « S.maximum(f, absc) », ou un nom importé) y est suivie.
Chaque site est soit JUSTIFIÉ (``JUSTIFIES`` : la liste écrite ici, avec sa raison), soit au REGISTRE
(tests/donnees/registres/grilles.json : les sites de 38a8e33 qui attendent leur correction — K7.1, K7.2 — ou une
réponse du propriétaire — Q5, Q6). Tout autre site rougit.

    /usr/bin/python3.12 tests/test_grilles.py            (environ 40 s : les fichiers expédiés analysés ensemble)
    /usr/bin/python3.12 tests/test_grilles.py --liste    (chaque site, justifié ou non)

MUTATIONS (jouées dans une copie) :
- 16/12/2026 : ajouter « max(… for x in grille) » dans acier/barre/moteur.py rougit ;
- 17/12/2026 (lot DH, part B) : l'entrée JUSTIFIES de acier/corniere/statique.py · maximum retirée rougit (une faute
  nouvelle, et une justification qui ne se lit plus) ; les imports d'un fichier à l'autre ignorés (``_imports``)
  rougissent (sept contrôles de plus, dont la règle « d'un fichier à l'autre »). La ligne M_max de
  beton/fondation_grue/formules.py remise au plus grand point de la grille de 5 cm (« max(range(K.N_X), key=…) ») n'est
  PAS vue ici — la grille y est lue à travers un objet (``t["colonnes"][…]["M"]``) — : tests/test_fondation_grue_moteur.py
  § 6 la voit (la ligne doit redonner, de ses termes, le maximum exact publié ; 7 contrôles rouges).
"""
import ast
import collections
import importlib.util
import os
import re
import sys
import time

RACINE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(RACINE, "tests"))

from outils_gardes import registre as RG  # noqa: E402

NOM = "grilles"
OK, KO = [], []


def chk(nom, cond, info=""):
    (OK if cond else KO).append((nom, info))
    print(("OK   " if cond else "KO   ") + nom + ("" if cond else "\n        | " + str(info)[:5000].replace("\n", "\n        | ")))


def _fichiers():
    """Les fichiers expédiés : la liste de tests/test_formats_lus.py (lue dans les paquets de construire.py)."""
    spec = importlib.util.spec_from_file_location("formats_lus_liste", os.path.join(RACINE, "tests", "test_formats_lus.py"))
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m.fichiers_expedies()


# ====================================================================== la liste JUSTIFIÉE (écrite ici, avec sa raison)
# (fichier, fonction, sorte) → la raison. Une lecture sur une grille est admise quand elle ne PUBLIE aucun extrême
# (un dessin, un repère d'échelle), ou quand sa raison est écrite et tranchée.
_PREDIM = ("prédimensionnement : une recherche parmi des CANDIDATS discrets (dimensions au pas de fabrication), pas "
           "l'extrême d'un effort ; le candidat retenu est vérifié par le calcul complet")
_ENVELOPPE_EXACTE = ("enveloppe EXACTE par construction (lot DH, K7.1) : le moteur la lit sur la grille du tracé ET aux sections de "
                     "CHAQUE combinaison — ruptures, racines et sommets de V, racines de M, le chercheur d'extrêmes "
                     "(moteur.enveloppe_diagrammes) —, où chaque extrême de chaque combinaison tombe : le plus grand et le plus "
                     "petit de la liste sont les extrêmes exacts. Preuve : tests/test_barre_extremes.py (le haut et le bas signés "
                     "des enveloppes de M et de V, et l'en-tête, contre l'oracle rationnel à 10⁻⁹)")
_PLAQUES = ("plaques : la recherche SÛRE d'un champ en série, sans forme fermée de son extremum — les points de la grille "
            "ET les bords, chaque maximum LOCAL qui peut gagner affiné par section d'or, bouts compris, jamais moins que le "
            "meilleur point lu ; borne MESURÉE contre la lecture dense du même champ (outils/oracle_plaques.py) : "
            "rdm/plaques.BORNE_RECHERCHE = 1e-9, tenue par tests/test_rdm_plaques.py § 6 et tests/test_rdm_formulaire.py")
JUSTIFIES = {
    **{(f"acier/assemblages/{c}/moteur.py", "predim", sorte): _PREDIM
       for c in ("poutre_poteau/doubles_cornieres_poteau", "poutre_poteau/plat_ame_poteau", "poutre_poteau/platine_about_poteau",
                 "poutre_poutre/doubles_cornieres", "poutre_poutre/plat_ame", "poutre_poutre/platine_about")
       for sorte in ("any", "max à la main")},
    ("acier/assemblages/pied_poteau/platine_beton/schemas.py", "_place.libre", "any"):
        "dessin : une étiquette cherche une place libre le long d'un trait échantillonné ; aucun effort publié",
    ("acier/garde_corps/schemas.py", "elevation", "any"):
        "dessin : l'écart entre deux étiquettes de cote ; aucun effort publié",
    # (lot DH, étape 4, P9 — K1.5, 22/12/2026) la note redessine la vue en plan et la section à la taille IMPRIMÉE de leurs
    # textes : quand aucune taille essayée ne tient dans sa zone, elle garde l'essai qui grossit le moins ses textes
    ("acier/garde_corps/note.py", "_imprimee", "min"):
        "dessin : la taille imprimée des textes d'une vue choisie parmi des essais (le moins grossi quand aucun ne tient) ; "
        "aucun effort publié",
    ("api_web/dessin_flambement.py", "mode_norme", "max"):
        "dessin : la déformée du mode est normée à son plus grand point pour être tracée ; aucune valeur publiée",
    ("acier/garde_corps/fixation.py", "platine_laterale", "max"):
        "géométrie : la subdivision EST la rangée de boulons (un pas régulier) ; le boulon le plus éloigné est exact",
    ("acier/soudures/arc.py", "ProfilArc.extremums", "max"):
        "soudures : l'ÉCHELLE d'une forme (sa plus grande valeur absolue sur la grille) ne sert qu'à la tolérance d'une "
        "comparaison ; le maximum lui-même est affiné par section d'or autour de la grille (_maximum)",
    **{("rdm/geometrie_plane.py", "Arc.boite", sorte):
       "géométrie : la boîte d'un arc se lit à ses bouts et à ses angles cardinaux, où sont ses extrêmes — exacte par construction"
       for sorte in ("max", "min")},
    # (lot DH, K7.1) les sites du moteur des barres, de la bibliothèque et du dessin qui gardent une liste échantillonnée : un
    # seul des deux cas admis — (1) aucun nombre publié, (2) une liste qui contient PAR CONSTRUCTION tous les points où
    # l'extrême peut tomber, avec sa preuve. Tout autre site lit le chercheur d'extrêmes (rdm/poutres.Recherche).
    **{("api_web/dessin_barre.py", "_diagramme", sorte):
       _ENVELOPPE_EXACTE for sorte in ("max", "min", "max/min en valeur")},
    **{("api_web/profil.py", "_bande", sorte): _ENVELOPPE_EXACTE for sorte in ("max", "min")},
    ("acier/barre/mcr.py", "moment_critique", "max"):
        "M_cr : le repli « M_max sur 801 points ∪ nœuds du maillage » n'est atteint que SANS M_max, et le moteur le passe "
        "toujours (ec3_deversement._critique : M_max = 1 sous un moment unitaire, ou celui du tronçon — moteur._moment_max, "
        "exact — ou de troncon_impose ; le tronçon « charge montante » et _au_centre le gardent) : seuls des tests et "
        "tools/comparaison_barres.py l'omettent. Le chercheur ne peut pas y entrer (moment_critique ne reçoit qu'une fonction), "
        "et M_max n'y fait que mettre à l'échelle (M_cr = λ_cr·M_max : un M_max trop petit baisse M_cr, du côté sûr). Preuve : "
        "tests/test_barre_extremes.py enveloppe moment_critique pendant ses 191 barres et LÈVE sur M_max None",
    # (lot DH, part B, 16/12/2026) les fondations de grue — décision du bureau du 16/12/2026 : le moment PUBLIÉ est le
    # maximum exact ; le calcul du classeur reste fait et NOMMÉ, pour la comparaison
    ("beton/fondation_grue/classeur.py", "tableau_support", "max"):
        "fidélité au classeur : M(x) de son tableau, tous les 5 cm — valeur NOMMÉE (« classeur. ») qui ne sert qu'à la "
        "comparaison (écart E8, fenêtre « cas de la grue », positions de la note, export) ; le moment PUBLIÉ est le maximum "
        "exact (classeur.maximum_exact_support : test_fondation_grue_moteur § 5 et ses mutations)",
    ("beton/fondation_grue/classeur.py", "semelles8", "max"):
        "fidélité au classeur : le CAS A de la semelle en 101 points de sa feuille — valeur NOMMÉE (« classeur. »), pour la "
        "comparaison (écart E8) ; le CAS A PUBLIÉ est exact (classeur.maximum_exact_semelle : test_fondation_grue_moteur § 5)",
    **{("beton/fondation_grue/moteur.py", "_element_support", sorte):
       "enveloppe exacte par construction : en chaque abscisse, l'extrême des COLONNES (un ensemble fini de cas, pas une "
       "subdivision) ; les abscisses portent les pieds et le sommet de chaque colonne (là où V s'annule) : l'extremum "
       "coté est exact, valeur et abscisse (test_fondation_grue_moteur § 8 bis)"
       for sorte in ("max", "min")},
    **{("beton/fondation_grue/schemas.py", "diagrammes", sorte):
       "dessin : le côté où se trace le tireté de V max (celui où l'enveloppe est la plus forte) ; son étiquette porte la "
       "valeur du classeur, aucune valeur lue sur ces points n'est publiée"
       for sorte in ("max", "min")},
    **{("beton/fondation_grue/schemas.py", "diagrammes.diagramme", sorte):
       "dessin : l'échelle du tracé (la plus grande et la plus petite valeur de l'enveloppe) ; aucune valeur publiée — les "
       "extremums cotés sont ceux de l'enveloppe exacte (moteur._extremes_enveloppe)"
       for sorte in ("max", "min")},
    # les plaques : une série sans forme fermée de son extremum — une recherche SÛRE, sa borne MESURÉE
    **{("rdm/plaques.py", fon, sorte): _PLAQUES
       for fon, sorte in (("_maximum", "max"), ("_maximum", "max à la main"), ("_maximum", "all"),
                          ("_maximum_ligne", "max"), ("_maximum_ligne", "max à la main"))},
    # la cornière : la même recherche sûre le long d'une aile ; les tracés
    ("acier/corniere/statique.py", "maximum", "max"):
        "cornière : la recherche SÛRE du maximum de σ_éq le long d'une aile (le congé au pas de 0,1 mm, la partie droite au "
        "pas de 1 mm, les coudes) — chaque maximum LOCAL de la lecture affiné par section d'or, jamais moins que le meilleur "
        "point lu ; borne MESURÉE contre la lecture dense du même champ (outils/oracle_corniere.py) : "
        "statique.BORNE_RECHERCHE = 1e-12, tenue par tests/test_corniere_moteur.py § 7 bis",
    **{("acier/corniere/moteur.py", fon, "max à la main"):
       "cornière, dessin : en chaque abscisse du tracé, l'extrême des COMBINAISONS (un ensemble fini de cas) — exact en "
       "chaque point ; le maximum PUBLIÉ le long de l'aile est celui de statique.maximum (max_h, max_v, à 1e-12 : "
       "tests/test_corniere_moteur.py § 7 bis)"
       for fon in ("_enveloppe_points", "_diagramme")},
    ("acier/corniere/moteur.py", "_maillage", "max à la main"):
        "cornière, dessin : la carte de von Mises (le maillage) et l'échelle de sa barre de couleur, qui s'arrête au plus grand "
        "de ses mailles et le dit (décisions § 9.9) — le maximum du DESSIN, exact pour lui ; le maximum PUBLIÉ de chaque aile "
        "est celui de statique.maximum (max_h, max_v), que la note écrit au haut de la barre (tests/test_corniere_moteur.py § 7 bis)",
    # (lot DH, part B : sites hors des fichiers de la part, vus par les formes apprises le 16/12/2026 — aucun extrême publié)
    **{("acier/assemblages/poutre_poutre/doubles_cornieres/schemas.py", "_hachures", sorte):
       "dessin : les hachures à 45° d'un polygone, l'étendue de ses sommets ; aucune valeur publiée"
       for sorte in ("max", "min")},
    **{(f"api_web/{fic}.py", "_plan", "min"):
       "dessin : la paire de barres voisines la plus proche du milieu de la vue, pour coter leur espacement (exact) ; aucun "
       "extrême publié"
       for fic in ("dessin_dalle", "dessin_predalle")},
    ("api_web/saf.py", "_ecrire", "any"):
        "contrôle : chaque épaisseur essayée par « Proposer » a sa ligne avant d'être gardée ; aucun extrême",
    ("saf/fondation_grue/proposition.py", "meilleure", "min"):
        "prédimensionnement : une recherche parmi des CANDIDATS discrets (les épaisseurs au pas choisi), pas l'extrême d'un "
        "effort ; chaque ligne est calculée en entier",
    # (lot DH, étape 5, E2b, 24/12/2026) les dessins de l'écran : la place d'un texte
    ("acier/soudures/scene.py", "place_nom_g", "any"):
        "dessin : le nom « G » prend, de quatre places, la première que la flèche de la charge (échantillonnée) ne traverse pas ; "
        "aucun effort publié",
    ("api_web/dessin_age.py", "_marge", "max"):
        "dessin : la marge d'un axe vaut la largeur du plus large des textes de ses graduations ; aucune valeur publiée",
}

ENVELOPPES = {"M_max", "M_min", "V_max", "V_min", "N_max", "N_min", "f_max", "f_min", "My_max", "My_min", "Vz_max", "Vz_min"}
REDUCTIONS = {"max", "min", "any", "all"}
# les mêmes réductions en MÉTHODE ou par numpy (« xs.max() », « np.amax(xs) », « .argmax() »)
METHODES = {"max": "max", "min": "min", "argmax": "max", "argmin": "min", "amax": "max", "amin": "min",
            "nanmax": "max", "nanmin": "min", "any": "any", "all": "all"}
# un appel qui prend une grille et NE rend PAS une collection de valeurs lues sur elle (un compte, une somme…)
NON_DERIVES = {"len", "sum", "range", "enumerate", "zip", "print", "isinstance", "id", "hash", "bool", "int", "str"}


# ====================================================================== la lecture de l'arbre
def _noms(n) -> set:
    return {x.id for x in ast.walk(n) if isinstance(x, ast.Name)}


def _noms_directs(n) -> set:
    """Les noms d'une expression, sans descendre dans un indice ni un attribut (« rs[i] » ne porte pas i comme valeur)."""
    if isinstance(n, ast.Name):
        return {n.id}
    if isinstance(n, (ast.Subscript, ast.Attribute)):
        return set()
    out = set()
    for c in ast.iter_child_nodes(n):
        out |= _noms_directs(c)
    return out


def _reguliere(elt, var: str) -> bool:
    """L'élément d'une compréhension (ou une affectation dans une boucle) est-il un point d'une subdivision RÉGULIÈRE de
    la variable de boucle ``var`` (« a + (b − a)·i/n », « L·k/60 », « i/20 », « i·pas ») ? La variable doit être un
    FACTEUR du produit ou du quotient (« abs(r[i]) / e[i] » parcourt trois composantes, pas une subdivision)."""
    for b in ast.walk(elt):
        if isinstance(b, ast.BinOp) and isinstance(b.op, (ast.Div, ast.Mult)) and \
                (var in _noms_directs(b.left) or var in _noms_directs(b.right)):
            return True
    return False


def _pas_constant(w):
    """La variable d'une boucle « while x <= L: … x += L/50 » à PAS CONSTANT et FRACTIONNAIRE (un quotient, un nombre
    décimal : une subdivision — un compteur « k += 1 » n'en est pas une), qui ne lit pas x ; ou None."""
    noms_test = {x.id for x in ast.walk(w.test) if isinstance(x, ast.Name)}
    for a in ast.walk(w):
        if isinstance(a, ast.AugAssign) and isinstance(a.op, (ast.Add, ast.Sub)) and isinstance(a.target, ast.Name) \
                and a.target.id in noms_test and a.target.id not in _noms(a.value):
            fraction = any(isinstance(b, ast.BinOp) and isinstance(b.op, ast.Div) for b in ast.walk(a.value)) or \
                (isinstance(a.value, ast.Constant) and isinstance(a.value.value, float))
            if fraction:
                return a.target.id
    return None


def _gen_range(g) -> bool:
    it = g.iter
    return isinstance(it, ast.Call) and isinstance(it.func, ast.Name) and it.func.id == "range" and isinstance(g.target, ast.Name)


class _Fonction:
    def __init__(self, nom, noeud, parent=None):
        self.nom, self.noeud, self.parent = nom, noeud, parent
        self.grilles, self.derives = set(), set()
        self.valeurs = set()                   # des VALEURS lues sur une grille (« Ms = [f(x) for x in xs] »), pas ses abscisses
        self.params = [a.arg for a in (noeud.args.posonlyargs + noeud.args.args)] if hasattr(noeud, "args") else []


class _Fichier:
    def __init__(self, rel, source, projet=None):
        self.rel = rel
        self.arbre = ast.parse(source)
        self.fonctions = {}
        self._collecter(self.arbre, [])
        self.fn_grilles = set()                        # les fonctions du fichier qui RENVOIENT une grille
        self.projet = projet                           # les autres fichiers expédiés (None : le fichier seul)
        self.modules, self.noms = {}, {}               # alias → fichier d'un module ; nom importé → (fichier, fonction)
        if projet is None:
            self._analyser()

    # ---- les imports (constat de relecture du 16/12/2026 : une grille passe d'un fichier à l'autre)
    def _imports(self, connus):
        """Les alias de modules (« from rdm import plaques as PL », « from . import statique as S ») et les fonctions
        importées par leur nom (« from .statique import maximum »), parmi les fichiers ``connus``."""
        dossier = self.rel.split("/")[:-1]
        for n in ast.walk(self.arbre):
            if isinstance(n, ast.Import):
                for a_ in n.names:
                    rel = a_.name.replace(".", "/") + ".py"
                    if a_.asname and rel in connus:
                        self.modules[a_.asname] = rel
            elif isinstance(n, ast.ImportFrom):
                base = (n.module or "").split(".") if n.module else []
                if n.level:
                    base = dossier[:len(dossier) - (n.level - 1)] + base
                for a_ in n.names:
                    nom = a_.asname or a_.name
                    rel_mod, rel_fn = "/".join(base + [a_.name]) + ".py", "/".join(base) + ".py"
                    if rel_mod in connus:
                        self.modules[nom] = rel_mod
                    elif rel_fn in connus:
                        self.noms[nom] = (rel_fn, a_.name)

    def _cible(self, n):
        """(fichier, fonction) d'un appel à une fonction d'un AUTRE fichier expédié (« PL._maximum(…) », « maximum(…) »
        importée) ; None sinon."""
        if self.projet is None or not isinstance(n, ast.Call):
            return None
        f = n.func
        if isinstance(f, ast.Attribute) and isinstance(f.value, ast.Name) and f.value.id in self.modules:
            return self.modules[f.value.id], f.attr
        if isinstance(f, ast.Name) and f.id in self.noms:
            return self.noms[f.id]
        return None

    def _fonction_cible(self, n):
        """La fonction (``_Fonction``) d'un autre fichier qu'un appel désigne, et son fichier ; (None, None) sinon."""
        c = self._cible(n)
        if c is None or c[0] not in self.projet:
            return None, None
        fic = self.projet[c[0]]
        return fic.fonctions.get(c[1]), fic

    def _collecter(self, n, pile, parent=None):
        for c in ast.iter_child_nodes(n):
            if isinstance(c, (ast.FunctionDef, ast.AsyncFunctionDef)):
                nom = ".".join(pile + [c.name])
                self.fonctions[nom] = _Fonction(nom, c, parent)
                self._collecter(c, pile + [c.name], nom)          # (une fonction imbriquée voit les noms de sa parente)
            elif isinstance(c, ast.ClassDef):
                self._collecter(c, pile + [c.name], None)
            else:
                self._collecter(c, pile, parent)
        if not pile and "<module>" not in self.fonctions:
            self.fonctions["<module>"] = _Fonction("<module>", n)

    # ---- ce qui est une grille, ou en dérive
    def _expr_grille(self, e, f: _Fonction) -> bool:
        """Une expression qui VAUT une grille : une compréhension régulière sur range, sorted/set/list d'une grille, une union
        de grilles, linspace/arange, l'appel d'une fonction du fichier qui renvoie une grille, un nom de grille."""
        if isinstance(e, (ast.ListComp, ast.SetComp, ast.GeneratorExp)):
            return any(_gen_range(g) and _reguliere(e.elt, g.target.id) for g in e.generators) or \
                any(self._expr_grille(g.iter, f) for g in e.generators)
        if isinstance(e, ast.Call):
            nom = e.func.attr if isinstance(e.func, ast.Attribute) else (e.func.id if isinstance(e.func, ast.Name) else "")
            if nom in ("linspace", "arange"):
                return True
            if nom in ("sorted", "set", "list", "tuple", "frozenset") and e.args:
                return self._expr_grille(e.args[0], f)
            c = self._cible(e)
            if c is not None:                      # une fonction d'un AUTRE fichier qui renvoie une grille
                return c[0] in self.projet and c[1] in self.projet[c[0]].fn_grilles
            if nom in self.fn_grilles or any(k.split(".")[-1] == nom for k in self.fn_grilles):
                return True
        if isinstance(e, ast.BinOp) and isinstance(e.op, (ast.BitOr, ast.Add)):
            return self._expr_grille(e.left, f) or self._expr_grille(e.right, f)
        if isinstance(e, ast.IfExp):               # « grille(…) if r > 0 else [e] »
            return self._expr_grille(e.body, f) or self._expr_grille(e.orelse, f)
        if isinstance(e, ast.Name):
            return e.id in f.grilles
        return False

    def _lit_derive(self, e, f) -> bool:
        """L'expression LIT une collection dérivée d'une grille par un indice (« grille[j][i] », « Ms[k] ») ou par
        « vals.__getitem__ » — les valeurs lues sur la grille, pas ses abscisses."""
        for x in ast.walk(e):
            if isinstance(x, ast.Subscript):
                v = x.value
                while isinstance(v, ast.Subscript):
                    v = v.value
                if isinstance(v, ast.Name) and v.id in (f.derives | f.valeurs):
                    return True
            if isinstance(x, ast.Attribute) and x.attr == "__getitem__" and isinstance(x.value, ast.Name) \
                    and x.value.id in (f.derives | f.valeurs):
                return True
        return False

    def _valeurs_lues(self, e, f) -> bool:
        """Une compréhension qui parcourt une grille (ou un dérivé) et dont l'élément n'est pas le point lui-même :
        des VALEURS lues sur la grille (« [f(x) for x in xs] »), et non ses abscisses (« [x for x in xs if …] »)."""
        if not isinstance(e, (ast.ListComp, ast.SetComp, ast.GeneratorExp)):
            return False
        cibles = {t.id for g in e.generators for t in ast.walk(g.target) if isinstance(t, ast.Name)}
        nu = isinstance(e.elt, ast.Name) and e.elt.id in cibles or (
            isinstance(e.elt, ast.Call) and isinstance(e.elt.func, ast.Name) and e.elt.func.id == "round"
            and e.elt.args and isinstance(e.elt.args[0], ast.Name) and e.elt.args[0].id in cibles)
        return not nu and any(self._expr_derive(g.iter, f) for g in e.generators)

    def _expr_derive(self, e, f: _Fonction) -> bool:
        """Une COLLECTION de valeurs lues sur une grille (ou une grille elle-même) : un nom de grille ou de dérivé, une
        enveloppe du moteur (« e["M_max"] »), une compréhension qui parcourt l'une d'elles ou une subdivision régulière,
        sorted/list/zip… d'une d'elles. (Une valeur seule calculée en un point n'en est pas une : « max(0, x − h) »
        borne deux nombres, il ne cherche pas un extrême sur une grille.)"""
        if self._expr_grille(e, f):
            return True
        if isinstance(e, ast.Name):
            return e.id in f.derives or e.id in f.grilles
        if isinstance(e, ast.Subscript) and isinstance(e.slice, ast.Constant) and e.slice.value in ENVELOPPES:
            return True
        if isinstance(e, (ast.ListComp, ast.SetComp, ast.GeneratorExp)):
            # (constat de relecture du 16/12/2026 : « max((grille[j][i], i, j) for j in range(n + 1) for i in …) » —
            #  l'ÉLÉMENT lit la collection par un indice, la boucle parcourt les indices)
            return any(self._expr_derive(g.iter, f) or (_gen_range(g) and _reguliere(e.elt, g.target.id)) for g in e.generators) \
                or self._lit_derive(e.elt, f)
        if isinstance(e, ast.IfExp):
            return self._expr_derive(e.body, f) or self._expr_derive(e.orelse, f)
        if isinstance(e, ast.Call) and isinstance(e.func, ast.Name) and e.func.id in ("sorted", "list", "tuple", "set", "reversed",
                                                                                       "zip", "enumerate", "abs"):
            return any(self._expr_derive(a, f) for a in e.args)
        if isinstance(e, ast.Call):                      # « f(xs) », « np.abs(f(grille)) » : des valeurs lues sur la grille
            nom = e.func.attr if isinstance(e.func, ast.Attribute) else (e.func.id if isinstance(e.func, ast.Name) else "")
            if nom not in NON_DERIVES and nom not in METHODES and nom not in REDUCTIONS \
                    and any(self._expr_derive(a, f) for a in e.args):
                return True
        return False

    def _propager(self, f: _Fonction) -> bool:
        """Un passage sur la fonction : les noms affectés d'une grille ou d'une collection dérivée, les listes remplies
        dans une boucle sur une grille. Rend True si quelque chose a changé."""
        avant = (len(f.grilles), len(f.derives), len(f.valeurs))
        if f.parent in self.fonctions:                           # la portée englobante (une fermeture)
            p = self.fonctions[f.parent]
            f.grilles |= p.grilles - set(f.params)
            f.derives |= p.derives - set(f.params)
            f.valeurs |= p.valeurs - set(f.params)
        for n in ast.walk(f.noeud):
            if isinstance(n, (ast.Assign, ast.AnnAssign)):
                cibles = n.targets if isinstance(n, ast.Assign) else [n.target]
                if n.value is None:
                    continue
                noms = [c.id for c in cibles if isinstance(c, ast.Name)]
                if self._expr_grille(n.value, f):
                    f.grilles.update(noms)
                elif self._expr_derive(n.value, f):
                    f.derives.update(noms)
                if self._valeurs_lues(n.value, f):
                    f.valeurs.update(noms)
            elif isinstance(n, ast.AugAssign) and isinstance(n.op, ast.Add) and isinstance(n.target, ast.Name):
                # « pts += grille(e + r, fin, pas) » : la concaténation d'une grille garde la grille
                if n.target.id in f.grilles or self._expr_grille(n.value, f):
                    f.grilles.add(n.target.id)
                elif self._expr_derive(n.value, f):
                    f.derives.add(n.target.id)
            elif isinstance(n, ast.While) and _pas_constant(n):
                v = _pas_constant(n)
                f.grilles.add(v)
                for a in ast.walk(n):
                    if isinstance(a, ast.Call) and isinstance(a.func, ast.Attribute) and a.func.attr in ("append", "extend", "add") \
                            and isinstance(a.func.value, ast.Name):
                        f.derives.add(a.func.value.id)
            elif isinstance(n, ast.For):
                sur_grille = self._expr_derive(n.iter, f)
                if not sur_grille and isinstance(n.iter, ast.Call) and isinstance(n.iter.func, ast.Name) \
                        and n.iter.func.id == "range" and isinstance(n.target, ast.Name):
                    v = n.target.id                                   # « for i in range(n): x = i/20 »
                    sur_grille = any(isinstance(a, ast.Assign) and not isinstance(a.value, ast.Call) and _reguliere(a.value, v)
                                     for a in ast.walk(n))
                if sur_grille:
                    for a in ast.walk(n):                                 # « lus.append(…) » dans la boucle
                        if isinstance(a, ast.Call) and isinstance(a.func, ast.Attribute) and a.func.attr in ("append", "extend", "add") \
                                and isinstance(a.func.value, ast.Name):
                            f.derives.add(a.func.value.id)
        return (len(f.grilles), len(f.derives), len(f.valeurs)) != avant

    def _fn_grilles(self):
        # les fonctions qui renvoient une grille (« def _sections(L, …): return sorted({L / 2} | {L * k / n …}) »)
        for _ in range(3):
            for f in self.fonctions.values():
                if f.nom == "<module>":
                    continue
                for n in ast.walk(f.noeud):
                    if isinstance(n, ast.Return) and n.value is not None and self._expr_grille(n.value, f):
                        self.fn_grilles.add(f.nom)
                self._propager(f)

    def _analyser(self) -> set:
        """Le point fixe du fichier ; rend les fichiers d'AILLEURS dont un paramètre vient de devenir dérivé (un argument
        dérivé passé à une de leurs fonctions : « S.maximum(f, absc) », absc une grille — constat de relecture du
        16/12/2026)."""
        self._fn_grilles()
        touches = set()
        # les paramètres : un argument dérivé passé à une fonction du fichier rend son paramètre dérivé (au point fixe)
        change = True
        tours = 0
        while change and tours < 8:
            change, tours = False, tours + 1
            for f in self.fonctions.values():
                change |= self._propager(f)
                for n in ast.walk(f.noeud):
                    if not isinstance(n, ast.Call):
                        continue
                    g_ext, fic = self._fonction_cible(n)
                    if g_ext is not None:                    # une fonction d'un autre fichier expédié
                        for i, a_ in enumerate(n.args):
                            if i < len(g_ext.params) and self._expr_derive(a_, f) and g_ext.params[i] not in g_ext.derives:
                                g_ext.derives.add(g_ext.params[i])
                                touches.add(fic.rel)
                        for kw in n.keywords:
                            if kw.arg in g_ext.params and self._expr_derive(kw.value, f) and kw.arg not in g_ext.derives:
                                g_ext.derives.add(kw.arg)
                                touches.add(fic.rel)
                        continue
                    if self._cible(n) is not None:           # un autre fichier, hors des fichiers expédiés
                        continue
                    nom = n.func.id if isinstance(n.func, ast.Name) else (n.func.attr if isinstance(n.func, ast.Attribute) else "")
                    cibles = [g for k, g in self.fonctions.items() if k.split(".")[-1] == nom and k != "<module>"]
                    for g in cibles:
                        for i, a in enumerate(n.args):
                            if i < len(g.params) and self._expr_derive(a, f) and g.params[i] not in g.derives:
                                g.derives.add(g.params[i])
                                change = True
                        for kw in n.keywords:
                            if kw.arg in g.params and self._expr_derive(kw.value, f) and kw.arg not in g.derives:
                                g.derives.add(kw.arg)
                                change = True
        return touches - {self.rel}

    # ---- les sites
    def sites(self):
        out = []
        for f in self.fonctions.values():
            propres = set()
            for n in ast.walk(f.noeud):
                # (les sous-fonctions sont analysées pour elles-mêmes)
                if n is not f.noeud and isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    propres |= {id(x) for x in ast.walk(n) if x is not n}
            for n in ast.walk(f.noeud):
                if id(n) in propres:
                    continue
                if isinstance(n, ast.Call) and isinstance(n.func, ast.Name) and n.func.id in REDUCTIONS and len(n.args) == 1:
                    # (une réduction sur UNE collection ; « max(a, b) » borne deux nombres) ; ou l'INDICE du plus grand
                    # point lu : « max(range(len(xs)), key=lambda k: abs(Ms[k])) », « key=vals.__getitem__ » — constat de
                    # relecture du 16/12/2026 (l'indice d'un point de la grille, choisi sur les valeurs qui y sont lues)
                    cle_ = next((k.value for k in n.keywords if k.arg == "key"), None)
                    indice = isinstance(n.args[0], ast.Call) and isinstance(n.args[0].func, ast.Name) and n.args[0].func.id == "range" \
                        and cle_ is not None and self._lit_derive(cle_, f)
                    if self._expr_derive(n.args[0], f) or indice:
                        out.append((f.nom, n.func.id, n.lineno, ast.unparse(n)[:140]))
                elif isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute) and n.func.attr in METHODES \
                        and ((not n.args and self._expr_derive(n.func.value, f))
                             or (len(n.args) == 1 and self._expr_derive(n.args[0], f))):
                    # « xs.max() », « np.abs(f(xs)).max() », « np.amax(xs) »
                    out.append((f.nom, METHODES[n.func.attr], n.lineno, ast.unparse(n)[:140]))
                elif isinstance(n, ast.Subscript) and isinstance(n.value, ast.Call) and isinstance(n.value.func, ast.Name) \
                        and n.value.func.id == "sorted" and n.value.args and self._expr_derive(n.value.args[0], f) \
                        and ast.unparse(n.slice) in ("0", "-1"):
                    out.append((f.nom, "sorted[0|-1]", n.lineno, ast.unparse(n)[:140]))
                elif isinstance(n, ast.While) and _pas_constant(n):
                    out += [(f.nom, s_, ln_, src_) for s_, ln_, src_ in _a_la_main(n)]
                elif isinstance(n, ast.Tuple) and any(isinstance(e, ast.Name) and e.id in ("max", "min") for e in n.elts) \
                        and any(self._expr_derive(e, f) for e in n.elts if not (isinstance(e, ast.Name) and e.id in ("max", "min"))):
                    out.append((f.nom, "max/min en valeur", n.lineno, ast.unparse(n)[:140]))
                elif isinstance(n, ast.For) and self._expr_derive(n.iter, f):
                    # un MAXIMUM tenu à la main dans une boucle sur une grille : « if m > M_max: M_max = m »,
                    # « m = max(m, f(x)) »
                    out += [(f.nom, s_, ln_, src_) for s_, ln_, src_ in _a_la_main(n)]
                elif isinstance(n, ast.Compare):
                    # un SIGNE entre deux points voisins : « rs[j] * rs[j + 1] < 0 », « rs[j] == 0.0 »
                    subs = [x for x in ast.walk(n) if isinstance(x, ast.Subscript) and isinstance(x.value, ast.Name)
                            and x.value.id in (f.derives | f.grilles) and not isinstance(x.slice, ast.Constant)]
                    if len(subs) >= 2 and any(isinstance(x, ast.BinOp) and isinstance(x.op, ast.Mult) for x in ast.walk(n)):
                        out.append((f.nom, "signe voisin", n.lineno, ast.unparse(n)[:140]))
        return out


def _ecrits(cible) -> set:
    """Les noms qu'une affectation ÉCRIT : le nom affecté, la collection d'une case (« M[k] = … » écrit M, pas k), chacun
    des noms d'un tuple."""
    if isinstance(cible, ast.Name):
        return {cible.id}
    if isinstance(cible, (ast.Tuple, ast.List)):
        return set().union(*(_ecrits(e) for e in cible.elts)) if cible.elts else set()
    if isinstance(cible, ast.Starred):
        return _ecrits(cible.value)
    v = cible
    while isinstance(v, (ast.Subscript, ast.Attribute)):
        v = v.value
    return {v.id} if isinstance(v, ast.Name) else set()


def _a_la_main(boucle):
    """Les maximums tenus à la main dans une boucle : « if m > M: M = m » et le max courant « m = max(m, …) »."""
    out = []
    for i in ast.walk(boucle):
        if isinstance(i, ast.If) and isinstance(i.test, ast.Compare) and \
                any(isinstance(o, (ast.Gt, ast.Lt, ast.GtE, ast.LtE)) for o in i.test.ops):
            lus = {x.id for x in ast.walk(i.test) if isinstance(x, ast.Name)}
            # (lot DH, part B : ce qui est ÉCRIT, pas les indices qui désignent la case écrite — « K[c − j][j] = 0 »
            #  sous « if c − j >= 0 » n'est pas un maximum tenu à la main)
            ecrits = {t for a in i.body if isinstance(a, ast.Assign) for c in a.targets for t in _ecrits(c)}
            if lus & ecrits:
                out.append(("max à la main", i.lineno, ast.unparse(i.test)[:140]))
        elif isinstance(i, ast.Assign) and isinstance(i.value, ast.Call) and isinstance(i.value.func, ast.Name) \
                and i.value.func.id in ("max", "min") and len(i.value.args) >= 2:
            cibles = {t.id for c in i.targets for t in ast.walk(c) if isinstance(t, ast.Name)}
            if cibles & {a.id for a in i.value.args if isinstance(a, ast.Name)}:
                out.append(("max à la main", i.lineno, ast.unparse(i)[:140]))
    return out


def projet(sources: dict) -> dict:
    """{fichier: _Fichier} : les fichiers ANALYSÉS ENSEMBLE — une grille faite dans un fichier et lue dans un autre
    (« S.maximum(f, S.abscisses_exploration(…)) », « PL._maximum(…, grille) ») se suit d'un fichier à l'autre, par les
    alias d'import, jusqu'au point fixe (constat de relecture du 16/12/2026)."""
    tous = {}
    for rel, src in sources.items():
        tous[rel] = _Fichier(rel, src, projet=tous)
    for fic in tous.values():
        fic._imports(tous)
    for _ in range(2):                                   # les fonctions qui renvoient une grille, d'un fichier à l'autre
        for fic in tous.values():
            fic._fn_grilles()
    a_faire, tours = set(tous), 0
    while a_faire and tours < 12:
        tours += 1
        suite = set()
        for rel in sorted(a_faire):
            suite |= tous[rel]._analyser()
        a_faire = suite
    return tous


def sites(fichiers=None) -> list:
    """Chaque site d'extrême lu sur une grille : {fichier, fonction, sorte, ligne, source, raison (None : non justifié)}."""
    sources = {}
    for rel in fichiers or _fichiers():
        with open(os.path.join(RACINE, rel), encoding="utf-8") as fh:
            sources[rel] = fh.read()
    out = []
    for rel, fic in projet(sources).items():
        for fon, sorte, ln, s in fic.sites():
            out.append({"fichier": rel, "fonction": fon, "sorte": sorte, "ligne": ln, "source": s,
                        "raison": JUSTIFIES.get((rel, fon, sorte))})
    return out


def cle(s: dict) -> str:
    return f"{s['fichier']} · {s['fonction']} · {s['sorte']}"


# ====================================================================== les contrôles de la règle
def _regle():
    def vus(src):
        return sorted((f, s) for f, s, _, _ in _Fichier("essai.py", src).sites())

    cas = [
        ("def e(tr):\n    xs = [L * i / 400.0 for i in range(401)]\n    Ms = [tr(x) for x in xs]\n    return max(abs(m) for m in Ms)\n",
         [("e", "max")]),
        ("def e(f, a, b):\n    return max(abs(f(a + (b - a) * k / 100.0)) for k in range(101))\n", [("e", "max")]),
        ("def e(C, a, b, n):\n    pts = [a + (b - a) * i / n for i in range(1, n)]\n    Ms = [C(x) for x in pts]\n"
         "    return all(m >= 0 for m in Ms)\n", [("e", "all")]),
        ("def e(R):\n    M = []\n    for i in range(80):\n        x = i / 20\n        M.append(R * x)\n    return max(M)\n", [("e", "max")]),
        ("def s(L, a):\n    return sorted({L / 2} | set(a) | {L * k / 60 for k in range(1, 60)})\n"
         "def e(L, a, f):\n    xs = s(L, a)\n    return max(f(x) for x in xs)\n", [("e", "max")]),
        ("def r(lus):\n    return min(c[0] for c in lus)\n"
         "def e(C, grille):\n    lus = []\n    g = sorted({i / 40 for i in range(41)})\n    for x in g:\n        lus.append(C(x))\n    return r(lus)\n",
         [("r", "min")]),
        ("def e(env):\n    return max(max(env['M_max']), -min(env['M_min']))\n", [("e", "max"), ("e", "min")]),
        ("def e(t, u, v):\n    xs_ = [u + (v - u) * j / 32 for j in range(33)]\n    rs = [t(x) for x in xs_]\n    out = []\n"
         "    for j in range(32):\n        if rs[j] * rs[j + 1] < 0:\n            out.append(j)\n    return out\n", [("e", "signe voisin")]),
        ("def s(L, a):\n    return sorted({L / 2} | set(a) | {L * k / 60 for k in range(1, 60)})\n"
         "def e(L, a, f):\n    xs = s(L, a)\n    M = 0.0\n    for x in xs:\n        m = f(x)\n        if m > M:\n            M = m\n    return M\n",
         [("e", "max à la main")]),
        ("def e(xs, f):\n    return max(f(x) for x in xs)\n", []),                     # une liste quelconque : pas une grille
        # (constat de relecture du 16/12/2026 : numpy en méthode, while à pas constant, sorted(…)[-1], grille + liste)
        ("def e(f, L):\n    import numpy as np\n    xs = np.linspace(0.0, L, 51)\n    return float(np.abs(f(xs)).max())\n",
         [("e", "max")]),
        ("def e(f, L):\n    x, m = 0.0, 0.0\n    while x <= L:\n        m = max(m, abs(f(x)))\n        x += L / 50\n    return m\n",
         [("e", "max à la main")]),
        ("def e(f, L):\n    return sorted(abs(f(L * i / 50)) for i in range(51))[-1]\n", [("e", "sorted[0|-1]")]),
        ("def e(C, a, b, xs):\n    pts = [a + (b - a) * i / 24 for i in range(25)] + [x for x in xs if a < x < b]\n    m = 0.0\n"
         "    for x in pts:\n        v = C(x)\n        if abs(v) > abs(m):\n            m = v\n    return m\n", [("e", "max à la main")]),
        ("def e(flux, frames):\n    i, k = 0, 0\n    while k < len(flux):\n        if i >= len(frames):\n            i = 0\n        k += 1\n",
         []),                                                                  # un compteur n'est pas une subdivision
        ("def e(f, L):\n    import numpy as np\n    return np.amax(f(np.linspace(0, L, 21)))\n", [("e", "max")]),
        ("def e(xs):\n    return len(xs) + sum(xs)\n", []),
        ("def e(a):\n    return max(a, 0.0)\n", []),
        ("def e(n):\n    return max(range(n))\n", []),
        # (constat de relecture du 16/12/2026 : l'INDICE du plus grand point lu, l'élément qui lit par un indice, la
        #  branche d'un si et « += »)
        ("def e(L, f):\n    xs = [L * i / 50 for i in range(51)]\n    Ms = [f(x) for x in xs]\n"
         "    return xs[max(range(len(xs)), key=lambda k: abs(Ms[k]))]\n", [("e", "max")]),
        ("def e(L, f):\n    xs = [L * i / 50 for i in range(51)]\n    vals = [f(x) for x in xs]\n"
         "    return max(range(len(xs)), key=vals.__getitem__)\n", [("e", "max")]),
        ("def e(L, x):\n    xs = [L * i / 50 for i in range(51)]\n    return min(range(len(xs)), key=lambda k: abs(xs[k] - x))\n",
         []),                                                                  # le point de la grille le plus proche de x
        ("def m(f, a, b, grille):\n    n = len(grille) - 1\n    return max((grille[j][i], i, j) for j in range(n + 1) for i in range(n + 1))\n"
         "def e(f, a, b):\n    G = [[f(a * i / 20, b * j / 20) for i in range(21)] for j in range(21)]\n    return m(f, a, b, G)\n",
         [("m", "max")]),
        ("def g(a, b):\n    return [a + (b - a) * i / 10 for i in range(11)]\n"
         "def e(f, e_, r, fin):\n    pts = g(e_, e_ + r) if r > 0 else [e_]\n    pts += g(e_ + r, fin)\n    vals = [f(x) for x in pts]\n"
         "    return max(vals)\n", [("e", "max")]),
    ]
    for src, attendu in cas:
        vu = vus(src)
        chk(f"la règle : {src.splitlines()[-1].strip()[:70]} → {attendu or 'rien'}", vu == sorted(attendu), vu)
    # d'un fichier à l'autre : la grille faite dans « p/b.py », passée par « p/a.py » à la recherche de « p/b.py » ; la
    # grille faite dans « p/a.py », passée à « p/c.py » par une fonction importée par son nom
    fichiers = {
        "p/a.py": ("from p import b as B\nfrom p.c import cherche\n"
                   "def e(f, L):\n    xs = B.grille(0.0, L)\n    return B.cherche(f, xs)\n"
                   "def d(f, L):\n    return cherche(f, [L * i / 30 for i in range(31)])\n"),
        "p/b.py": ("def grille(a, b):\n    return [a + (b - a) * i / 50 for i in range(51)]\n"
                   "def cherche(f, xs):\n    vals = [f(x) for x in xs]\n    return max(range(len(xs)), key=vals.__getitem__)\n"),
        "p/c.py": "def cherche(f, xs):\n    return max(f(x) for x in xs)\n",
        "p/d.py": "def cherche(f, xs):\n    return max(f(x) for x in xs)\n",               # jamais appelée sur une grille
    }
    vu = sorted((rel, fo, so) for rel, fic in projet(fichiers).items() for fo, so, _, _ in fic.sites())
    attendu = [("p/b.py", "cherche", "max"), ("p/c.py", "cherche", "max")]
    chk(f"la règle d'un fichier à l'autre : la grille suivie par les alias et les noms importés → {attendu}", vu == attendu, vu)


# ====================================================================== la suite
def main(argv) -> int:
    t0 = time.time()
    fs = _fichiers()
    tous = sites(fs)
    if "--liste" in argv:
        for s in tous:
            print(f"{s['fichier']}:{s['ligne']} [{s['sorte']}] {s['fonction']} :: {s['source']}  —  {s['raison'] or 'NON JUSTIFIÉ'}")
        return 0
    _regle()
    for (fic, fon, sorte), raison in JUSTIFIES.items():
        chk(f"justifié : {fic} · {fon} · {sorte} se lit encore ({raison[:60]})",
            any((s["fichier"], s["fonction"], s["sorte"]) == (fic, fon, sorte) for s in tous), (fic, fon, sorte))
    non = [s for s in tous if s["raison"] is None]
    print(f"     {len(tous)} sites d'extrême lu sur une grille ; {len(tous) - len(non)} justifiés, {len(non)} non justifiés")
    RG.controler(chk, NOM, dict(collections.Counter(cle(s) for s in non)))
    print(f"\nDurée : {time.time() - t0:.1f} s")
    print(f"\nRÉSULTAT : {len(OK)} OK, {len(KO)} échec(s)")
    for nom, info in KO:
        print("   -", nom, "|", str(info).splitlines()[0][:200] if str(info) else "")
    return 1 if KO else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
