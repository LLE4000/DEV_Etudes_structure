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
Chaque site est soit JUSTIFIÉ (``JUSTIFIES`` : la liste écrite ici, avec sa raison), soit au REGISTRE
(tests/donnees/registres/grilles.json : les sites de 38a8e33 qui attendent leur correction — K7.1, K7.2 — ou une
réponse du propriétaire — Q5, Q6). Tout autre site rougit.

    /usr/bin/python3.12 tests/test_grilles.py            (quelques secondes)
    /usr/bin/python3.12 tests/test_grilles.py --liste    (chaque site, justifié ou non)

MUTATION (jouée dans une copie, 16/12/2026) : ajouter « max(… for x in grille) » dans acier/barre/moteur.py rougit.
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
    ("rdm/plaques.py", "_maximum_ligne", "max"): _PLAQUES,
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
        self.params = [a.arg for a in (noeud.args.posonlyargs + noeud.args.args)] if hasattr(noeud, "args") else []


class _Fichier:
    def __init__(self, rel, source):
        self.rel = rel
        self.arbre = ast.parse(source)
        self.fonctions = {}
        self._collecter(self.arbre, [])
        self.fn_grilles = set()                        # les fonctions du fichier qui RENVOIENT une grille
        self._analyser()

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
            if nom in self.fn_grilles or any(k.split(".")[-1] == nom for k in self.fn_grilles):
                return True
        if isinstance(e, ast.BinOp) and isinstance(e.op, (ast.BitOr, ast.Add)):
            return self._expr_grille(e.left, f) or self._expr_grille(e.right, f)
        if isinstance(e, ast.Name):
            return e.id in f.grilles
        return False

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
            return any(self._expr_derive(g.iter, f) or (_gen_range(g) and _reguliere(e.elt, g.target.id)) for g in e.generators)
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
        avant = (len(f.grilles), len(f.derives))
        if f.parent in self.fonctions:                           # la portée englobante (une fermeture)
            p = self.fonctions[f.parent]
            f.grilles |= p.grilles - set(f.params)
            f.derives |= p.derives - set(f.params)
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
        return (len(f.grilles), len(f.derives)) != avant

    def _analyser(self):
        # les fonctions qui renvoient une grille (« def _sections(L, …): return sorted({L / 2} | {L * k / n …}) »)
        for _ in range(3):
            for f in self.fonctions.values():
                if f.nom == "<module>":
                    continue
                for n in ast.walk(f.noeud):
                    if isinstance(n, ast.Return) and n.value is not None and self._expr_grille(n.value, f):
                        self.fn_grilles.add(f.nom)
                self._propager(f)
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
                    # (une réduction sur UNE collection ; « max(a, b) » borne deux nombres)
                    if self._expr_derive(n.args[0], f):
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


def _a_la_main(boucle):
    """Les maximums tenus à la main dans une boucle : « if m > M: M = m » et le max courant « m = max(m, …) »."""
    out = []
    for i in ast.walk(boucle):
        if isinstance(i, ast.If) and isinstance(i.test, ast.Compare) and \
                any(isinstance(o, (ast.Gt, ast.Lt, ast.GtE, ast.LtE)) for o in i.test.ops):
            lus = {x.id for x in ast.walk(i.test) if isinstance(x, ast.Name)}
            ecrits = {t.id for a in i.body if isinstance(a, ast.Assign) for c in a.targets
                      for t in ast.walk(c) if isinstance(t, ast.Name)}
            if lus & ecrits:
                out.append(("max à la main", i.lineno, ast.unparse(i.test)[:140]))
        elif isinstance(i, ast.Assign) and isinstance(i.value, ast.Call) and isinstance(i.value.func, ast.Name) \
                and i.value.func.id in ("max", "min") and len(i.value.args) >= 2:
            cibles = {t.id for c in i.targets for t in ast.walk(c) if isinstance(t, ast.Name)}
            if cibles & {a.id for a in i.value.args if isinstance(a, ast.Name)}:
                out.append(("max à la main", i.lineno, ast.unparse(i)[:140]))
    return out


def sites(fichiers=None) -> list:
    """Chaque site d'extrême lu sur une grille : {fichier, fonction, sorte, ligne, source, raison (None : non justifié)}."""
    out = []
    for rel in fichiers or _fichiers():
        with open(os.path.join(RACINE, rel), encoding="utf-8") as fh:
            src = fh.read()
        for fon, sorte, ln, s in _Fichier(rel, src).sites():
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
    ]
    for src, attendu in cas:
        vu = vus(src)
        chk(f"la règle : {src.splitlines()[-1].strip()[:70]} → {attendu or 'rien'}", vu == sorted(attendu), vu)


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
