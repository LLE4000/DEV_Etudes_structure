# -*- coding: utf-8 -*-
"""GARDE DE CLASSE « une jauge sans couleur » (lot DH, étape 2 ; décision du chef de lot du 17/12/2026, D4) : chaque CLASSE
DE NIVEAU que le code de l'écran peut poser sur une jauge qui porte un taux a sa couleur de fond dans les feuilles du site.

Le défaut d'origine : la jauge d'une ligne « LIMITE » des fondations de grue (FGE-05) était INVISIBLE — l'écran lui posait
la classe « v » (MO.WARN → « v », api_web/fondation_grue.py ; « À vérifier » dans api_web/commun.STATUTS), et la charte
(site/web/css/charte.css, la copie de site/maquettes/charte.css que la construction pose) ne colorait que « .bar b.r »,
« .bar b.f » et « .bar b.p ». La jauge se dessinait dans la couleur de sa piste. Les règles des niveaux que la charte ne
connaît pas vivent dans site/web/css/site.css (« v » : .status.v, .chip.v, .pct.v… et la jauge).

CE QUE LA GARDE BALAIE, sans liste écrite à la main : TOUS les appels des deux lignes à jauge du code commun
(``commun.ligne_res``, ``commun.ligne_verif``) dans api_web/*.py, lus dans l'arbre syntaxique. Pour chaque appel, l'argument
``niv`` (la classe de la jauge) est RÉSOLU jusqu'à ses valeurs littérales : une chaîne, les deux branches d'un « a if c else
b », une variable locale (toutes ses affectations), un paramètre (tous les appels de la fonction dans le module, et sa valeur
par défaut), une table de niveaux (les valeurs d'un dict, ``table[k]``, ``table.get(k, défaut)``, un élément de ses tuples),
une fonction du module ou d'un autre module api_web (toutes ses valeurs rendues — ``C.niveau``, ``_niv``, ``M.niveau``…).
Un ``niv`` qu'elle ne sait pas résoudre est une FAUTE (la garde ne devine pas). Un appel dont le taux est ``None`` écrit ne
dessine pas de jauge (``ligne_verif`` n'en pose pas ; ``ligne_res`` la laisse vide) : ses classes ne demandent rien.
Chaque classe qui peut porter un taux doit avoir, dans site/web/css/*.css, une règle « .bar b.<classe> » avec un fond.

Le harnais lit la même jauge comme l'œil la voit (site/web/verifier_site.js, contrôle FGE-05 : largeur rendue, couleur
calculée autre que celle de la piste).

MUTATIONS (17/12/2026, dans une copie) : la règle « .bar b.v » retirée de site.css → cette garde rougit (et le contrôle
FGE-05 du harnais) ; « .bar b.c » retirée → rougit (la part de l'enrobage d'un essai au feu, classe « c » avec un taux).

    /usr/bin/python3.12 tests/test_jauges_couleurs.py
"""
import ast
import glob
import os
import re
import sys

RACINE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
API = os.path.join(RACINE, "api_web")
CSS = os.path.join(RACINE, "site", "web", "css")
LIGNES = {"ligne_res": (2, 3), "ligne_verif": (2, 3)}      # (position de taux, position de niv) dans la signature commune
OK, KO = [], []


def chk(nom, cond, info=""):
    (OK if cond else KO).append((nom, info))
    print(("OK   " if cond else "KO   ") + nom + ("" if cond else "\n        | " + str(info)[:3000].replace("\n", "\n        | ")))


class NonResolu(Exception):
    """Une expression dont la garde ne sait pas tirer les valeurs littérales."""


class Module:
    def __init__(self, nom, chemin):
        self.nom = nom
        self.arbre = ast.parse(open(chemin, encoding="utf-8").read(), chemin)
        self.alias = {}                    # nom local → module api_web (« from api_web import commun as C », « from . import x »)
        self.globaux = {}                  # nom → [expressions affectées au niveau du module]
        self.fonctions = {}                # nom → FunctionDef (au niveau du module, et les méthodes des classes)
        for n in self.arbre.body:
            if isinstance(n, ast.ImportFrom) and (n.module in ("api_web", None) or (n.module or "").startswith("api_web")):
                for a in n.names:
                    cible = a.name if n.module in ("api_web", None) else (n.module.split(".", 1)[1] if "." in n.module else None)
                    if cible:
                        self.alias[a.asname or a.name] = cible
            elif isinstance(n, ast.Import):
                for a in n.names:
                    if a.name.startswith("api_web."):
                        self.alias[a.asname or a.name] = a.name.split(".", 1)[1]
            elif isinstance(n, ast.Assign):
                for t in n.targets:
                    if isinstance(t, ast.Name):
                        self.globaux.setdefault(t.id, []).append(n.value)
            elif isinstance(n, ast.AnnAssign) and isinstance(n.target, ast.Name) and n.value is not None:
                self.globaux.setdefault(n.target.id, []).append(n.value)
            elif isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef)):
                self.fonctions[n.name] = n
            elif isinstance(n, ast.ClassDef):
                for m in n.body:
                    if isinstance(m, (ast.FunctionDef, ast.AsyncFunctionDef)):
                        self.fonctions.setdefault(m.name, m)
        self.parent = {}
        for p in ast.walk(self.arbre):
            for c in ast.iter_child_nodes(p):
                self.parent[c] = p

    def fonction_de(self, noeud):
        p = self.parent.get(noeud)
        while p is not None and not isinstance(p, (ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda)):
            p = self.parent.get(p)
        return p


class Resolveur:
    def __init__(self):
        self.mods = {os.path.basename(c)[:-3]: Module(os.path.basename(c)[:-3], c) for c in sorted(glob.glob(os.path.join(API, "*.py")))}

    # -- une valeur : ce que l'expression peut valoir (des chaînes ; None : pas une classe)
    def valeurs(self, m: Module, e, fn, pile=()):
        cle = (m.nom, id(e))
        if cle in pile:
            return set()
        pile = pile + (cle,)
        if isinstance(e, ast.Constant):
            if e.value is None:
                return set()
            if isinstance(e.value, str):
                return {e.value}
            raise NonResolu(ast.dump(e))
        if isinstance(e, ast.IfExp):
            return self.valeurs(m, e.body, fn, pile) | self.valeurs(m, e.orelse, fn, pile)
        if isinstance(e, ast.BoolOp):
            return set().union(*(self.valeurs(m, v, fn, pile) for v in e.values))
        if isinstance(e, ast.Name):
            return self._nom(m, e.id, fn, pile, e)
        if isinstance(e, ast.Subscript):
            return self._indice(m, e, fn, pile)
        if isinstance(e, ast.Call):
            return self._appel(m, e, fn, pile)
        if isinstance(e, ast.Attribute) and isinstance(e.value, ast.Name) and e.value.id in m.alias:
            m2 = self.mods[m.alias[e.value.id]]
            return self._global(m2, e.attr, pile)
        raise NonResolu(f"{m.nom} l. {getattr(e, 'lineno', '?')} : {ast.unparse(e)}")

    def _global(self, m, nom, pile):
        if nom in m.globaux:
            return set().union(*(self.valeurs(m, v, None, pile) for v in m.globaux[nom]))
        if nom in m.alias:                                          # (un nom importé d'un autre module api_web)
            raise NonResolu(f"{m.nom} : {nom} importé")
        raise NonResolu(f"{m.nom} : le nom global {nom}")

    def _nom(self, m, nom, fn, pile, noeud):
        if fn is not None:
            # une variable locale : toutes ses affectations dans la fonction (et les boucles qui la lient)
            vus = []
            for n in ast.walk(fn):
                if isinstance(n, ast.Assign):
                    for t in n.targets:
                        if isinstance(t, ast.Name) and t.id == nom:
                            vus.append(("v", n.value))
                        elif isinstance(t, ast.Tuple) and any(isinstance(x, ast.Name) and x.id == nom for x in t.elts):
                            vus.append(("tuple", (t, n.value)))
                elif isinstance(n, ast.AnnAssign) and isinstance(n.target, ast.Name) and n.target.id == nom and n.value is not None:
                    vus.append(("v", n.value))
                elif isinstance(n, (ast.For, ast.comprehension)) and _lie(n.target, nom):
                    vus.append(("for", (n.target, n.iter)))
                elif isinstance(n, ast.NamedExpr) and n.target.id == nom:
                    vus.append(("v", n.value))
            if vus:
                out = set()
                for genre, x in vus:
                    if genre == "v":
                        out |= self.valeurs(m, x, fn, pile)
                    elif genre == "tuple":
                        out |= self._deballer(m, x[0], x[1], nom, fn, pile)
                    else:
                        out |= self._boucle(m, x[0], x[1], nom, fn, pile)
                return out
            args = fn.args
            params = [a.arg for a in args.posonlyargs + args.args + args.kwonlyargs]
            if nom in params:
                return self._parametre(m, fn, nom, pile)
        return self._global(m, nom, pile)

    def _deballer(self, m, cible, valeur, nom, fn, pile):
        i = next(k for k, x in enumerate(cible.elts) if isinstance(x, ast.Name) and x.id == nom)
        if isinstance(valeur, ast.Tuple) and len(valeur.elts) == len(cible.elts):
            return self.valeurs(m, valeur.elts[i], fn, pile)
        if isinstance(valeur, ast.IfExp):
            return (self._deballer(m, cible, valeur.body, nom, fn, pile) | self._deballer(m, cible, valeur.orelse, nom, fn, pile))
        return set().union(*(self._element(t, i, m2, fd, pile) for m2, fd, t in self._tuples(m, valeur, fn, pile)))

    def _boucle(self, m, cible, it, nom, fn, pile):
        if isinstance(cible, ast.Name):
            if isinstance(it, (ast.Tuple, ast.List)):
                return set().union(*(self.valeurs(m, x, fn, pile) for x in it.elts))
            raise NonResolu(f"{m.nom} l. {it.lineno} : boucle sur {ast.unparse(it)}")
        i = next(k for k, x in enumerate(cible.elts) if _lie(x, nom))
        if isinstance(it, (ast.Tuple, ast.List)):
            return set().union(*(self._element(x, i, m, fn, pile) for x in it.elts))
        raise NonResolu(f"{m.nom} l. {it.lineno} : boucle sur {ast.unparse(it)}")

    def _element(self, t, i, m, fn, pile):
        if isinstance(t, (ast.Tuple, ast.List)) and i < len(t.elts):
            return self.valeurs(m, t.elts[i], fn, pile)
        if isinstance(t, ast.IfExp):
            return self._element(t.body, i, m, fn, pile) | self._element(t.orelse, i, m, fn, pile)
        raise NonResolu(f"{m.nom} : élément {i} de {ast.unparse(t)}")

    def _tuples(self, m, e, fn, pile):
        """Les tuples que peut rendre un appel déballé (« a, b = f(x) ») : chaque « return » de la fonction appelée."""
        cible = self._cible(m, e, fn) if isinstance(e, ast.Call) else None
        if cible is None:
            raise NonResolu(f"{m.nom} l. {e.lineno} : déballage de {ast.unparse(e)}")
        out = []
        for m2, fd in cible:
            for n in ast.walk(fd):
                if isinstance(n, ast.Return) and n.value is not None and m2.fonction_de(n) is fd:
                    out += [(m2, fd, t) for t in _branches(n.value)]
        return out

    def _parametre(self, m, fn, nom, pile):
        args = fn.args
        pos = [a.arg for a in args.posonlyargs + args.args]
        out = set()
        defauts = dict(zip(pos[len(pos) - len(args.defaults):], args.defaults))
        defauts.update({a.arg: d for a, d in zip(args.kwonlyargs, args.kw_defaults) if d is not None})
        if nom in defauts:
            out |= self.valeurs(m, defauts[nom], None, pile)
        appels = 0
        for n in ast.walk(m.arbre):
            if isinstance(n, ast.Call) and ((isinstance(n.func, ast.Name) and n.func.id == fn.name)
                                            or (isinstance(n.func, ast.Attribute) and n.func.attr == fn.name
                                                and isinstance(n.func.value, ast.Name) and n.func.value.id == "self")):
                appels += 1
                decal = 1 if pos and pos[0] == "self" else 0
                k = next((kw.value for kw in n.keywords if kw.arg == nom), None)
                if k is None and nom in pos and pos.index(nom) - decal < len(n.args):
                    k = n.args[pos.index(nom) - decal]
                if k is not None:
                    out |= self.valeurs(m, k, m.fonction_de(n), pile)
        if not appels and nom not in defauts:
            raise NonResolu(f"{m.nom} : le paramètre {nom} de {fn.name} (aucun appel dans le module)")
        return out

    def _table(self, m, e, fn, pile):
        """Les expressions-valeurs d'une table (dict) nommée."""
        if isinstance(e, ast.Name):
            cand = m.globaux.get(e.id)
            mod = m
        elif isinstance(e, ast.Attribute) and isinstance(e.value, ast.Name) and e.value.id in m.alias:
            mod = self.mods[m.alias[e.value.id]]
            cand = mod.globaux.get(e.attr)
        else:
            cand, mod = None, m
        if not cand or not all(isinstance(c, ast.Dict) for c in cand):
            raise NonResolu(f"{m.nom} l. {getattr(e, 'lineno', '?')} : table {ast.unparse(e)}")
        return mod, [v for c in cand for v in c.values]

    def _indice(self, m, e, fn, pile):
        # table[k][i] : l'élément i de chaque tuple de la table
        if isinstance(e.value, ast.Subscript) and isinstance(e.slice, ast.Constant) and isinstance(e.slice.value, int):
            mod, vals = self._table(m, e.value.value, fn, pile)
            return set().union(*(self._element(v, e.slice.value, mod, None, pile) for v in vals))
        mod, vals = self._table(m, e.value, fn, pile)
        return set().union(*(self.valeurs(mod, v, None, pile) for v in vals))

    def _cible(self, m, e, fn):
        """[(module, FunctionDef)] que l'appel ``e`` peut atteindre, ou None : une fonction du module, d'un module api_web
        importé, une méthode (« self.f ») ; et un MODULE PASSÉ EN PARAMÈTRE (« M._niv(v) », api_web/plaque_compact.bloc reçoit
        api_web.dalle) : toutes les fonctions de ce nom des modules api_web (une sur-approximation sûre)."""
        f = e.func
        if isinstance(f, ast.Name) and f.id in m.fonctions:
            return [(m, m.fonctions[f.id])]
        if isinstance(f, ast.Attribute) and isinstance(f.value, ast.Name):
            if f.value.id in m.alias:
                m2 = self.mods[m.alias[f.value.id]]
                return [(m2, m2.fonctions[f.attr])] if f.attr in m2.fonctions else None
            if f.value.id == "self" and f.attr in m.fonctions:
                return [(m, m.fonctions[f.attr])]
            if fn is not None and not isinstance(fn, ast.Lambda) and f.value.id in [a.arg for a in fn.args.posonlyargs + fn.args.args + fn.args.kwonlyargs]:
                mods = self._modules_parametre(m, fn, f.value.id)
                cands = [(m2, m2.fonctions[f.attr]) for m2 in mods if f.attr in m2.fonctions]
                if len(cands) != len(mods):
                    raise NonResolu(f"{m.nom} l. {e.lineno} : {ast.unparse(f)} (un module passé sans cette fonction)")
                return cands or None
        return None

    def _modules_parametre(self, m, fn, nom):
        """Les modules api_web qu'un paramètre ``nom`` de ``fn`` (module ``m``) peut recevoir : l'argument de chaque appel de
        ``fn``, dans tous les modules (« PC.bloc(M, …) »), résolu jusqu'à un module (« sys.modules[__name__] », un alias, une
        variable, ce que rend une fonction)."""
        pos = [a.arg for a in fn.args.posonlyargs + fn.args.args]
        out = []
        for m2 in self.mods.values():
            for n in ast.walk(m2.arbre):
                if not isinstance(n, ast.Call):
                    continue
                f = n.func
                vise = ((m2 is m and isinstance(f, ast.Name) and f.id == fn.name)
                        or (isinstance(f, ast.Attribute) and f.attr == fn.name and isinstance(f.value, ast.Name)
                            and m2.alias.get(f.value.id) == m.nom))
                if not vise:
                    continue
                k = next((kw.value for kw in n.keywords if kw.arg == nom), None)
                if k is None and nom in pos and pos.index(nom) < len(n.args):
                    k = n.args[pos.index(nom)]
                if k is None:
                    raise NonResolu(f"{m2.nom} l. {n.lineno} : {fn.name} appelé sans {nom}")
                for x in self._modules_de(m2, k, m2.fonction_de(n), ()):
                    if x not in out:
                        out.append(x)
        if not out:
            raise NonResolu(f"{m.nom} : le paramètre {nom} de {fn.name} (aucun appel)")
        return out

    def _modules_de(self, m, e, fn, pile):
        """Le(s) module(s) api_web que vaut l'expression ``e``."""
        if (m.nom, id(e)) in pile:
            return []
        pile = pile + ((m.nom, id(e)),)
        if isinstance(e, ast.Name):
            if e.id in m.alias:
                return [self.mods[m.alias[e.id]]]
            vals = []
            if fn is not None:
                vals = [n.value for n in ast.walk(fn) if isinstance(n, ast.Assign)
                        and any(isinstance(t, ast.Name) and t.id == e.id for t in n.targets)]
            vals = vals or m.globaux.get(e.id, [])
            if not vals:
                raise NonResolu(f"{m.nom} : le module {e.id}")
            return [x for v in vals for x in self._modules_de(m, v, fn, pile)]
        if (isinstance(e, ast.Subscript) and ast.unparse(e) == "sys.modules[__name__]"):
            return [m]
        if isinstance(e, ast.Call):
            cible = self._cible(m, e, fn)
            if cible:
                return [x for m2, fd in cible for n in ast.walk(fd) if isinstance(n, ast.Return) and n.value is not None
                        and m2.fonction_de(n) is fd for x in self._modules_de(m2, n.value, fd, pile)]
        raise NonResolu(f"{m.nom} l. {getattr(e, 'lineno', '?')} : le module {ast.unparse(e)}")

    def _appel(self, m, e, fn, pile):
        f = e.func
        if isinstance(f, ast.Attribute) and f.attr == "get":                          # table.get(k, défaut)
            mod, vals = self._table(m, f.value, fn, pile)
            out = set().union(*(self.valeurs(mod, v, None, pile) for v in vals))
            if len(e.args) > 1:
                out |= self.valeurs(m, e.args[1], fn, pile)
            return out
        cible = self._cible(m, e, fn)
        if cible is None:
            raise NonResolu(f"{m.nom} l. {e.lineno} : appel {ast.unparse(f)}")
        return set().union(*(self._rendus(m2, fd, pile) for m2, fd in cible))

    def _rendus(self, m, fd, pile):
        out = set()
        for n in ast.walk(fd):
            if isinstance(n, ast.Return) and n.value is not None and m.fonction_de(n) is fd:
                out |= self.valeurs(m, n.value, fd, pile)
        return out


def _branches(e):
    """Les expressions qu'une valeur rendue peut prendre : les deux branches d'un « a if c else b », récursivement."""
    if isinstance(e, ast.IfExp):
        return _branches(e.body) + _branches(e.orelse)
    return [e]


def _lie(cible, nom):
    if isinstance(cible, ast.Name):
        return cible.id == nom
    if isinstance(cible, (ast.Tuple, ast.List)):
        return any(_lie(x, nom) for x in cible.elts)
    return False


def _arg(appel, pos, nom):
    k = next((kw.value for kw in appel.keywords if kw.arg == nom), None)
    if k is None and pos < len(appel.args):
        k = appel.args[pos]
    return k


def appels_jauge(R: Resolveur):
    """[(module, ligne, fonction, {classes}, taux écrit None ?, faute de résolution)] — chaque appel de ligne_res / ligne_verif
    du code commun, hors sa définition."""
    out = []
    for nom, m in R.mods.items():
        for n in ast.walk(m.arbre):
            if not isinstance(n, ast.Call):
                continue
            f = n.func
            quoi = f.attr if isinstance(f, ast.Attribute) else (f.id if isinstance(f, ast.Name) else None)
            if quoi not in LIGNES:
                continue
            if isinstance(f, ast.Attribute) and not (isinstance(f.value, ast.Name) and m.alias.get(f.value.id) == "commun"):
                continue
            if isinstance(f, ast.Name) and nom != "commun":
                continue
            p_taux, p_niv = LIGNES[quoi]
            taux, niv = _arg(n, p_taux, "taux"), _arg(n, p_niv, "niv")
            sans_taux = isinstance(taux, ast.Constant) and taux.value is None
            fn = m.fonction_de(n)
            try:
                cls = R.valeurs(m, niv, fn)
                err = None
            except NonResolu as x:
                cls, err = set(), str(x)
            out.append((nom, n.lineno, quoi, cls, sans_taux, err))
    return out


def couleurs_css():
    """{classe: [fichier:règle]} : les classes « .bar b.<classe> » qui reçoivent un fond dans les feuilles du site."""
    out = {}
    for chemin in sorted(glob.glob(os.path.join(CSS, "**", "*.css"), recursive=True)):
        src = re.sub(r"/\*.*?\*/", "", open(chemin, encoding="utf-8").read(), flags=re.S)
        for sel, decl in re.findall(r"([^{}]+)\{([^{}]*)\}", src):
            if not re.search(r"(^|;)\s*background(-color)?\s*:", decl):
                continue
            for s in sel.split(","):
                mm = re.fullmatch(r"\s*\.bar\s+b\.([a-z]+)\s*", s)
                if mm:
                    out.setdefault(mm.group(1), []).append(os.path.relpath(chemin, RACINE))
    return out


def main() -> int:
    R = Resolveur()
    appels = appels_jauge(R)
    fautes = [a for a in appels if a[5]]
    chk(f"chaque appel des lignes à jauge du code commun (commun.ligne_res, commun.ligne_verif) est trouvé dans api_web/*.py : "
        f"{len(appels)} appels, {len({a[0] for a in appels})} modules", len(appels) >= 80 and len({a[0] for a in appels}) >= 20,
        sorted({a[0] for a in appels}))
    chk(f"la classe de chaque jauge est RÉSOLUE jusqu'à ses valeurs littérales — {len(fautes)} appel(s) non résolu(s)", not fautes,
        "\n".join(f"{a[0]}.py l. {a[1]} : {a[5]}" for a in fautes))
    avec_taux = {}
    for nom, ligne, quoi, cls, sans_taux, _e in appels:
        if not sans_taux:
            for c in cls:
                avec_taux.setdefault(c, []).append(f"{nom}.py l. {ligne}")
    css = couleurs_css()
    print("   classes qui peuvent porter un taux :", {c: len(v) for c, v in sorted(avec_taux.items())})
    print("   classes colorées (.bar b.<classe>) :", {c: v for c, v in sorted(css.items())})
    chk("les classes du code couleur (r, f, p) et « À vérifier » (v) sont parmi celles que l'écran pose sur une jauge à taux "
        "(la résolution voit les tables de niveaux, dont MO.WARN → « v » des fondations de grue)",
        {"r", "f", "p", "v"} <= set(avec_taux), sorted(avec_taux))
    manquent = {c: v[:4] for c, v in avec_taux.items() if c not in css}
    chk("chaque classe qu'une jauge peut porter AVEC un taux a sa couleur de fond (« .bar b.<classe> » dans site/web/css) — "
        "sinon la jauge se dessine dans la couleur de sa piste, invisible", not manquent, manquent)
    print(f"\nRÉSULTAT : {len(OK)} OK, {len(KO)} échec(s)")
    for nom, info in KO:
        print("   -", nom, "|", str(info)[:300])
    return 1 if KO else 0


if __name__ == "__main__":
    sys.exit(main())
