# -*- coding: utf-8 -*-
"""GARDE DE CLASSE « point décimal » côté CODE (lot DH, classe 4 ; plan G2) : un CLIQUET sur l'arbre syntaxique des
fichiers que le site EXPÉDIE.

Pourquoi un cliquet : les textes que l'œil lit sont composés avec les formats de Python (« {x:g} », « {x:.2f} »,
« {x!r} », str(x)), qui écrivent le point décimal ; cinq convertisseurs posés APRÈS coup les rattrapent, chacun sur
une surface. Un texte qui atteint l'œil par un chemin sans convertisseur garde son point — et une branche qu'aucun cas
ni aucune saisie n'atteint ne se voit pas à l'exécution (les 936 sites « à risque » de l'inventaire C). Le cliquet
les compte, fichier par fichier, sans rien exécuter : un compte qui MONTE est un nouveau format au point dans un texte
lu (rouge) ; un compte qui BAISSE sans que le registre suive est rouge aussi (le registre dit toujours ce qui reste).

CE QUI EST COMPTÉ (``releve``), dans chaque fichier Python EXPÉDIÉ — ceux de moteur/moteur.zip et moteur/note.zip,
lus dans les paquets que site/web/construire.py a construits, plus ce que construire.py empaquette ENTIER
(PAQUETS_ENTIERS, ndc_pdf/*.py) : un fichier neuf y compte avant la prochaine reconstruction :
- « :g »   : une valeur d'une f-string formatée en g/G (« {x:g} », « {x:.3g} ») ;
- « :.Nf » : formatée en f/F/e/E/% (« {x:.2f} », « {x:.1%} ») ;
- « !r »   : la conversion repr (« {x!r} » : « -20.0 ») ;
- « str(float) » : « {round(x, 2)} », « {float(x)} », str(round(x, n)), str(float(x)) dans une f-string ou une
  concaténation, et « "%.2f" % x », « "{:.1f}".format(x) » ;
… QUAND le texte qui les porte contient des LETTRES (un texte lu : « L = {x:g} m »). Ne comptent pas :
- une valeur seule, ou entourée de chiffres et de ponctuation (« {x:.1f},{y:.1f} ») : un nombre isolé ;
- une valeur DANS une balise, hors des attributs lus par l'œil (``ATTRIBUTS_LUS`` : title, placeholder, value, alt,
  aria-label) : une coordonnée de dessin (« <line x1="{x:.1f}" … »), lue par la machine ;
- un chemin, une transformation ou un style de dessin (« M{x:.1f} {y:.1f} L… », « translate({x:.1f},{y:.1f}) »,
  « width:{w:.1f}px ») : la syntaxe d'une machine (``_MACHINE_TEXTE``) ;
- les fonctions qui écrivent un FORMAT MACHINE, NOMMÉES une par une avec leur raison (``FORMATS_MACHINE``).

    /usr/bin/python3.12 tests/test_formats_lus.py            (une dizaine de secondes)
    /usr/bin/python3.12 tests/test_formats_lus.py --liste    (chaque occurrence comptée, fichier par fichier)

Le registre (tests/donnees/registres/formats_lus.json) : un compte par fichier et par motif, la correction du plan qui
le fera baisser. Il est écrit par outils/registres_gardes.py, jamais par cette suite (tests/outils_gardes/registre.py).

UNE BAISSE N'EST PAS TOUJOURS UNE CORRECTION (constat de relecture du 16/12/2026) : « {x:g} » remplacé par « {x} » fait
baisser le compte, et le point reste (« 45.0 »). Chaque occurrence du registre qui a disparu est donc RECHERCHÉE dans le
code d'aujourd'hui (même fichier, même fonction, même texte autour) : si sa valeur y est devenue NUE (sans format, ni
l'appel d'un formateur — seuls « str(…) » et « abs(…) » d'une valeur comptent comme nus), c'est une faute (``devenus_nus``) ; la garde rougit et ``--retirer`` refuse.
MUTATION (jouée dans une copie, 16/12/2026) : remettre « {d[0]:.2f} » dans acier/soudures/groupe._refus_axe une fois
les soudures corrigées — le cliquet rougit, même si aucun cas n'atteint ce refus.
"""
import ast
import collections
import importlib.util
import os
import re
import sys
import time
import zipfile

RACINE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(RACINE, "tests"))

from outils_gardes import registre as RG  # noqa: E402

NOM = "formats_lus"
OK, KO = [], []


def chk(nom, cond, info=""):
    (OK if cond else KO).append((nom, info))
    print(("OK   " if cond else "KO   ") + nom + ("" if cond else "\n        | " + str(info)[:5000].replace("\n", "\n        | ")))


# ====================================================================== les fichiers EXPÉDIÉS (site/web/construire.py)
def _construire():
    spec = importlib.util.spec_from_file_location("construire_lu", os.path.join(RACINE, "site", "web", "construire.py"))
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def fichiers_expedies() -> list:
    """Les fichiers Python du dépôt que le site expédie : ceux des deux paquets (moteur.zip, note.zip) que construire.py
    a écrits, plus ce que construire.py empaquette ENTIER (PAQUETS_ENTIERS ; ndc_pdf/*.py pour la note), lus dans
    construire.py — jamais recopiés ici. Les fichiers de reportlab et le Pillow factice ne sont pas du dépôt."""
    B = _construire()
    moteur = os.path.join(B.ICI, "moteur")
    noms = set()
    for z in ("moteur.zip", "note.zip"):
        with zipfile.ZipFile(os.path.join(moteur, z)) as f:
            noms |= {n for n in f.namelist() if n.endswith(".py")}
    for paquet in B.PAQUETS_ENTIERS:
        for d, _, fs in os.walk(os.path.join(RACINE, paquet)):
            if "__pycache__" not in d:
                noms |= {os.path.relpath(os.path.join(d, f), RACINE).replace(os.sep, "/") for f in fs if f.endswith(".py")}
    noms |= {f"ndc_pdf/{f}" for f in os.listdir(os.path.join(RACINE, "ndc_pdf")) if f.endswith(".py")}
    return sorted(n for n in noms if os.path.isfile(os.path.join(RACINE, n)))


# ====================================================================== la règle (écrite une fois)
ATTRIBUTS_LUS = {"title", "placeholder", "value", "alt", "aria-label"}
_LETTRE = re.compile(r"[^\W\d_]")
# la syntaxe d'une MACHINE hors balise : un chemin SVG (des commandes d'une lettre entre des nombres), une transformation
# ou une couleur (« translate(…) », « rgba(…) »), une déclaration de style (« width:…px »)
# (un chemin : des commandes d'une lettre — capitales ou minuscules, constat de relecture du 16/12/2026 —, chacune suivie
#  d'au moins un argument, valeur ou nombre écrit, sauf la fermeture Z ; il s'ouvre sur une capitale ou sur « m » ; une
#  capitale finale sans argument est suivie de ses arguments par concaténation (« M¤ ¤ L" + " L".join(…) ») ;
#  « t ¤ mm » n'en est pas un : « m » n'a pas d'argument)
_ARG = r"[¤\x00\d.\-+]+"
_CMD = r"\s*" + _ARG + r"(?:[\s,]+" + _ARG + r")*[\s,]*"
_CHEMIN_SVG = re.compile(r"^\s*(?:[MLHVCSQTA]|m)" + _CMD + r"(?:[MLHVCSQTAmlhvcsqta]" + _CMD + r"|[Zz][\s,]*)*"
                         r"(?:[MLHVCSQTA][\s,]*)?$")
_FONCTIONS_SVG = re.compile(r"\b(?:translate|rotate|scale|matrix|skewX|skewY|rgba?|hsla?|calc|url)\(")
_STYLE = re.compile(r"(?:^|[;\s\"'{])(?:width|height|left|top|right|bottom|opacity|font-size|stroke-width|line-height|"
                    r"margin(?:-[a-z]+)?|padding(?:-[a-z]+)?|flex(?:-basis)?|min-width|max-width|min-height|max-height|gap|"
                    r"border(?:-[a-z]+)*|fill-opacity|stroke-opacity|letter-spacing|--[a-z][a-z0-9-]*):\s*$")
# (27/12/2026, réunion de l'étape 5 — la sonde se trompait) … et une PROPRIÉTÉ PERSONNALISÉE (« --dx-m:0.4321 », le rapport
# d'une variante de dessin, api_web/dessin_formats.py) : le navigateur la lit, jamais l'œil. Elle ne se voyait qu'écrite dans une
# chaîne à part, hors de son attribut ``style`` (« f";--dx-m:{rm:.4f}" if m else "" »).
# les fonctions qui écrivent un FORMAT MACHINE (fichier lu par un autre logiciel, jamais par l'œil) : (fichier,
# fonction) → la raison. Une fonction neuve qui écrit un format machine s'ajoute ICI, avec sa raison.
FORMATS_MACHINE = {
    ("beton/fondation_grue/export.py", "modeles_rbar"):
        "export RBAR : le nom d'un modèle d'armatures dans le fichier JSON que l'outil de plans RBAR relit (sa clé, pas une phrase)",
    ("beton/fondation_grue/export.py", "_pieux_rbar"):
        "export RBAR : le code et le nom du type de pieu dans le « types.json » de RBAR (format de l'outil de plans)",
    ("beton/fondation_grue/export.py", "_massifs_rbar"):
        "export RBAR : le code et le nom du type de massif dans le « types.json » de RBAR (format de l'outil de plans, comme "
        "_pieux_rbar)",
    ("saf/fondation_grue/ecriture.py", "feuilles"):
        "fichier SAF : le texte de la feuille « Model » que SCIA relit ; ses octets ne changent pas (plan K4.6)",
}


# les FORMATEURS DU SITE (la règle, écrite une fois de chaque côté : le moteur et l'écran, copies nommées liées par
# tests/test_api_web_assemblages.py § 14) : leur passage du point à la virgule EST la règle, pas un rattrapage
FORMATEURS_DU_SITE = {("acier/formats.py", "F"), ("acier/formats.py", "nb"), ("api_web/commun.py", "nb"),
                      ("api_web/commun.py", "pc")}


def _nue(fv: ast.FormattedValue) -> bool:
    """Une valeur de f-string NUE : sans format, sans conversion repr, et qui n'est pas l'appel d'un formateur (un nom,
    un attribut, un indice, un calcul, ou str(…) d'eux)."""
    if fv.format_spec is not None or fv.conversion == ord("r"):
        return False
    v = fv.value
    if isinstance(v, ast.Call):
        nom = v.func.attr if isinstance(v.func, ast.Attribute) else (v.func.id if isinstance(v.func, ast.Name) else "")
        return nom in ("str", "abs") and bool(v.args)        # (un autre appel : un formateur, ou un entier — pas jugé)
    return isinstance(v, (ast.Name, ast.Attribute, ast.Subscript, ast.BinOp, ast.UnaryOp))


def devenus_nus(registre) -> list:
    """Les occurrences du registre qui ont DISPARU parce que leur valeur est devenue NUE : leur f-string est encore là
    (même fichier, même fonction, même texte autour, la valeur marquée), sans format. [« fichier:ligne fonction : texte »]."""
    out = []
    par_fichier = {}
    for e in (registre or {}).get("entrees", []):
        f, motif = e["cle"].split(" · ", 1)
        for o in e.get("occurrences") or []:
            par_fichier.setdefault(f, []).append((motif, o))
    for f, occs in sorted(par_fichier.items()):
        if not os.path.isfile(os.path.join(RACINE, f)):
            continue
        with open(os.path.join(RACINE, f), encoding="utf-8") as fh:
            arbre = ast.parse(fh.read())
        lec = _Lecteur(f)
        lec.visit(arbre)
        restants = {(o["fonction"], o["texte"][:120]) for o in lec.occ}
        nues = []

        class _Nues(ast.NodeVisitor):
            def __init__(self):
                self.pile = []

            def _def(self, n):
                self.pile.append(n.name)
                self.generic_visit(n)
                self.pile.pop()

            visit_FunctionDef = visit_AsyncFunctionDef = visit_ClassDef = _def

            def visit_JoinedStr(self, n):
                for v in n.values:
                    if isinstance(v, ast.FormattedValue) and _nue(v):
                        nues.append((".".join(self.pile) or "<module>", _gabarit(n, v), v.lineno))
                self.generic_visit(n)

        _Nues().visit(arbre)
        for motif, o in occs:
            if (o["fonction"], o["texte"][:120]) in restants:
                continue
            for fon, g, ln in nues:
                if fon == o["fonction"] and g.replace("\x00", "⟦" + motif + "⟧")[:160][:120] == o["texte"][:120]:
                    out.append(f"{f}:{ln} {fon} : « {o['texte'][:90]} » — la valeur est devenue NUE (le point reste)")
                    break
    return out


def _spec(fv: ast.FormattedValue) -> str:
    if fv.format_spec is None:
        return ""
    return "".join(v.value if isinstance(v, ast.Constant) else "{…}" for v in fv.format_spec.values)


def _flottant_appel(n) -> bool:
    """round(x, n≥1) ou float(x) : un flottant certain."""
    if not isinstance(n, ast.Call) or not isinstance(n.func, ast.Name):
        return False
    if n.func.id == "float":
        return True
    if n.func.id == "round" and len(n.args) == 2:
        a = n.args[1]
        return not (isinstance(a, ast.Constant) and a.value in (0, None))
    return False


def motif_valeur(fv: ast.FormattedValue):
    """Le motif d'une valeur de f-string qui écrit le point décimal, ou None."""
    if fv.conversion == ord("r"):
        return "!r"
    s = _spec(fv)
    if s.endswith(("g", "G")):
        return ":g"
    if s.endswith(("f", "F", "e", "E", "%")):
        return ":.Nf"
    if not s and _flottant_appel(fv.value):
        return "str(float)"
    return None


def _gabarit(js: ast.JoinedStr, cible) -> str:
    out = []
    for v in js.values:
        if isinstance(v, ast.Constant):
            out.append(str(v.value))
        else:
            out.append("\x00" if v is cible else "¤")
    return "".join(out)


_BALISE = re.compile(r"<[A-Za-z/!?][^<>]*>")
_ATTRIBUT_OUVERT = re.compile(r"""([\w:-]+)\s*=\s*(["'])[^"']*$""")


def position(g: str) -> str:
    """Où tombe la valeur (« \\x00 ») dans le gabarit ``g`` d'une f-string : « lu » (un texte, ou un attribut que l'œil
    lit), « isolé » (aucune lettre autour), « machine » (attribut de dessin, chemin, transformation, style)."""
    i = g.index("\x00")
    avant = g[:i]
    ouverte = max(avant.rfind("<"), -1)
    fermee = avant.rfind(">")
    if ouverte > fermee and re.match(r"<[A-Za-z/!?]", avant[ouverte:]):
        m = _ATTRIBUT_OUVERT.search(avant[ouverte:])
        return "lu" if m and m.group(1).lower() in ATTRIBUTS_LUS else "machine"
    m = _ATTRIBUT_OUVERT.search(avant)                  # un morceau d'attribut sans sa balise (« x="{x:.1f}" »)
    if m and not re.search(r"[<>]", avant[m.start():]):
        return "lu" if m.group(1).lower() in ATTRIBUTS_LUS else "machine"
    visible = _BALISE.sub(" ", g)
    if not _LETTRE.search(visible.replace("¤", " ").replace("\x00", " ")):
        return "isolé"
    if _CHEMIN_SVG.match(visible) or _FONCTIONS_SVG.search(visible):
        return "machine"
    avant_v, apres_v = visible.split("\x00", 1)
    if _STYLE.search(avant_v.replace("¤", "0")) and re.match(r"(?:px|pt|em|rem|%|vh|vw)?\s*(?:;|$|[\"'])", apres_v):
        return "machine"
    return "lu"


def _a_lettres(n) -> bool:
    """Une concaténation (BinOp +) qui porte un texte avec des lettres."""
    for c in ast.walk(n):
        if isinstance(c, ast.Constant) and isinstance(c.value, str) and _LETTRE.search(_BALISE.sub(" ", c.value)):
            return True
        if isinstance(c, ast.JoinedStr):
            for v in c.values:
                if isinstance(v, ast.Constant) and _LETTRE.search(_BALISE.sub(" ", str(v.value))):
                    return True
    return False


class _Lecteur(ast.NodeVisitor):
    def __init__(self, rel):
        self.rel, self.pile, self.occ = rel, [], []

    def _fonction(self):
        return ".".join(self.pile) or "<module>"

    def _visiter_def(self, n):
        self.pile.append(n.name)
        self.generic_visit(n)
        self.pile.pop()

    visit_FunctionDef = visit_AsyncFunctionDef = visit_ClassDef = _visiter_def

    def _noter(self, n, motif, pos, texte):
        self.occ.append({"fichier": self.rel, "fonction": self._fonction(), "ligne": n.lineno, "motif": motif,
                         "position": pos, "texte": texte[:160]})

    def visit_JoinedStr(self, n):
        for v in n.values:
            if isinstance(v, ast.FormattedValue):
                m = motif_valeur(v)
                if m:
                    g = _gabarit(n, v)
                    self._noter(v, m, position(g), g.replace("\x00", "⟦" + m + "⟧"))
        self.generic_visit(n)

    def visit_BinOp(self, n):
        # « "%.2f mm" % x »
        if isinstance(n.op, ast.Mod) and isinstance(n.left, ast.Constant) and isinstance(n.left.value, str):
            s = n.left.value
            if re.search(r"%[-+ #0]*\d*(?:\.\d+)?[eEfFgG]", s):
                pos = "lu" if _LETTRE.search(_BALISE.sub(" ", re.sub(r"%[-+ #0]*\d*(?:\.\d+)?[a-zA-Z%]", " ", s))) else "isolé"
                self._noter(n, "str(float)", pos, s)
        # « "L = " + str(round(x, 2)) + " m" »
        if isinstance(n.op, ast.Add) and not isinstance(getattr(n, "_parent", None), ast.BinOp):
            for c in ast.walk(n):
                if isinstance(c, ast.Call) and isinstance(c.func, ast.Name) and c.func.id in ("str", "repr") and c.args \
                        and _flottant_appel(c.args[0]):
                    self._noter(c, "str(float)", "lu" if _a_lettres(n) else "isolé", ast.unparse(n)[:160])
        self.generic_visit(n)

    def visit_Call(self, n):
        # un CONVERTISSEUR posé après coup : « texte.replace(".", ",") », « _DECIMALE.sub(r"\1,\2", texte) »,
        # « re.sub(r"(\d)\.(\d)", r"\1,\2", texte) » — hors des formateurs du site
        if isinstance(n.func, ast.Attribute):
            a = [x.value if isinstance(x, ast.Constant) and isinstance(x.value, str) else None for x in n.args[:3]]
            conv = (n.func.attr == "replace" and a[:2] == [".", ","]) or \
                   (n.func.attr == "sub" and len(a) >= 1 and a[0] is not None and "," in a[0] and re.search(r"\\\d|\\g<", a[0])) or \
                   (n.func.attr == "sub" and len(a) >= 2 and a[1] is not None and a[0] is not None and "," in a[1]
                    and re.search(r"\\\d|\\g<", a[1]) and "\\." in a[0])
            if conv and (self.rel, self._fonction().split(".")[0]) not in FORMATEURS_DU_SITE:
                self._noter(n, "→,", "lu", ast.unparse(n)[:160])
        # « "{:.1f} kN".format(x) »
        if isinstance(n.func, ast.Attribute) and n.func.attr == "format" and isinstance(n.func.value, ast.Constant) \
                and isinstance(n.func.value.value, str):
            s = n.func.value.value
            if re.search(r"\{[^{}]*:[^{}]*[eEfFgG%]\}", s) or re.search(r"\{[^{}]*![r]", s):
                pos = "lu" if _LETTRE.search(_BALISE.sub(" ", re.sub(r"\{[^{}]*\}", " ", s))) else "isolé"
                self._noter(n, "str(float)", pos, s)
        self.generic_visit(n)


def _parents(arbre):
    for n in ast.walk(arbre):
        for c in ast.iter_child_nodes(n):
            c._parent = n


def occurrences(rel: str, source: str = None) -> list:
    """Chaque format au point d'un fichier : {fichier, fonction, ligne, motif, position, texte, compte, raison}."""
    if source is None:
        with open(os.path.join(RACINE, rel), encoding="utf-8") as f:
            source = f.read()
    arbre = ast.parse(source)
    _parents(arbre)
    lec = _Lecteur(rel)
    lec.visit(arbre)
    out = []
    for o in lec.occ:
        raison = None
        for (fic, fon), r in FORMATS_MACHINE.items():
            if fic == rel and (o["fonction"] == fon or o["fonction"].startswith(fon + ".")):
                raison = r
        o["compte"] = o["position"] == "lu" and raison is None
        o["raison"] = raison
        out.append(o)
    return out


def releve(fichiers=None) -> dict:
    """{fichier: {motif: compte}} des occurrences COMPTÉES (un texte lu), pour chaque fichier expédié qui en a."""
    out = {}
    for rel in fichiers or fichiers_expedies():
        c = collections.Counter(o["motif"] for o in occurrences(rel) if o["compte"])
        if c:
            out[rel] = dict(sorted(c.items()))
    return out


def cles(rel_comptes: dict) -> dict:
    """Le relevé en clés de registre : « fichier · motif » → compte."""
    return {f"{f} · {m}": n for f, c in rel_comptes.items() for m, n in c.items()}


# ====================================================================== les contrôles de la règle elle-même
def _regle():
    def compte(src):
        return [(o["motif"], o["position"]) for o in occurrences("essai.py", src)]

    cas = [
        ('f"direction ({d[0]:.2f} ; {d[1]:.2f})"', [(":.Nf", "lu"), (":.Nf", "lu")]),
        ('f"portée {x:g} cm"', [(":g", "lu")]),
        ('f"reçu {x!r}"', [("!r", "lu")]),
        ('f"L = {round(x, 2)} m"', [("str(float)", "lu")]),
        ('"L = " + str(round(x, 2)) + " m"', [("str(float)", "lu")]),
        ('"%.2f mm" % x', [("str(float)", "lu")]),
        ('"{:.1f} kN".format(x)', [("str(float)", "lu")]),
        ('f"{x:.2f}"', [(":.Nf", "isolé")]),
        ('f"{x:.1f},{y:.1f}"', [(":.Nf", "isolé"), (":.Nf", "isolé")]),
        ('f\'<line x1="{x:.1f}" y1="{y:.1f}"/>\'', [(":.Nf", "machine"), (":.Nf", "machine")]),
        ('f\' x="{x:.1f}"\'', [(":.Nf", "machine")]),
        ('f\'<text x="{x:.1f}">{v:.1f} kN</text>\'', [(":.Nf", "machine"), (":.Nf", "lu")]),
        ('f\'<rect title="L = {x:g} m"/>\'', [(":g", "lu")]),
        ('f"M{x:.1f},{y:.1f} L{a:.1f},{b:.1f} Z"', [(":.Nf", "machine")] * 4),
        ('f"M{x:.1f} {y:.1f}l{a:.1f} 7"', [(":.Nf", "machine")] * 3),
        ('f"M{x:.1f} {y:.1f}h24"', [(":.Nf", "machine")] * 2),
        ('f"M{x:.1f} {y:.1f}H{a:.1f}M{b:.1f} {c:.1f}v8"', [(":.Nf", "machine")] * 5),
        ('f"t {x:g} mm"', [(":g", "lu")]),
        ('f"t {x:g} m"', [(":g", "lu")]),
        ('f"L {x:.2f} m"', [(":.Nf", "lu")]),
        ('f"M{x:.1f} {y:.1f} L"', [(":.Nf", "machine")] * 2),
        ('f"translate({x:.1f},{y:.1f}) rotate({a:.1f})"', [(":.Nf", "machine")] * 3),
        ('f"width:{w:.1f}px"', [(":.Nf", "machine")]),
        ('f"{x:.1f} m"', [(":.Nf", "lu")]),
        ('f"{n:d} barres"', []),
        ('f"a < {x:g} mm"', [(":g", "lu")]),
        ('f"t {s} {x:g} mm"', [(":g", "lu")]),
        ('f"maintien : genre parmi {g} — reçu {x!r}"', [("!r", "lu")]),
        ('f"left:{x:.1f}px;top:{y:.1f}px"', [(":.Nf", "machine"), (":.Nf", "machine")]),
        ('f";--dx-m:{x:.4f}"', [(":.Nf", "machine")]),
        ('f"--dx-m : {x:.4f}"', [(":.Nf", "lu")]),
        ('t.replace(".", ",")', [("→,", "lu")]),
        ('_DECIMALE.sub(r"\\1,\\2", t)', [("→,", "lu")]),
        ('re.sub(r"(\\d)\\.(\\d)", r"\\1,\\2", t)', [("→,", "lu")]),
        ('t.replace(",", " ")', []),
    ]
    for src, attendu in cas:
        vu = compte(src)
        chk(f"la règle : {src} → {attendu or 'rien'}", vu == attendu, vu)


# ====================================================================== la suite
def main(argv) -> int:
    t0 = time.time()
    if "--liste" in argv:
        for rel in fichiers_expedies():
            for o in occurrences(rel):
                if o["compte"]:
                    print(f"{o['fichier']}:{o['ligne']} [{o['motif']}] {o['fonction']} :: {o['texte']}")
        return 0
    _regle()
    fs = fichiers_expedies()
    chk(f"les fichiers expédiés sont lus dans les paquets de construire.py ({len(fs)} fichiers Python du dépôt)", len(fs) > 300, len(fs))
    for (fic, fon), raison in FORMATS_MACHINE.items():
        occ = [o for o in occurrences(fic) if o["raison"] == raison] if os.path.isfile(os.path.join(RACINE, fic)) else []
        chk(f"format machine nommé : {fic} · {fon} existe et écrit encore un format au point ({raison[:60]}…)", bool(occ), fic)
    rel = releve(fs)
    total = sum(sum(c.values()) for c in rel.values())
    print(f"     {total} formats au point dans un texte lu, dans {len(rel)} fichiers expédiés")
    RG.controler(chk, NOM, cles(rel))
    bas = {"entrees": [{"cle": "api_web/sol.py · →,", "n": 3}]}
    somme = [RG.croissances(RG.d_origine({"entrees": [{"cle": "api_web/sol.py · →,", "n": 2}, {"cle": "api_web/sol_mots.py · →,", "n": n}]}, NOM), bas)
             for n in (1, 2)]
    chk("un format qui a suivi son code dans un autre fichier (RG.DEMENAGEMENTS) compte avec ceux de son fichier d'origine : 2 + 1 "
        "pour 3 passe, 2 + 2 rougit", somme[0] == [] and somme[1] == ["api_web/sol.py · →,"], somme)
    nus = devenus_nus(RG.lire(NOM))
    chk(f"aucun format au point du registre n'est devenu une valeur NUE (« {{x:g}} » → « {{x}} » fait baisser le compte, le "
        f"point reste) — {len(nus)} trouvé(s)", not nus, "\n".join(nus[:20]))
    print(f"\nDurée : {time.time() - t0:.1f} s")
    print(f"\nRÉSULTAT : {len(OK)} OK, {len(KO)} échec(s)")
    for nom, info in KO:
        print("   -", nom, "|", str(info).splitlines()[0][:200] if str(info) else "")
    return 1 if KO else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
