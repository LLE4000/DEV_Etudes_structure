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
GRANDI au-dessus du PLUS BAS qu'elle a atteint dans ses versions versées (lues par git — constat de relecture du
18/12/2026 : comparée à sa seule création, un appel retiré se remettait sans un rouge).

LES DÉCOUPES (constat de relecture du 18/12/2026) : un texte composé peut aussi être coupé EN SILENCE, sans « … », par une
découpe à borne constante — la case « CHARGES » du cartouche du plancher posait ``ligne_charges()[:70]`` (« (P1 45, P2 50,
P3 55 » : P4 et « kN » perdus ; « y 4,80 » pour une saisie de 4,805 m). Une DÉCOUPE, c'est (lu par l'arbre syntaxique,
dans les fichiers qui font une note ou un dessin : ceux qui importent ``ndc_pdf`` ou ``acier.note_a3``, et ceux dont le
nom dit une note, un dessin, un schéma, un croquis, un rapport, une scène, une vue) : ``x[:N]`` (ou ``x[0:N]``) avec N
constant d'au moins 10 (des caractères), ou ``….envelopper(…)[:N]`` / ``….wrap(…)[:N]`` (des LIGNES d'un texte replié
jetées). La liste ``DECOUPES`` les recense par fichier ; elle ne fait que RÉTRÉCIR, comme ``APPELS`` : une découpe
nouvelle rougit — replier ou abréger chez l'appelant par un libellé court et complet, jamais une découpe.

    /usr/bin/python3.12 tests/test_troncatures.py
"""
import ast
import os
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
    # (29/12/2026, étape 5 de la migration, première livraison : la page A4 des notes d'assemblages est retirée — le site
    #  n'imprime que la note A3 ; 9 appels partent avec elle : doubles cornières 8 → 4, plat d'âme 9 → 6, et les 2 de
    #  « acier/assemblages/poutre_poutre/eclisses/note.py », qui sort de la liste. Trouvé par la porte de la livraison.)
    "acier/assemblages/poutre_poutre/doubles_cornieres/note.py": 4,
    "acier/assemblages/poutre_poutre/plat_ame/note.py": 6,
    "acier/corniere/note_a3_textes.py": 4,
    # (30/12/2026 : l'en-tête et le cartouche des notes sont écrits UNE fois, dans ndc_pdf/gabarit.py — 59 appels → 52 ; le
    #  garde-corps 8 → 5, les fondations de grue 8 → 6, le plancher et acier/note_a3/cartouche.py 2 → 0)
    "acier/garde_corps/note.py": 5,         # (étape 5, E2 : 9 → 8 — le motif d'un refus se replie au bandeau, entier)
    "acier/note_a3/feuille.py": 1,
    "acier/note_a3/recapitulatif.py": 2,
    # (28/12/2026, étape 3 de la migration : « acier/rapport_projet.py » 1 → 0 — son seul appel était la page d'erreur du
    #  rapport de projet de Streamlit, retirée avec lui)
    "acier/soudures/note_a3_textes.py": 4,
    "api_web/biblio_sections_note.py": 1,
    "api_web/note_fondation_grue.py": 6,
    "api_web/note_poutre.py": 1,
    "api_web/note_profil_page.py": 4,
    "api_web/note_saf.py": 2,
    "api_web/prix_grues_rapport.py": 2,
    "bois/poutre/note.py": 1,
    "ndc_pdf/gabarit.py": 2,
    "ndc_pdf/kit.py": 2,
    "ndc_pdf/riche.py": 1,
    "ndc_pdf/styles.py": 4,
}

# LES DÉCOUPES : {fichier: découpes à borne constante} — mesurée le 18/12/2026, après la case « CHARGES » du plancher
# (``charges_courtes`` : un libellé court et complet) ; elle ne fait que RÉTRÉCIR. Ce qui reste, par part de l'étape 4 :
# le garde-corps (message de refus à 90 caractères, colonne CRITÈRE à 24, la liste des montants à 16 lignes : P9), la
# cornière (légendes à 3 et 2 lignes de acier/corniere/note.py, l'ancienne note A4 : CODE MORT depuis l'A3, gardé par la
# décision du bureau du 19/12/2026, étape 4, P8 — RETIRÉ le 27/12/2026 avec l'application Streamlit, migration vers le
# seul site, étape 3 : ses 11 appels et ses 2 découpes sortent des deux listes), les assemblages (les efforts par boulon du
# rapport : les 12 PLUS sollicités, annoncés « 12 plus sollicités sur n » ; P8), le plancher (les 12 éléments les plus
# sollicités, une sélection DITE : P10), la note A3 (un avertissement de mise en page, jamais posé). (P8, 19/12/2026 : le
# segment d'un refus des assemblages et le critère du dessin des soudures ne se coupent plus ; P10, 19/12/2026 : le pied
# et la légende du plan des fondations de grue, les messages et l'avis du SAF non plus.)
DECOUPES = {
    # (28/12/2026, étape 3, second temps : la découpe du rapport détaillé des doubles cornières — « 12 plus sollicités
    #  sur n » — est partie avec lui ; le fichier ne porte plus que le peintre des scènes, qui ne coupe rien)
    "acier/garde_corps/note.py": 0,         # (P9, étape 4, reliquat 42 : 3 → 0 — le message replié, le critère et les montants
                                            #  entiers ; D14)
    "acier/note_a3/mise_en_page.py": 1,
    "plancher/charges/note.py": 1,          # (P10, étape 4 : la grue et le SAF replient ou disent ce qu'ils retirent ;
}                                           #  le plancher, sélection DITE — « + N éléments non montrés » —, justifié tel quel)
SEUIL_CARACTERES = 10
_NOM_DESSIN = ("note", "dessin", "schema", "croquis", "rapport", "scene", "vue")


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


def _fait_une_note(arbre, chemin):
    """Le fichier fait-il une note ou un dessin : il importe ``ndc_pdf`` ou ``acier.note_a3``, ou son nom le dit ?"""
    if any(m in os.path.basename(chemin) for m in _NOM_DESSIN):
        return True
    for n in ast.walk(arbre):
        if isinstance(n, ast.ImportFrom) and ((n.module or "").startswith(("ndc_pdf", "acier.note_a3"))
                                              or (n.level and chemin.startswith("ndc_pdf/"))):
            return True
        if isinstance(n, ast.Import) and any(a.name.startswith(("ndc_pdf", "acier.note_a3")) for a in n.names):
            return True
    return False


def decoupes_source(source, chemin=""):
    """Les DÉCOUPES à borne constante d'un source Python qui fait une note ou un dessin : ``x[:N]`` (N ≥ 10 constant) et
    ``….envelopper(…)[:N]``, ``….wrap(…)[:N]`` (des lignes jetées). [(ligne, texte)]."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", SyntaxWarning)
        arbre = ast.parse(source)
    if not _fait_une_note(arbre, chemin):
        return []
    out = []
    for n in ast.walk(arbre):
        if not (isinstance(n, ast.Subscript) and isinstance(n.slice, ast.Slice) and n.slice.step is None):
            continue
        lo, up = n.slice.lower, n.slice.upper
        if not (isinstance(up, ast.Constant) and isinstance(up.value, int) and not isinstance(up.value, bool)):
            continue
        if lo is not None and not (isinstance(lo, ast.Constant) and lo.value == 0):
            continue
        v = n.value
        repli = isinstance(v, ast.Call) and getattr(v.func, "attr", getattr(v.func, "id", None)) in ("envelopper", "wrap",
                                                                                                     "lignes_texte")
        if up.value >= SEUIL_CARACTERES or repli:
            out.append((n.lineno, ast.unparse(n)[:80]))
    return out


def releve(lecteur=None):
    """{fichier: appels} de tout le dépôt (hors des dossiers qui ne font pas les notes) — ou, ``lecteur`` donné
    (``decoupes_source``), ce qu'il compte."""
    out = {}
    for d, ds, fs in os.walk(RACINE):
        ds[:] = sorted(x for x in ds if x not in HORS and not x.startswith(".cache"))
        for f in sorted(fs):
            if not f.endswith(".py"):
                continue
            chemin = os.path.relpath(os.path.join(d, f), RACINE).replace(os.sep, "/")
            with open(os.path.join(d, f), encoding="utf-8") as fh:
                n = appels_source(fh.read(), chemin) if lecteur is None else len(lecteur(fh.read(), chemin))
            if n:
                out[chemin] = n
    return out


def _liste(source, nom):
    for n in ast.parse(source).body:
        if isinstance(n, ast.Assign) and any(isinstance(t, ast.Name) and t.id == nom for t in n.targets):
            return ast.literal_eval(n.value)
    return None


# un appel qui CHANGE DE FICHIER n'est pas un appel de plus : {son fichier: celui d'où il vient} — les versions d'avant se
# lisent avec le nom d'aujourd'hui (30/12/2026 : le cartouche des notes est écrit dans le gabarit du kit)
DEMENAGES = {"ndc_pdf/gabarit.py": "acier/note_a3/cartouche.py"}


def au_plus_bas(nom):
    """La liste ``nom`` (``APPELS``, ``DECOUPES``) ramenée, fichier par fichier, au PLUS BAS qu'elle a atteint dans les
    versions de ce fichier versées depuis sa création (git ; un fichier absent d'une version y compte 0, à partir de la
    première version qui porte la liste) ; None : pas encore versée."""
    sys.path.insert(0, os.path.join(RACINE, "tests"))
    from outils_gardes import registre as RGG
    vs = RGG.versions(ICI)
    if not vs:
        return None
    bas = None
    for t in vs:
        try:
            x = _liste(t, nom)
        except (SyntaxError, ValueError):
            continue
        if x is None:
            continue
        x = {**x, **{neuf: x[vieux] for neuf, vieux in DEMENAGES.items() if vieux in x and neuf not in x}}
        bas = dict(x) if bas is None else {f: min(n, x.get(f, 0)) for f, n in bas.items()}
    return bas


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
orig = au_plus_bas("APPELS")
if orig is None:
    print("        (la liste n'est pas encore versée : le contrôle « elle ne grandit pas » attend son commit)")
else:
    grandi = sorted((f_, n_, orig.get(f_, 0)) for f_, n_ in APPELS.items() if n_ > orig.get(f_, 0))
    chk(f"la liste n'a pas grandi au-dessus du plus bas versé (git : {sum(orig.values())} appels dans {len(orig)} fichiers)",
        not grandi, grandi)

# ------------------------------------------------------------------ LES DÉCOUPES (constat de relecture du 18/12/2026)
ESSAIS_D = [
    ("from ndc_pdf.kit import Doc\ncases = [('CHARGES', l1, C.ligne_charges()[:70], 0.26)]", "plancher/charges/note.py", 1),
    ("from ndc_pdf import riche as RI\nl = RI.envelopper(t, f, 5, ms, w)[:3]", "acier/corniere/note.py", 1),
    ("from ndc_pdf.kit import Doc\nh = sha(t)[:3]\nm = d.wrap(t, f, 8, w)", "x/note.py", 0),
    ("x = t[:70]", "beton/maturite/meteo.py", 0),                       # (un fichier qui ne fait ni note ni dessin)
    ("from ndc_pdf.kit import Doc\nx = t[2:70]", "x/note.py", 0),
]
faux_d = [(src, att, len(decoupes_source(src, ch))) for src, ch, att in ESSAIS_D if len(decoupes_source(src, ch)) != att]
chk(f"le lecteur des découpes : {len(ESSAIS_D)} sources d'essai, chacune lue comme attendu (un texte coupé à 70 "
    "caractères, des lignes d'un repli jetées ; ni une découpe courte d'un nom, ni un fichier qui ne fait pas de note)",
    not faux_d, faux_d)
D = releve(decoupes_source)
print(f"        {sum(D.values())} découpes à borne constante dans {len(D)} fichiers qui font une note ou un dessin")
for f_, n_ in sorted(D.items()):
    print(f"          {n_:3d}  {f_}")
nouvelles_d = sorted((f_, n_, DECOUPES.get(f_, 0)) for f_, n_ in D.items() if n_ > DECOUPES.get(f_, 0))
chk(f"aucune découpe nouvelle d'un texte composé ({sum(D.values())} découpes, {sum(DECOUPES.values())} à la liste) — un "
    "libellé court et complet, ou un repli, jamais une découpe", not nouvelles_d,
    [(f_, n_, r_, [x[1] for x in decoupes_source(open(os.path.join(RACINE, f_), encoding="utf-8").read(), f_)])
     for f_, n_, r_ in nouvelles_d])
retirees_d = sorted((f_, D.get(f_, 0), n_) for f_, n_ in DECOUPES.items() if D.get(f_, 0) < n_)
chk("chaque découpe de la liste existe encore (une découpe retirée la fait rétrécir, dans le même commit)", not retirees_d,
    retirees_d)
orig_d = au_plus_bas("DECOUPES")
if orig_d is None:
    print("        (la liste des découpes n'est pas encore versée : le contrôle « elle ne grandit pas » attend son commit)")
else:
    grandi_d = sorted((f_, n_, orig_d.get(f_, 0)) for f_, n_ in DECOUPES.items() if n_ > orig_d.get(f_, 0))
    chk(f"la liste des découpes n'a pas grandi au-dessus du plus bas versé (git : {sum(orig_d.values())} découpes)",
        not grandi_d, grandi_d)

# ------------------------------------------------------------------ mutation : un appel nouveau rougit
SOURCE_MUTEE = "from ndc_pdf.kit import Doc\n\ndef titre(d, t):\n    return d.fit(t, 'Carlito', 8, 120)\n"
R_m = dict(R)
R_m["api_web/note_mutee.py"] = appels_source(SOURCE_MUTEE, "api_web/note_mutee.py")
nouveaux_m = [(f_, n_) for f_, n_ in R_m.items() if n_ > APPELS.get(f_, 0)]
chk(f"mutation — un fichier qui tronque un titre par d.fit : le cliquet rougit ({nouveaux_m[:2]})",
    ("api_web/note_mutee.py", 1) in nouveaux_m, nouveaux_m)
# la découpe de la case « CHARGES » remise : le cliquet des découpes rougit
_src_pl = open(os.path.join(RACINE, "plancher/charges/note.py"), encoding="utf-8").read()
_mute_pl = _src_pl.replace("C.charges_courtes(lambda t: string_width(t, S.f_b, 6.2) <= w * 0.26 - 12)", "C.lignes_charges()[0][:70]")
D_m = dict(D, **{"plancher/charges/note.py": len(decoupes_source(_mute_pl, "plancher/charges/note.py"))})
chk(f"mutation — « lignes_charges()[0][:70] » remis dans la case CHARGES du plancher : le cliquet des découpes rougit "
    f"({D_m['plancher/charges/note.py']} > {DECOUPES['plancher/charges/note.py']})", _mute_pl != _src_pl
    and D_m["plancher/charges/note.py"] > DECOUPES["plancher/charges/note.py"], D_m["plancher/charges/note.py"])
# une liste qui retombe au-dessus de son plus bas : le contrôle de l'histoire rougit (une liste versée puis remontée)
_hist = [{"a.py": 3, "b.py": 2}, {"a.py": 2, "b.py": 2}, {"a.py": 3, "b.py": 2}]
_bas = None
for _x in _hist:
    _bas = dict(_x) if _bas is None else {f_: min(n_, _x.get(f_, 0)) for f_, n_ in _bas.items()}
chk("mutation — une entrée retirée puis remise (3 → 2 → 3) : au-dessus du plus bas versé, le contrôle rougit",
    {f_: n_ for f_, n_ in _hist[-1].items() if n_ > _bas.get(f_, 0)} == {"a.py": 3}, _bas)

print(f"\nRÉSULTAT : {len(OK)} OK, {len(KO)} échec(s)")
for nom, info in KO:
    print("  ÉCHEC :", nom, "|", str(info)[:600])
sys.exit(1 if KO else 0)
