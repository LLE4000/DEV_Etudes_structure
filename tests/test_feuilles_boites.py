# -*- coding: utf-8 -*-
"""Rien ne sort de sa boîte : ce que les SOURCES promettent (lot DH, étape 5, E1b ; docs/site/CHARTE_ERGONOMIE.md), sans navigateur. Le bloc
« boites » du harnais (site/web/verifier_boites.js) le MESURE à l'écran ; ici, les règles qui le rendent vrai ne se défont pas :

1. « … » (text-overflow: ellipsis, line-clamp) ne se pose que sur un nom TAPÉ par l'utilisateur : la liste fermée NOMS_TAPES, règle
   par règle — une règle nouvelle rougit, une entrée sans règle aussi. Deux SECOURS, qui ne servent à aucun format du harnais ;
2. le Python n'écourte aucun texte par « … » hors de la liste fermée COURTS (un nom tapé, une saisie citée dans son refus) ;
3. un tableau de calcul (.vtab) se replie par sa colonne de TEXTE ; ses valeurs seulement quand les textes ne suffisent plus, et jamais un
   nombre sans son unité ; aucune largeur ni aucune place n'y est figée ;
4. une unité, un symbole garde sa casse, un cadre qui défile de côté le montre : UN observateur (js/commun.js, veillerBoites), posé
   par js/app.js pour toutes les pages ;
5. un choix au libellé long se lit entier (commun.choix, data-lu) ; un texte libre long a son champ de plusieurs lignes
   (commun.texte_long) ; la place d'un champ suit sa valeur (commun._place) ;
6. le bloc du harnais est branché, hors du site publié, et sa liste de noms tapés est celle des feuilles.

    python3 tests/test_feuilles_boites.py
"""
import glob
import os
import re
import sys

RACINE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
WEB = os.path.join(RACINE, "site", "web")
sys.path.insert(0, RACINE)
from api_web import commun as C  # noqa: E402

OK, KO = [], []


def chk(nom, cond, info=""):
    (OK if cond else KO).append((nom, info))
    print(("OK   " if cond else "KO   ") + nom + ("" if cond else f"  | {str(info)[:400]}"))


def lire(*morceaux):
    with open(os.path.join(*morceaux), encoding="utf-8") as fh:
        return fh.read()


def regles(css):
    """[(sélecteur, déclarations, media ou container)] d'une feuille, commentaires retirés ; les @media et @container sont ouverts."""
    s = re.sub(r"/\*.*?\*/", "", css, flags=re.S)
    out, pile, i = [], [], 0
    for m in re.finditer(r"([^{};]*)([{};])", s):
        texte, signe = m.group(1).strip(), m.group(2)
        if signe == "{":
            pile.append((" ".join(texte.split()), m.end()))
        elif signe == "}" and pile:
            sel, debut = pile.pop()
            if not sel.startswith("@"):
                out.append((sel, s[debut:m.end() - 1], " ".join(x for x, _ in pile if x.startswith("@"))))
    return out


FEUILLES = sorted(glob.glob(os.path.join(WEB, "css", "**", "*.css"), recursive=True))
nom_de = lambda f: os.path.relpath(f, os.path.join(WEB, "css")).replace(os.sep, "/")

# ================================================================ 1. « … » : les noms tapés, et eux seuls
# (feuille, sélecteur) → ce que l'utilisateur a tapé là
NOMS_TAPES = {
    ("charte.css", ".me .who b"): "un membre", ("charte.css", ".me .who span"): "son adresse",
    ("charte.css", ".rcard .t"): "une note", ("charte.css", ".mrow .mt b"): "une note (maquettes)",
    ("charte.css", ".mrow .mt > span"): "son chantier (maquettes)", ("charte.css", ".cart b"): "le cartouche : la note, le chantier",
    ("charte.css", ".mtop .t b"): "la note",
    ("site.css", "#fil-chantier"): "le chantier", ("site.css", ".crumbs .nomnote"): "la note",
    ("site.css", ".accueil .rcard .ou"): "le chantier, le dossier", ("site.css", ".cart > div > b"): "la note, le chantier",
    ("site.css", ".field.text input"): "un nom, dans son champ",
    ("site.css", ".ni .t > .nom"): "un élément", ("site.css", ".mtop .nomnote"): "la note", ("site.css", ".mtop #fil-m"): "le chantier",
    ("etabli.css", ".et-elt-nom"): "un élément", ("etabli.css", ".et-elt-nom.lu > span"): "un élément", ("etabli.css", ".et-elt-i .nom"): "un élément",
    ("bureau.css", "a.site b"): "un projet", ("bureau.css", ".bu-cherche .bigsearch input"): "la recherche tapée",
    ("bureau.css", ".bu-top .crumbs a, .bu-top .crumbs b"): "un projet", ("bureau.css", ".bu-nn"): "un projet, un sous-projet",
    ("bureau.css", ".bu-titre, .bu-sous-nom"): "un projet, un sous-projet", ("bureau.css", ".bu-carte-h b"): "un sous-projet",
    ("bureau.css", ".bu-table .bu-n b"): "une note", ("bureau.css", ".bu-membres .who2 > div b, .bu-membres .who2 > div > span"): "un membre, son adresse",
    ("modules/age.css", ".age-fichier > span"): "un nom de fichier", ("modules/saf.css", ".sf-grue-b"): "un élément",
    ("modules/sol.css", ".sol-carte .sh2 .nm"): "un sondage",
}
# un dernier recours sur un texte du site, qui ne sert à AUCUN format du harnais (« boites » le mesure : 1 440 à 390 px)
SECOURS = {
    ("site.css", ".field.select select"): "un choix : ceux du site se lisent entiers (data-lu), un élément tapé peut finir par « … »",
    ("site.css", ".mtop .et-l2 .et-enr-txt"): "l'état de l'enregistrement, sous 390 px : jamais sous la pastille de la note",
}


def points(feuilles):
    """{(feuille, sélecteur)} des règles qui écourtent un texte par « … »."""
    return {(nom, sel) for nom, css in feuilles.items() for sel, d, _ in regles(css) if re.search(r"text-overflow:\s*ellipsis|line-clamp:\s*\d", d)}


CSS = {nom_de(f): lire(f) for f in FEUILLES}
attendus = set(NOMS_TAPES) | set(SECOURS)
lus = points(CSS)
chk(f"« … » ne se pose que sur un nom tapé : {len(NOMS_TAPES)} règles, et {len(SECOURS)} secours que le harnais prouve inutiles — aucune autre",
    not lus - attendus, sorted(lus - attendus))
chk("la liste fermée est juste : chacune de ses entrées a sa règle", not attendus - lus, sorted(attendus - lus))
_mute = dict(CSS, **{"etabli.css": CSS["etabli.css"] + "\n.et-obs .l2 .lbl { overflow: hidden; text-overflow: ellipsis; white-space: nowrap; }\n"})
chk("mutation · une étiquette du résultat écourtée de nouveau : le contrôle rougit", points(_mute) - attendus == {("etabli.css", ".et-obs .l2 .lbl")})

# ================================================================ 2. le Python n'écourte pas un texte du site (les notes ont leurs gardes)
# (fichier, ce qu'il écourte) : un nom tapé, ou une saisie que le refus cite
COURTS = {
    "api_web/commun.py": "une saisie refusée, citée dans son message", "api_web/prix_grues.py": "une saisie refusée, citée dans son message",
    "api_web/profil.py": "une saisie refusée, citée dans son message", "api_web/routeur.py": "une saisie refusée, citée dans son message",
    "api_web/saf.py": "un nom de grue tapé, dans le nom d'un fichier", "api_web/dessin_age.py": "un nom tapé, dans un dessin",
    "api_web/dessin_sol.py": "un nom tapé, dans un dessin",
}
ECOURTE = re.compile(r"""\[\s*:[^\]\n]*\](?:\.rstrip\(\))?\s*\+\s*(?:'…'|"…")""")


def ecourtes(sources):
    return {nom for nom, s in sources.items() if any(ECOURTE.search(l) and not l.lstrip().startswith("#") for l in s.splitlines())}


PY = {f"api_web/{os.path.basename(f)}": lire(f) for f in sorted(glob.glob(os.path.join(RACINE, "api_web", "*.py"))) if not os.path.basename(f).startswith("note_")}
_e = ecourtes(PY)
chk(f"le Python n'écourte par « … » que ce qui est tapé ({len(COURTS)} fichiers) : un texte du site se replie à l'écran, il ne se coupe pas",
    _e == set(COURTS), (sorted(_e - set(COURTS)), sorted(set(COURTS) - _e)))
chk("mutation · une désignation du catalogue coupée à 24 caractères : le contrôle rougit",
    "api_web/plancher.py" in ecourtes(dict(PY, **{"api_web/plancher.py": PY["api_web/plancher.py"] + '\nx = lambda s: s[:23].rstrip() + "…"\n'})))

# (une unité, un symbole garde sa casse : c'est la feuille qui met un titre en capitales, js/commun.js y garde le k ; en Python, il l'a perdu)
EN_CAPITALES = re.compile(r"entete\((?:\w+, )?[^,\n]*\.upper\(\)")
_cap = {nom for nom, s in PY.items() if EN_CAPITALES.search(s)}
chk("aucun titre de vue n'est mis en capitales par le Python (« K SELON LA LARGEUR DE FONDATION », pour k)", not _cap, sorted(_cap))
chk("mutation · le titre des vues du sol remis en capitales en Python : le contrôle rougit",
    EN_CAPITALES.search(PY["api_web/sol_resultat.py"].replace("E.entete(titre, ", "E.entete(titre.upper(), ")) is not None)

# ================================================================ 3. les tableaux de calcul
VTAB = [(sel, d, m) for sel, d, m in regles(CSS["charte.css"]) if ".vtab" in sel]


def dit(sel, prop, media=""):
    """La valeur de ``prop`` que la charte donne à ``sel`` (la dernière règle qui la nomme)."""
    v = None
    for s, d, m in VTAB:
        if sel in [x.strip() for x in s.split(",")] and m == media:
            for q in re.findall(rf"(?<![\w-]){prop}:\s*([^;]+)", d):
                v = q.strip()
    return v


chk("un tableau de calcul : un nombre et son unité d'un tenant (td.n, td.v), sa colonne de texte se replie (td.nm, td.tx)",
    dit(".vtab td.n", "white-space") == "nowrap" and dit(".vtab td.v", "white-space") == "nowrap"
    and dit(".vtab td.tx", "white-space") == "normal" and dit(".vtab td.nm", "white-space") in (None, "normal"),
    [dit(x, "white-space") for x in (".vtab td.n", ".vtab td.v", ".vtab td.tx", ".vtab td.nm")])
COMMUN, APP = lire(WEB, "js", "commun.js"), lire(WEB, "js", "app.js")
_conteneurs = {m for _s, _d, m in VTAB if m.startswith("@container")}
_etroites = [(s, m) for s, d, m in VTAB if m and re.search(r"white-space:\s*normal", d) and re.search(r"\.vtab td\.[nv]\b", s)]
chk("un tableau qui déborde encore quand ses TEXTES sont au plus étroit replie aussi ses valeurs, plutôt que de pousser le TAUX dehors "
    "(« data-serre », mesuré par js/commun.js) ; une fenêtre étroite n'y suffit pas : tant qu'un texte peut se replier, un nombre ne le fait pas",
    all(dit(x, "white-space") == "normal" for x in (".vtab[data-serre] td.n", ".vtab[data-serre] td.v")) and not _etroites
    and "t.dataset.serre" in COMMUN and len(re.findall(r"\bserrer\(c\)", COMMUN)) == 4 and len(_conteneurs) == 1
    and any(sel == ".ck-body" and "container" in d and "calcul" in d for sel, d, _ in regles(CSS["charte.css"])), (_etroites, _conteneurs))
_fige = [(s, m) for s, d, m in VTAB if re.search(r"table-layout:\s*fixed|overflow-wrap:\s*anywhere|word-break:\s*break-all|nth-child\(\d+\)[^{]*$", d) or (re.search(r"nth-child\(\d+\)", s) and re.search(r"(?<![\w-])width:\s*\d+px", d))]
chk("aucune colonne d'un tableau de calcul n'a sa largeur figée, aucun mot ne s'y coupe en deux", not _fige, _fige)
chk("au téléphone, la première colonne d'un tableau dont l'information passe sous sa ligne ne descend pas sous son titre (« VÉRIFICATION »)",
    any(s == ".vtab:has(td.inf)" and "minmax(min-content, 1fr)" in d for s, d, _m in VTAB), [(s, d) for s, d, _m in VTAB if s == ".vtab:has(td.inf)"])

# ================================================================ 4. un seul observateur, pour toutes les pages
JS ={os.path.basename(f): lire(f) for f in glob.glob(os.path.join(WEB, "js", "*.js"))}
chk("js/app.js pose l'observateur des boîtes (veillerBoites) une fois, pour toutes les pages ; aucun écran ne l'appelle à sa place",
    len(re.findall(r"\bveillerBoites\(", APP)) == 1 and not [n for n, s in JS.items() if n not in ("commun.js", "app.js") and re.search(r"\b(veillerBoites|garderCasse|garderGrec)\b", s)])
_site = regles(CSS["site.css"])
chk("css/site.css donne sa suite à « data-bords » : une bande s'estompe ; un tableau garde sa première et sa dernière colonne, bord ombré",
    any('[data-bords="d"]' in s and "mask-image" in d for s, d, _ in _site)
    and any("data-bords" in s and ":last-child" in s and "sticky !important" in d for s, d, _ in _site)
    and any("data-bords" in s and "::after" in s and "linear-gradient" in d for s, d, _ in _site)
    and any(".casse" == s and "text-transform: none" in d for s, d, _ in _site) and "dataset.bords" in COMMUN)

_estompe = re.search(r"const ESTOMPE = (\d+);", COMMUN)
chk("le choix allumé d'une bande qui défile s'y voit entier, hors du bord estompé (montrerChoisi : vues, menus, options ; la même largeur dans "
    "la feuille)", bool(_estompe) and all(f"#000 {_estompe.group(1)}px" in d or f"100% - {_estompe.group(1)}px" in d for s, d, _ in _site if s.startswith("[data-bords") and "mask-image" in d and "none" not in d)
    and JS["etabli.js"].count('montrerChoisi($("#vues"))') == 2 and JS["biblio.js"].count("montrerChoisi") == 3)

# ================================================================ 5. les champs
_long = "8 pieux — 2 poutres support sur 4 semelles de 2 pieux"
chk("un choix au libellé long s'écrit entier par-dessus son menu (data-lu) ; un choix court reste un menu simple",
    f'data-lu="{C.esc(_long)}"' in C.choix(["x"], "a", [("a", _long), ("b", "4 pieux")]) and "data-lu" not in C.choix(["x"], "b", [("a", _long), ("b", "4 pieux")]))
chk("un texte libre long a son champ de plusieurs lignes (texte_long) ; la place d'un champ suit sa valeur (--n)",
    "<textarea" in C.texte_long(["x"], "Étude géotechnique, rapport du 12 mars") and "--n:5" in C.num(["x"], 12.75, "m") and "--n" not in C.num(["x"], 12, "m"),
    (C.texte_long(["x"], "abc")[:160], C.num(["x"], 12.75, "m")[:160]))
chk("ces trois champs ont leur règle dans css/site.css",
    any("[data-lu]" in s and "::before" in s for s, _, _ in _site) and any(".field.long" in s for s, _, _ in _site) and any("var(--n" in d for _, d, _ in _site))

_partout = [(nom, s, d, m) for nom in ("charte.css", "site.css", "etabli.css") for s, d, m in regles(CSS[nom])]


def fige_la_colonne(regles_):
    """Les règles communes qui donnent à la colonne des champs d'une ligne (.row) une largeur en px : le texte d'un champ n'y tient plus."""
    return [(n, s, m) for n, s, d, m in regles_ if s == ".row" and re.search(r"grid-template-columns:[^;]*(?<![\w(])\d+px\s*(;|$)", d)]


chk("la colonne des champs s'élargit pour le texte de son champ, aux trois formats (.row, --ch) : aucune règle commune ne la fige",
    any(s == ".row" and "minmax(var(--ch), min-content)" in d and "--ch: 132px" in d for _n, s, d, m in _partout if not m)
    and len([1 for _n, s, d, m in _partout if s == ".row" and m and "--ch:" in d]) == 2 and not fige_la_colonne(_partout), fige_la_colonne(_partout))
chk("mutation · la colonne des champs figée à 118 px, comme avant : le contrôle rougit",
    fige_la_colonne(_partout + [("charte.css", ".row", " grid-template-columns: minmax(0, 1fr) 118px; ", "@media (max-width: 1360px)")]) != [])
chk("des segments ne descendent jamais sous leur mot le plus long : à côté du libellé s'ils tiennent, sinon sur leur propre ligne",
    any(s == ".row:has(> .seg.full)" and "flex-wrap: wrap" in d for _n, s, d, _m in _partout)
    and not [(n, s, d) for n, s, d, _m in _partout if s.endswith(".seg.full button") and "#donnees" in s and re.search(r"min-width:\s*(0|\d+px)", d)],
    [(n, s, d) for n, s, d, _m in _partout if s.endswith(".seg.full button") and "#donnees" in s and "min-width" in d])
chk("« Sans projet », un mot du site dans une place faite pour un nom tapé, ne se coupe pas (#fil-chantier[data-sans-projet], js/etabli.js)",
    # (réunion de l'étape 5 — la suite SUIT : la marque s'appelait « data-vide », le nom de celle des champs « vide = automatique » ; elle a le sien)
    any(s == "#fil-chantier[data-sans-projet]" and "flex: none" in d for _n, s, d, _m in _partout)
    and any(s == ".mtop #fil-m[data-sans-projet]" and "flex: 0 0 auto" in d for _n, s, d, _m in _partout) and 'toggleAttribute("data-sans-projet", !fil)' in JS["etabli.js"])
chk("un nom tapé d'un seul mot, sans espace où passer à la ligne, se coupe au bout de sa ligne : dans une case de tableau (nom_tape, .nt), et là "
    "où l'écran le redit ; un nom ordinaire sort tel quel",
    C.nom_tape("Poutre P12 <a>") == "Poutre P12 &lt;a&gt;" and C.nom_tape("POUTRE_B12_NIVEAU_PLUS_1") == '<bdi class="nt">POUTRE_B12_NIVEAU_PLUS_1</bdi>'
    and any(s == ".nt" and "overflow-wrap: anywhere" in d for s, d, _ in _site)
    and any(".et-rp b" in s and ".et-bloc-t .n" in s and "overflow-wrap: break-word" in d for s, d, _ in _site))
# (27/12/2026, réunion de l'étape 5 — le harnais a TROUVÉ, deux fois : « Décoffrag » ⏎ « e » à côté d'une pièce longue (lignes:age),
#  puis, corrigé trop fort, un nom d'un seul mot sorti du bloc « Note entière » (boites:taux). La règle qui tient les deux, ici liée :
#  le harnais la MESURE, cette suite refuse qu'elle se défasse)
_l1 = {s: d for n, s, d, m in _partout if n == "etabli.css" and not m and s in (".el.vc .l1 b", ".el.vc .l1 .prof")}


def piece_d_abord(regles_):
    """La 1ʳᵉ ligne d'un résultat (.el.vc .l1) : la pièce cède AVANT le nom — au moins un million de fois plus : au prorata d'une
    boîte flexible, la part du nom doit tomber sous le 1/64 px que le navigateur compte — sans descendre sous son mot le plus long ;
    le nom garde le droit de céder (un nom tapé d'un seul mot, plus long que la ligne)."""
    nom, piece = regles_.get(".el.vc .l1 b", ""), regles_.get(".el.vc .l1 .prof", "")
    fn, fp = (re.search(r"flex:\s*\d+\s+(\d+)\s+auto", d) for d in (nom, piece))
    return bool(fn and fp and int(fn.group(1)) >= 1 and int(fp.group(1)) >= 1_000_000 * int(fn.group(1))
                and re.search(r"min-width:\s*0\s*;", nom) and re.search(r"min-width:\s*min-content\s*;", piece))


chk("dans la 1ʳᵉ ligne d'un résultat, la pièce cède avant le nom, jamais sous son mot le plus long ; le nom garde le droit de céder",
    piece_d_abord(_l1), _l1)
chk("mutation · le nom ne cède plus (min-content, l'état du 27/12 au matin) : un nom d'un seul mot sortirait de son bloc — le contrôle rougit",
    not piece_d_abord({**_l1, ".el.vc .l1 b": _l1.get(".el.vc .l1 b", "").replace("min-width: 0;", "min-width: min-content;")}))
chk("mutation · la pièce ne cède que mille fois plus que le nom : il perd 3/64 px, « Décoffrag » ⏎ « e » (mesuré) — le contrôle rougit",
    not piece_d_abord({**_l1, ".el.vc .l1 .prof": _l1.get(".el.vc .l1 .prof", "").replace("flex: 0 10000000 auto", "flex: 0 1000 auto")}))
chk("mutation · la pièce peut descendre sous son mot le plus long (min-width: 0) : « C30/37 » se couperait — le contrôle rougit",
    not piece_d_abord({**_l1, ".el.vc .l1 .prof": _l1.get(".el.vc .l1 .prof", "").replace("min-width: min-content;", "min-width: 0;")}))
_retirer = [(n, s, d.strip()[:120]) for n in CSS for s, d, _m in regles(CSS[n]) if re.search(r"grid-template-columns:[^;]*\b24px\s*(;|$)", d)]
chk("la colonne du bouton « retirer » a sa largeur (--moins : 24 px, 44 px au doigt) : aucune grille ne la fige à 24 px",
    len([1 for _n, s, d, _m in _partout if s == ":root" and "--moins:" in d]) == 3 and not _retirer, _retirer)

# ================================================================ 6. le bloc du harnais
BOITES, VERIF = lire(WEB, "verifier_boites.js"), lire(WEB, "verifier_site.js")
chk("verifier_site.js joue le bloc « boites » (tout, ou un écran : « boites:<clé> »), et le site publié ne l'emporte pas",
    "FILTRE === 'boites' || FILTRE.startsWith('boites:')" in VERIF and "require('./verifier_boites.js').jouer(" in VERIF
    and "verifier_boites.js" in lire(WEB, ".assetsignore").split())
_sortes = re.findall(r"^  (\w+): ['\"]", BOITES[BOITES.index("const SORTES"):BOITES.index("};", BOITES.index("const SORTES"))], re.M)
chk("le bloc mesure sept sortes de défaut, chacune à son contrôle", _sortes == ["colonnes", "etiquettes", "champs", "boites", "bords", "capitales", "muets"], _sortes)
_h = re.search(r"const NOMS_TAPES = '([^']+)'", BOITES).group(1).split(", ")
_f = {s.strip() for (_n, sel) in NOMS_TAPES for s in sel.split(",")}
chk("les noms que le harnais excuse sont ceux que les feuilles écourtent (la liste fermée ci-dessus)",
    set(_h) <= _f, sorted(set(_h) - _f))
chk("il lit par lui-même : ni « data-bords » ni « casse » ni « data-lu » dans sa mesure", not re.search(r"data-bords|dataset\.bords|data-lu|\.casse\b", BOITES))

print(f"\nRÉSULTAT : {len(OK)} OK, {len(KO)} échec(s)")
sys.exit(1 if KO else 0)
