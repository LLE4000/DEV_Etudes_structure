# -*- coding: utf-8 -*-
"""LA LIGNE DE CALCUL ET LES AVERTISSEMENTS DE L'ÉCRAN, à la source (lot DH, étape 5, E1 — le défaut « une valeur coupée de
son “ = ” en fin de ligne », à l'écran ; le bloc « lignes » du harnais, site/web/verifier_lignes.js, lui, lit les boîtes).

1. UN COMPOSITEUR. « symbole = formule = valeurs = résultat » s'écrit par ``commun.ligne_fx``, et par lui seul : aucun autre
   fichier de l'écran n'écrit un « = » de cette ligne (``class="eq"``) ni sa boîte (``class="fx"``), sauf deux lignes NOMMÉES
   qui n'ont pas de « = » (SANS_EGAL).
2. CHAQUE LIGNE DE CHAQUE MODULE (la note neuve et des cas de référence, relus par le routeur du site) : chaque « = » ouvre son
   morceau (``.eg``) ; aucun morceau ne finit par « = » ni par une relation — quelle que soit la largeur, une ligne de suite
   commence par « = ».
3. LA FEUILLE DE STYLE ne coupe ni un mot ni un nombre : ``overflow-wrap`` et ``word-break`` sont une liste FERMÉE (COUPENT) — un
   nom tapé (une note, un repère), une adresse, un nom de fichier.
4. UN AVERTISSEMENT À PLUSIEURS POINTS EST UNE LISTE (``commun.points``) : mêmes mots, un point par ligne, ce que des points
   voisins répètent dit une fois ; aucun message, aucun verdict ne porte quatre points d'un seul tenant. La note de la grue
   garde son texte : la même source (``fondation_grue._a_regarder``), une phrase.
5. MUTATIONS : le balisage d'avant (« = » seul dans sa boîte), un « = » écrit à la main, ``overflow-wrap: anywhere`` remis, la
   liste recollée en une phrase, la répétition gardée — chacune rougit.

    /usr/bin/python3.12 tests/test_ligne_calcul.py            # moins d'une minute
"""
import glob
import html
import json
import os
import re
import sys
from html.parser import HTMLParser

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
RACINE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, RACINE)
os.chdir(RACINE)
from api_web import commun as C  # noqa: E402
from api_web import fondation_grue as FG  # noqa: E402
from api_web import routeur  # noqa: E402
from beton.fondation_grue import moteur as MO  # noqa: E402
from ndc_pdf import coupures as CP  # noqa: E402

OK, KO = [], []


def chk(nom, cond, info=""):
    (OK if cond else KO).append((nom, info))
    print(("OK   " if cond else "KO   ") + nom + ("" if cond else f"  | {str(info)[:900]}"))


def lire(rel):
    with open(os.path.join(RACINE, rel), encoding="utf-8") as fh:
        return fh.read()


# ---------------------------------------------------------------- un fragment de l'écran, en arbre
SEULS = {"br", "hr", "img", "input", "path", "line", "rect", "circle", "use", "col", "ellipse", "polygon", "polyline"}


class Arbre(HTMLParser):
    """(balise, classes, enfants) ; un texte est un enfant ``str``."""

    def __init__(self, frag):
        super().__init__(convert_charrefs=True)
        self.racine = ("racine", (), [])
        self.pile = [self.racine]
        self.feed(frag)

    def handle_starttag(self, tag, attrs):
        n = (tag, tuple((dict(attrs).get("class") or "").split()), [])
        self.pile[-1][2].append(n)
        if tag not in SEULS:
            self.pile.append(n)

    def handle_startendtag(self, tag, attrs):
        self.pile[-1][2].append((tag, tuple((dict(attrs).get("class") or "").split()), []))

    def handle_endtag(self, tag):
        for i in range(len(self.pile) - 1, 0, -1):
            if self.pile[i][0] == tag:
                del self.pile[i:]
                return

    def handle_data(self, d):
        self.pile[-1][2].append(d)


def texte(n):
    return n if isinstance(n, str) else "".join(texte(x) for x in n[2])


def dire(n):
    return " ".join(re.split(r"[ \t\r\n]+", texte(n))).strip(" ")


def tous(n, cond):
    if isinstance(n, str):
        return
    if cond(n):
        yield n
    for x in n[2]:
        yield from tous(x, cond)


# ---------------------------------------------------------------- 1. un compositeur
# Les deux lignes de la classe « fx » qui n'ont aucun « = » : la liste des combinaisons du choix de profilé (une grille : le nom,
# la vérification qui gouverne, le taux) et la phrase d'une poutre sans longueur (la boîte ne porte qu'elle)
SANS_EGAL = {("profil_resultat.py", '<div class="fx pf-comb">'), ("poutre.py", '<div class="fx"><span>Aucune section n\\\'a de longueur')}


def ecrivains(sources):
    """[(fichier, ligne, ce qui est écrit)] : ce qui écrit une ligne de calcul ailleurs que dans ``commun.ligne_fx``."""
    out = []
    for f, src in sources.items():
        if f == "commun.py":
            i = src.index("def ligne_fx(")
            src = src[:i] + src[src.index("\ndef ", i):]
        for k, li in enumerate(src.splitlines(), 1):
            for m in re.finditer(r'class=\\?["\'](?:[\w ]* )?(?:eq|fx)(?: [\w -]*)?\\?["\']|\bligne_fx\s*=', li):
                if not any(f == g and li[max(0, m.start() - 5):].startswith(quoi) for g, quoi in SANS_EGAL):
                    out.append((f, k, li.strip()[:120]))
    return out


print("=== 1 · Un seul compositeur de la ligne de calcul")
SOURCES = {os.path.basename(f): lire(f) for f in glob.glob("api_web/*.py")}
SOURCES.update({os.path.basename(f): lire(f) for f in glob.glob("site/web/js/*.js")})
e_ = ecrivains(SOURCES)
chk("« = » et la boîte d'une ligne de calcul ne s'écrivent que dans commun.ligne_fx (api_web/, site/web/js/), sauf les deux lignes "
    "nommées, sans « = »", not e_ and all(any(q in SOURCES[g] for q in [quoi]) for g, quoi in SANS_EGAL), e_)
chk("les six fenêtres qui l'écrivaient à la main l'appellent (grue, choix de profilé, SAF)",
    all("C.ligne_fx(" in SOURCES[f] for f in ("fondation_grue.py", "profil_resultat.py", "saf_resultat.py")) and "ligne_fx(" in SOURCES["commun.py"])


# ---------------------------------------------------------------- 2. chaque ligne de chaque module
RELATIONS = set(CP.RELATIONS) | {"="}


def fautes_fx(frag):
    """Les fautes des lignes de calcul d'un fragment, et leur nombre : (fautes, lignes, « = » lus)."""
    fautes, n, egaux = [], 0, 0
    for fx in tous(Arbre(frag).racine, lambda x: "fx" in x[1]):
        morceaux = [x for x in fx[2] if not isinstance(x, str) or x.strip()]
        dit = dire(fx)
        if "pf-comb" in fx[1]:
            continue
        n += 1
        for x in morceaux:
            if isinstance(x, str) or "eq" in x[1]:
                fautes.append(("un « = » (ou un texte) seul dans sa boîte : le pliage peut le laisser en fin de ligne", dit[:90]))
        for k, x in enumerate(m for m in morceaux if not isinstance(m, str)):
            t = dire(x)
            if t.split(" ")[-1] in RELATIONS:
                fautes.append(("un morceau finit par « = » ou une relation", dit[:90]))
            if "eg" in x[1]:
                egaux += 1
                if not t.startswith("= ") or not k:
                    fautes.append(("un morceau « .eg » qui ne commence pas par « = »", dit[:90]))
    return fautes, n, egaux


def etats_de(cle, combien=3):
    """La note neuve (None), puis les états de quelques cas de référence, répartis sur la liste."""
    f = os.path.join("tests", "reference_refonte", f"{cle}.json")
    cas = [c["photo"]["etat"] for c in json.loads(lire(f))["cas"] if isinstance((c.get("photo") or {}).get("etat"), dict)]
    pas = max(1, len(cas) // combien)
    return [None] + cas[pas - 1::pas][:combien]


def repondre(cle, etat):
    if etat is None:
        etat = json.loads(routeur.traiter(json.dumps({"module": cle, "action": "nouveau"})))["etat"]
    return json.loads(routeur.traiter(json.dumps({"module": cle, "action": "calculer", "etat": etat})))


print("\n=== 2 · Chaque ligne de calcul de chaque module")
CLES = sorted(os.path.basename(f)[:-5] for f in glob.glob("tests/reference_refonte/*.json"))
LUS, REPONSES = {}, {}
for cle in CLES:
    f_, n_, eg_ = [], 0, 0
    for i, et in enumerate(etats_de(cle)):
        r = repondre(cle, et)
        if not r.get("ok", True):
            continue
        REPONSES[(cle, i)] = r
        a, b, c = fautes_fx((r.get("volets") or "") + (r.get("resultat") or ""))
        f_ += a
        n_, eg_ = n_ + b, eg_ + c
    LUS[cle] = (len(f_), n_, eg_, f_[:2])
sans = sorted(k for k, x in LUS.items() if not x[1])
chk(f"{sum(x[1] for x in LUS.values())} lignes de calcul de {len(CLES) - len(sans)} modules, {sum(x[2] for x in LUS.values())} « = » : chacun ouvre "
    "son morceau, aucun morceau ne finit par « = » ni par une relation", not any(x[0] for x in LUS.values()), {k: x for k, x in LUS.items() if x[0]})
print("       lignes par module :", " · ".join(f"{k} {x[1]}" for k, x in LUS.items()))
chk("un seul module n'a pas de ligne de calcul, le prix des grues (il n'en écrit pas) : un module qui perdrait les siennes se verrait", sans == ["prix_grues"], sans)


# ---------------------------------------------------------------- 3. la feuille de style ne coupe pas
# Ce qui PEUT se couper n'importe où : un texte que l'utilisateur a tapé ou qui n'est pas une phrase
COUPENT = {("bureau.css", ".feed > div"): "un nom de note ou de chantier, tapé",
           ("armatures.css", ".arm-entete .gov > b"): "le nom d'un repère, tapé",
           ("bibliotheque-autres.css", ".fo-t .fo-url"): "une adresse",
           ("prix_grues.css", ".pg-fic"): "un nom de fichier",
           ("assemblages.css", ".flyout.calcul .vtab td.fo"): "une formule en symboles, sans espace : l'observateur la coupe après un « · »"}


def regles_qui_coupent(feuilles):
    """{(fichier, sélecteur)} des règles qui posent ``overflow-wrap`` ou ``word-break`` autrement que « normal »."""
    out = set()
    for f, css in feuilles.items():
        css = re.sub(r"/\*.*?\*/", " ", css, flags=re.S)
        for m in re.finditer(r"([^{}]+)\{([^{}]*)\}", css):
            if re.search(r"(?:overflow-wrap|word-break|word-wrap|line-break|hyphens)\s*:\s*(?!normal|manual|keep-all)", m.group(2)):
                out.add((f, " ".join(m.group(1).split())))
    return out


print("\n=== 3 · La feuille de style ne coupe ni un mot ni un nombre")
FEUILLES = {os.path.basename(f): lire(f) for f in glob.glob("site/web/css/*.css") + glob.glob("site/web/css/modules/*.css")}
# (la ligne des tableaux au téléphone garde la sienne tant que la répartition de leurs colonnes — « .vtab td.tx » — n'est pas là)
if ".vtab td.tx" not in FEUILLES["charte.css"]:
    COUPENT[("charte.css", ".vtab td.nm, .vtab td.n, .vtab td.v, .vtab th.n")] = "les tableaux au téléphone (part « boîtes »)"
# (un nom tapé d'un SEUL mot, là où l'écran le redit : les deux règles de la part « boîtes », dès qu'elles sont là. « break-word », jamais
#  « anywhere », sur ces cadres qui portent aussi des phrases : il ne joue que sur un mot plus large que sa ligne)
_site = re.sub(r"/\*.*?\*/", " ", FEUILLES["site.css"], flags=re.S)
_noms = re.search(r"([^{}]*\.et-bloc-t \.n[^{}]*)\{\s*overflow-wrap: break-word;\s*\}", _site)
if _noms:
    COUPENT[("site.css", " ".join(_noms.group(1).split()))] = "un nom tapé d'un seul mot, redit par l'écran"
if re.search(r"(?:^|\})\s*\.nt \{", _site):
    COUPENT[("site.css", ".nt")] = "un nom tapé d'un seul mot, dans une case de tableau (commun.nom_tape)"
r_ = regles_qui_coupent(FEUILLES)
chk(f"overflow-wrap, word-break : la liste fermée ({len(COUPENT)} règles), chacune encore là", r_ == set(COUPENT), {"en trop": sorted(r_ - set(COUPENT)), "disparues": sorted(set(COUPENT) - r_)})
# (le contrôle « la charte du site est la copie de sa source » est parti le 28/12/2026 avec la copie : la charte n'a plus
#  qu'un fichier, site/web/css/charte.css — tests/test_charte_ecran.py § 4)
fx_ = re.findall(r"\.fx[^{}]*\{[^{}]*\}", FEUILLES["charte.css"])
chk("la ligne de calcul se replie entre ses morceaux (.fx : flex-wrap), un morceau peut se replier dedans (.eg : min-width 0)",
    any("flex-wrap: wrap" in x for x in fx_) and any(x.startswith(".fx .eg {") and "min-width: 0" in x for x in fx_), fx_)


# ---------------------------------------------------------------- 4. un avertissement à plusieurs points est une liste
def mots_de(frag):
    return re.sub(r"\s+", " ", html.unescape(re.sub(r"<[^>]*>", " ", frag))).strip()


def attendu_liste(tete, textes):
    """Les mots attendus d'une liste : la tête, puis chaque point — ce que des voisins répètent, une fois."""
    out, avant = [f"{tete} :"], None
    for t in textes:
        q, sep, s = t.partition(" : ")
        out.append(s if sep and q == avant else t)
        avant = q if sep else None
    return " ".join(" ".join(out).split())


def longs(rep):
    """Les messages et les verdicts d'un résultat qui portent quatre points ou plus d'un seul tenant (« … ; … ; … ; … »)."""
    out = []

    def bloc(n):
        t = "".join(x if isinstance(x, str) else ("" if x[0] in ("ul", "ol", "div", "p", "table", "button") else texte(x)) for x in n[2])
        if t.count(" ; ") >= 3 and not re.fullmatch(r"[^\w]*", t):
            out.append(" ".join(t.split())[:140])
    for n in tous(Arbre(rep.get("resultat") or "").racine, lambda x: x[0] in ("div", "p", "span", "li") and {"msg", "verdict", "gov", "et-avis", "hint"} & set(x[1])):
        if "hint" in n[1] and not dire(n).startswith("Non couvert"):
            continue                       # (une phrase de méthode n'est pas un avertissement)
        bloc(n)
        for x in tous(n, lambda y: y[0] in ("div", "p", "li") and y is not n):
            bloc(x)
    return out


print("\n=== 4 · Un avertissement à plusieurs points est une liste")
P3 = ["pieu le plus chargé (pieux) : LIMITE", "contrôle de géométrie non respecté : h ≥ 3", "contrôle de géométrie non respecté : e ≥ 5", "paroi non vérifiée"]
h3 = C.points("À regarder", P3)
chk("trois sortes de points : une liste, un point par ligne, mêmes mots ; ce que deux points répètent dit UNE fois, en tête des leurs",
    mots_de(h3) == "À regarder : pieu le plus chargé (pieux) : LIMITE contrôle de géométrie non respecté : h ≥ 3 e ≥ 5 paroi non vérifiée"
    and h3.count("<li>") == 5 and h3.count("<ul") == h3.count("</ul>") == 2 and " ; " not in h3, h3)
chk("un seul point : sur la ligne de sa tête, sans liste ; aucun : rien d'autre que la tête",
    C.points("À regarder", P3[:1]) == "À regarder : pieu le plus chargé (pieux) : LIMITE", C.points("À regarder", P3[:1]))
chk("un point s'échappe (un nom tapé) et l'écrivain d'un texte du moteur écrit ses indices",
    "&lt;b&gt;" in C.points("À regarder", ["<b> : x", "y"]) and "k<sub>v</sub>" in C.points("Non couvert", ["les entailles (k_v)", "le feu"], C.symb_math))
grue = []
for c in json.loads(lire("tests/reference_refonte/fondation_grue.json"))["cas"]:
    et = (c.get("photo") or {}).get("etat")
    if not isinstance(et, dict):
        continue
    et = FG.normaliser(json.loads(json.dumps(et)))
    res = MO.verifier(et["fondations"][et.get("actif", 0)])
    # (réunion de l'étape 5 avec l'écran refait, 26/12/2026) « À regarder » ne se lit plus dans le cadre du verdict : chaque
    # point est UNE ligne d'avis sous la tête (FG._avis_a_regarder, charte E18), et plusieurs contrôles de géométrie tiennent en
    # une ligne qui les compte — leur fenêtre les nomme. Les mêmes mots, par l'écrivain de l'écran (la part « écritures » y met
    # les indices, « RB max » → « R_B,max »).
    points = FG._points_a_regarder(res)
    n_geo = sum(1 for p in points if p[1] == FG.GEOMETRIE)
    attendu, dit = [], False
    for t, sorte, _grave, _cle in points:
        if sorte == FG.GEOMETRIE and n_geo > 1:
            if not dit:
                attendu.append(f"Géométrie : {n_geo} contrôles non respectés")
                dit = True
            continue
        attendu.append(mots_de(getattr(FG, "_ecart_html", C.esc)(C.majuscule(t))))
    ecrit = [mots_de(x) for x in re.findall(r'<div class="et-avis[^"]*"[^>]*><i>.*?</i><span[^>]*>(.*?)</span></div>', FG._avis_a_regarder(res), re.S)]
    if ecrit != attendu or [p[0] for p in points] != FG._a_regarder(res):
        grue.append((c["nom"], ecrit, attendu))
    if any(" ; " in x for x in ecrit) or sum("contrôle de géométrie non respecté" in x.lower() for x in ecrit) > 1:
        grue.append((c["nom"], "des points d'un seul tenant, ou la répétition est restée"))
chk("fondations de grue, chaque cas de référence : « À regarder » dit les points du moteur, mot pour mot, UNE ligne d'avis par point, la géométrie comptée une fois",
    not grue, grue[:3])
tenants = {k: longs(r) for k, r in REPONSES.items() if longs(r)}
chk(f"aucun message, aucun verdict de {len(CLES)} modules ne porte quatre points d'un seul tenant", not tenants, tenants)
note = lire("api_web/note_fondation_grue.py")
chk("la note de la grue garde sa phrase, de la même source (fondation_grue._a_regarder) : l'écran compose une liste, la note un texte",
    'regard = FG._a_regarder(r)' in note and '"À regarder : " + " ; ".join(regard)' in note)

# ---------------------------------------------------------------- 5. mutations
print("\n=== 5 · Mutations")
AVANT = ('<div class="fx"><span class="s">M<sub>Ed</sub></span><span class="eq">=</span><span>p·L² / 8</span><span class="eq">=</span>'
         '<span class="r">40,85 kN·m</span></div>')
chk("mutation · le balisage d'avant (« = » seul dans sa boîte) est vu", len(fautes_fx(AVANT)[0]) >= 2, fautes_fx(AVANT))
chk("mutation · le « = » en FIN de morceau est vu", bool(fautes_fx('<div class="fx"><span class="s">M =</span> <span class="eg">= 3 kN·m</span></div>')[0]))
chk("mutation · un « = » écrit à la main dans une fenêtre est vu, dans un module et dans un script",
    ecrivains({"bois.py": "    h = f'<span class=\"eq\">=</span>{x}'"}) and ecrivains({"plan.js": "e.innerHTML = '<div class=\"fx\">' + t"}))
chk("mutation · overflow-wrap: anywhere remis sur une ligne de calcul est vu",
    ("charte.css", ".fx") in regles_qui_coupent({"charte.css": FEUILLES["charte.css"] + "\n.fx { overflow-wrap: anywhere; }"}))
une = "À regarder : " + " ; ".join(FG._a_regarder(MO.verifier(FG.normaliser(repondre("fondation_grue", None)["etat"])["fondations"][0])))
chk("mutation · les points de la grue recollés en une phrase, dans une ligne d'avis, sont vus", bool(longs({"resultat": C.avis(C.esc(une))})), une)
chk("mutation · la répétition gardée à chaque point est vue",
    mots_de("À regarder :" + "".join(f"<li>{x}</li>" for x in P3)) != attendu_liste("À regarder", P3))

print(f"\nRÉSULTAT : {len(OK)} OK, {len(KO)} échec(s)")
for nom, info in KO:
    print("   -", nom[:160], "|", str(info)[:300])
sys.exit(1 if KO else 0)
