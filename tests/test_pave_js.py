# -*- coding: utf-8 -*-
"""Le PAVÉ NUMÉRIQUE du site (``site/web/js/pave.js``, ``site/web/css/pave.css``) : la saisie des nombres au doigt,
partagée par les Soudures et la Section quelconque. Ses fonctions PURES (``taper``, ``finir``) sont jouées par node ;
le reste (le DOM, les gestes, les tailles) se mesure dans un vrai navigateur, hors de cette suite.

1. Les touches : chiffres (insérés au curseur, remplaçant la sélection, jamais devant le signe), virgule unique,
   « . » lu « , », « ± » qui change le signe du nombre où que soit le curseur (au début, au milieu, sur un champ vide),
   « ⌫ » jusqu'au vide ; le texte écrit par le moteur (milliers en espace fine, « − » typographique) est relu.
2. « −0 » n'est jamais affiché : toutes les suites de six touches, depuis cinq textes, sont explorées ; chaque texte
   rendu est dans sa forme (« - » en tête au plus, une virgule au plus, sans zéro de tête) ; « finir » ne rend jamais
   un zéro négatif ni une virgule finale.
3. Le module n'a aucun effet à l'import (un « document » piégé n'est jamais lu) ; ses seize touches sont celles du
   cahier ; il ne convertit jamais le texte en nombre (le moteur Python lit le texte) ; chaque écouteur porte le signal
   du montage, l'observateur de taille se déconnecte, aucun setInterval.
4. La feuille css/pave.css : les jetons de la charte (aucune couleur écrite en dur), le thème sombre, aucune ressource
   externe ; touches de 50 px, 40 px dans une fenêtre de 560 px de haut ou moins ; au doigt (pointer: coarse), jamais
   moins de 44 px ; --pave-touche PUBLIQUE, documentée en tête, que la feuille lit sans jamais la poser.
5. Le BANC : pave.js tel quel dans un faux document (propagation capture et bulle, focus, feuilles, observateur de
   taille), sans navigateur. Un écran qui monte le pavé à son « focusin » n'en monte qu'UN (le focus vient après le
   retour de monterPave) ; ce focus différé ne vole pas le champ attaché entre-temps. Une touche ne joue qu'au clic d'un
   appui commencé sur elle, par le même pointeur ; le clic de compatibilité (sans appui) n'écrit rien ; le clavier
   (detail 0) joue. La hauteur annoncée est la hauteur VUE (getBoundingClientRect, au pixel supérieur), observée sur la
   boîte entière.
6. Les MUTATIONS : chaque contrôle principal sait rougir (le « −0 » permis, la seconde virgule acceptée, « ± » posé
   au curseur, « . » non lu, un écouteur sans signal ; puis l'ancien code de chaque correctif du 04/12 : le focus
   donné pendant le montage, offsetHeight et la boîte de contenu, le clic joué sans son appui, le plancher du doigt
   retiré ; et le clavier refusé, l'identifiant du pointeur ignoré, l'appui éternel, le focus différé sans garde).

    python3 tests/test_pave_js.py
"""
import json
import os
import re
import subprocess
import sys
import tempfile

RACINE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
WEB = os.path.join(RACINE, "site", "web")
PAVE_JS = os.path.join(WEB, "js", "pave.js")
PAVE_CSS = os.path.join(WEB, "css", "pave.css")

OK, KO = [], []


def chk(nom, cond, info=""):
    (OK if cond else KO).append((nom, info))
    print(("OK   " if cond else "KO   ") + nom + ("" if cond else f"  | {str(info)[:240]}"))


# ------------------------------------------------------------------ le scénario, joué par node
# (un « document » et une « window » piégés : le module ne doit rien en lire à l'import)
SCENARIO = r"""
const piege = (nom) => new Proxy({}, { get(_, p) { throw new Error(nom + "." + String(p) + " lu à l'import"); } });
globalThis.document = piege("document");
globalThis.window = piege("window");
let m, importe = "ok";
try { m = await import(process.argv[1]); } catch (e) { importe = String(e && e.message || e); }
delete globalThis.document;
delete globalThis.window;
if (!m) { console.log(JSON.stringify({ importe })); process.exit(0); }
const T = (t, k, c, f) => m.taper(t, k, c, f);
const suite = (t, ks, c) => {
  let r = { texte: t, curseur: c ?? t.length, fin: c ?? t.length };
  const vus = [];
  for (const k of ks) { r = m.taper(r.texte, k, r.curseur, r.fin); vus.push(r.texte); }
  return { r, vus };
};
// l'exploration : toutes les suites de six touches, depuis cinq textes, le curseur en fin
const ALPHABET = ["0", "5", ",", "±", "⌫"];
const DEPARTS = ["", "0", "-", "5", "-0,5"];
const FORME = /^-?(?:(?:0|[1-9]\d*)(?:,\d*)?)?$/;
const vus = new Set(), hors = [], negatifs = [], curseurs = [], finis = [];
function explorer(r, n) {
  vus.add(r.texte);
  if (r.texte === "-0" || r.texte.includes("−")) negatifs.push(r.texte);
  if (!FORME.test(r.texte)) hors.push(r.texte);
  if (r.curseur < 0 || r.fin > r.texte.length || r.curseur > r.fin) curseurs.push(r);
  const f = m.finir(r.texte);
  if (/^-0(,0*)?$/.test(f) || f.endsWith(",") || f === "-") finis.push([r.texte, f]);
  if (n === 0) return;
  for (const k of ALPHABET) explorer(m.taper(r.texte, k, r.curseur, r.fin), n - 1);
}
for (const d of DEPARTS) explorer({ texte: d, curseur: d.length, fin: d.length }, 6);
// « ± » deux fois rend le texte (sauf « 0 » : son signe l'attend, « - », puis plus rien)
const involution = [...vus].filter((t) => t !== "0" && T(T(t, "±").texte, "±").texte !== t);
console.log(JSON.stringify({
  importe,
  exports: Object.keys(m).sort(),
  touches: m.TOUCHES.map((d) => [d.touche, d.nom || "", d.zone]),
  chiffres: suite("", ["1", "2", "3"]),
  milieu: T("13", "2", 1),
  remplace: T("150", "7", 0, 3),
  devantSigne: T("-5", "3", 0),
  virgule: suite("", ["1", "2", ",", "5", ","]),
  virguleAvant: T("12,5", ",", 1),
  virguleSelection: T("12,5", ",", 1, 4),
  point: T("12", "."),
  pointTexte: T("12.5", "3"),
  virguleTete: T("", ","),
  virguleDevant: T("5", ",", 0),
  zeros: [T("0", "5"), T("0", "0"), T("-0,5", "1", 1)],
  signeDebut: T("12,5", "±", 0),
  signeMilieu: T("12,5", "±", 2),
  signeFin: T("12,5", "±"),
  signeVide: T("", "±"),
  signeRetour: T("-12,5", "±", 3),
  signeSeul: T("-", "±"),
  signeZero: T("0", "±"),
  signeSelection: [T("150", "±", 0, 3), T("-150", "7", 1, 4)],
  signePremier: suite("", ["±", "3", "2", ",", "5"]).vus,
  effacer: suite("-12,5", ["⌫", "⌫", "⌫", "⌫", "⌫", "⌫"]),
  effacerZero: suite("-0,5", ["⌫", "⌫", "⌫", "⌫"]).vus,
  effacerSelection: T("12345", "⌫", 1, 3),
  effacerDebut: T("12", "⌫", 0),
  moteur: [T("1 100", "5"), T("−32,5", "±"), T("1 100,5", ",")],
  inconnue: [T("12", "x"), T("12", "ok"), T("12", "suivant"), T("12", "annuler")],
  bornes: [T("12", "3", 99), T("12", "3", -5), T("1234", "⌫", 3, 1)],
  finir: ["12,", "-0,", "-0,00", "-", "", "-12,50", "0", "1 100,5", "−5", ","].map(m.finir),
  exploration: { etats: vus.size, hors: hors.slice(0, 5), negatifs: negatifs.slice(0, 5), curseurs: curseurs.slice(0, 3),
                 finis: finis.slice(0, 5), involution: involution.slice(0, 5) },
}));
"""


def jouer(chemin):
    """Le scénario joué par node sur le module ``chemin`` (le vrai, ou un mutant) ; le JSON rendu (ou l'erreur)."""
    try:
        s = subprocess.run(["node", "--input-type=module", "-e", SCENARIO, "file://" + chemin],
                           capture_output=True, text=True, timeout=120)
        return json.loads(s.stdout.strip().split("\n")[-1])
    except Exception as e:  # noqa: BLE001
        return {"erreur": str(e)}


def r(texte, curseur, fin=None):
    return {"texte": texte, "curseur": curseur, "fin": curseur if fin is None else fin}


def juger(res):
    """Chaque contrôle des fonctions pures : nom → (vrai, ce qui a été vu)."""
    g = res.get
    ex = g("exploration") or {}
    return {
        "chiffres": (g("chiffres", {}).get("vus") == ["1", "12", "123"] and g("milieu") == r("123", 2)
                     and g("remplace") == r("7", 1) and g("devantSigne") == r("-35", 2),
                     [g("chiffres"), g("milieu"), g("remplace"), g("devantSigne")]),
        "virgule": (g("virgule", {}).get("vus") == ["1", "12", "12,", "12,5", "12,5"] and g("virguleAvant") == r("12,5", 1)
                    and g("virguleSelection") == r("1,", 2), [g("virgule"), g("virguleAvant"), g("virguleSelection")]),
        "point": (g("point") == r("12,", 3) and g("pointTexte") == r("12,53", 5), [g("point"), g("pointTexte")]),
        "zéro devant la virgule": (g("virguleTete") == r("0,", 2) and g("virguleDevant") == r("0,5", 2),
                                   [g("virguleTete"), g("virguleDevant")]),
        "zéros de tête": (g("zeros") == [r("5", 1), r("0", 1), r("-10,5", 2)], g("zeros")),
        "± au début, au milieu, à la fin": (g("signeDebut") == r("-12,5", 1) and g("signeMilieu") == r("-12,5", 3)
                                            and g("signeFin") == r("-12,5", 5) and g("signeRetour") == r("12,5", 2),
                                            [g("signeDebut"), g("signeMilieu"), g("signeFin"), g("signeRetour")]),
        "± sur vide": (g("signeVide") == r("-", 1) and g("signeSeul") == r("", 0) and g("signeZero") == r("-", 1)
                       and g("signePremier") == ["-", "-3", "-32", "-32,", "-32,5"],
                       [g("signeVide"), g("signeSeul"), g("signeZero"), g("signePremier")]),
        "± sur une sélection": (g("signeSelection") == [r("-150", 1, 4), r("-7", 2)], g("signeSelection")),
        "⌫ jusqu'au vide": (g("effacer", {}).get("vus") == ["-12,", "-12", "-1", "-", "", ""]
                            and g("effacerZero") == ["-0,", "-", "", ""] and g("effacerSelection") == r("145", 1)
                            and g("effacerDebut") == r("12", 0), [g("effacer"), g("effacerZero"), g("effacerSelection")]),
        "texte du moteur": (g("moteur") == [r("11005", 5), r("32,5", 4), r("1 100,5", 7)], g("moteur")),
        "autres touches": (g("inconnue") == [r("12", 2)] * 4 and g("bornes") == [r("123", 3), r("312", 1), r("14", 1)],
                           [g("inconnue"), g("bornes")]),
        "finir": (g("finir") == ["12", "0", "0,00", "", "", "-12,50", "0", "1100,5", "-5", "0"], g("finir")),
        "jamais −0": (ex.get("etats", 0) > 50 and not ex.get("negatifs") and not ex.get("finis"), ex),
        "forme": (ex.get("etats", 0) > 50 and not ex.get("hors") and not ex.get("curseurs"), ex),
        "± deux fois": (ex.get("etats", 0) > 50 and not ex.get("involution"), ex),
    }


# ------------------------------------------------------------------ 1 et 2. le vrai module
RES = jouer(PAVE_JS)
chk("le module s'importe sans rien lire du document ni de la fenêtre (aucun effet à l'import)", RES.get("importe") == "ok", RES.get("importe"))
JUGE = juger(RES)
LIBELLES = {
    "chiffres": "chiffres : insérés au curseur (« 13 » → « 123 »), la sélection remplacée (« 150 » → « 7 »), jamais devant le signe (« -5 » → « -35 »)",
    "virgule": "virgule unique : « 1 2 , 5 , » → « 12,5 » ; une seconde virgule ne fait rien, même avant la première ; une sélection qui la porte la remplace",
    "point": "« . » se lit « , » (touche et texte : « 12.5 » → « 12,53 »)",
    "zéro devant la virgule": "une virgule sans chiffre devant en reçoit un : « , » → « 0, » ; « 5 » curseur au début → « 0,5 »",
    "zéros de tête": "les zéros de tête tombent : « 0 » puis « 5 » → « 5 » ; « 0 0 » → « 0 »",
    "± au début, au milieu, à la fin": "« ± » change le signe du nombre où que soit le curseur (au début, au milieu, à la fin), le curseur suit",
    "± sur vide": "« ± » sur un champ vide : « - » (le signe attend son chiffre), « ± 3 2 , 5 » → « -32,5 » ; « ± » sur « 0 » : « - », jamais « -0 »",
    "± sur une sélection": "« ± » sur « 150 » tout sélectionné : « -150 », la sélection garde ses chiffres ; « 7 » → « -7 »",
    "⌫ jusqu'au vide": "« ⌫ » jusqu'au vide : « -12,5 » → … → « - » → « » ; « -0,5 » saute « -0 » ; une sélection s'efface ; au début, rien",
    "texte du moteur": "le texte écrit par le moteur se relit : « 1 100 » (espace fine) + 5 → « 11005 », « −32,5 » ± → « 32,5 » ; une touche sans effet rend le texte tel quel",
    "autres touches": "les touches « Suivant », « OK », « Annuler » (et toute autre) ne changent pas le texte ; un curseur hors du texte est borné",
    "finir": "finir : « 12, » → « 12 », « -0, » → « 0 », « -0,00 » → « 0,00 », « - » → « », milliers et « − » relus",
    "jamais −0": "« −0 » n'est jamais affiché : aucune des suites de six touches (« 0 », « 5 », « , », « ± », « ⌫ ») depuis cinq textes ne le rend, et finir ne rend jamais un zéro négatif",
    "forme": "chaque texte rendu est dans sa forme (« - » en tête au plus, une virgule au plus, un chiffre devant elle, sans zéro de tête), le curseur dans le texte",
    "± deux fois": "« ± » deux fois rend le texte (sauf « 0 » : « - » puis « »)",
}
for cle, libelle in LIBELLES.items():
    ok, info = JUGE[cle]
    chk(libelle, ok, info)
print(f"     (exploration : {(RES.get('exploration') or {}).get('etats')} textes distincts)")

# ------------------------------------------------------------------ 3. les touches, et le module lu
ATTENDUES = [str(i) for i in range(10)] + [",", "±", "⌫", "suivant", "annuler", "ok"]
touches = RES.get("touches") or []
chk("seize touches, celles du cahier : 0 à 9, « , », « ± », « ⌫ », « suivant », « annuler », « ok »",
    sorted(t[0] for t in touches) == sorted(ATTENDUES) and len(touches) == 16, touches)
noms = {t[0]: t[1] for t in touches}
chk("chaque touche qui n'est pas un chiffre a son nom en français (aria-label)",
    noms.get(",") == "Virgule" and noms.get("±") == "Changer le signe" and noms.get("⌫") == "Effacer" and noms.get("suivant") == "Suivant"
    and noms.get("annuler") == "Annuler" and noms.get("ok") == "OK", noms)
chk("le module exporte monterPave, taper, finir et TOUCHES, rien d'autre", RES.get("exports") == ["TOUCHES", "finir", "monterPave", "taper"],
    RES.get("exports"))

SOURCE_JS = open(PAVE_JS, encoding="utf-8").read()


def code_seul(src):
    """Le code sans ses commentaires « // … » ni « /* … */ » (une adresse « https:// » reste)."""
    src = re.sub(r"/\*.*?\*/", "", src, flags=re.S)
    return "\n".join(re.sub(r"(^|\s)//.*$", r"\1", ligne) for ligne in src.split("\n"))


def appels(src, motif):
    """Les appels « motif(…) » de ``src``, chacun avec ses arguments (parenthèses appariées, chaînes simples sautées)."""
    out = []
    for m in re.finditer(motif, src):
        i, prof, chaine = m.end(), 1, None
        while i < len(src) and prof:
            c = src[i]
            if chaine:
                if c == "\\":
                    i += 1
                elif c == chaine:
                    chaine = None
            elif c in "\"'`":
                chaine = c
            elif c == "(":
                prof += 1
            elif c == ")":
                prof -= 1
            i += 1
        out.append(src[m.start():i])
    return out


def juger_source(src):
    """Les règles du code de pave.js : nom → (vrai, ce qui fâche)."""
    s = code_seul(src)
    ecouteurs = appels(s, r"[\w$.\[\]\"()]+\.addEventListener\s*\(")
    # (seule exception : la fin du chargement de la feuille, écoutée UNE fois sur le lien — partagée par tous les montages)
    feuille = [a for a in ecouteurs if re.match(r'l\.addEventListener\("(load|error)", .*\{ once: true \}\)$', a, re.S)]
    sans_signal = [a[:80] for a in ecouteurs if a not in feuille and not a.startswith("signal.addEventListener") and not re.search(r"\bsignal\b", a)]
    obs = re.findall(r"const (\w+) = new ResizeObserver", s)
    return {
        "signal": (len(ecouteurs) >= 8 and len(feuille) == 2 and not sans_signal, (len(ecouteurs), len(feuille), sans_signal)),
        "observateur": (len(obs) == 1 and re.search(r'signal\.addEventListener\("abort", \(\) => %s\.disconnect\(\)' % obs[0], s) is not None, obs),
        "minuteries": (not re.search(r"\bsetInterval\s*\(", s), "setInterval"),
        "nombres": (not re.search(r"\bparseFloat\s*\(|\bparseInt\s*\(|\bNumber\s*\(|\bMath\.(round|floor|ceil|trunc)\s*\(\s*(c|t|texte)\b", s),
                    re.findall(r"\bparseFloat\s*\(|\bparseInt\s*\(|\bNumber\s*\(", s)),
        "csp": (not re.search(r"\son[a-z]+\s*=|<script|\beval\s*\(|new Function", s), re.findall(r"\son[a-z]+\s*=|<script|\beval\s*\(|new Function", s)),
        "navigation": (not re.search(r"\bhistory\s*\.|\blocation\b|document\s*\.\s*title|performance\s*\.\s*mark", s), "history/location/title/mark"),
    }


SOURCE = juger_source(SOURCE_JS)
chk("pave.js : chaque écouteur porte le signal du montage (ou celui du champ attaché) ; seule la fin du chargement de la feuille "
    "s'écoute une fois, sur son lien", *SOURCE["signal"])
chk("pave.js : l'observateur de taille se déconnecte à l'abandon du signal", *SOURCE["observateur"])
chk("pave.js : aucun setInterval (« ⌫ » tenu : des setTimeout en chaîne, arrêtés au lâcher et à la fermeture)", *SOURCE["minuteries"])
chk("pave.js ne convertit jamais le texte en nombre (ni parseFloat, ni parseInt, ni Number) : le moteur lit le texte", *SOURCE["nombres"])
chk("pave.js : rien que la politique du site refuserait (aucun « on…= », aucun script, ni eval ni new Function)", *SOURCE["csp"])
chk("pave.js ne touche ni à l'historique, ni à l'adresse, ni au titre, ni à la sonde (js/app.js et js/sonde.js en sont les portes)",
    *SOURCE["navigation"])
chk("pave.js pose sa feuille à côté de lui (../css/pave.css, d'après import.meta.url), et elle existe",
    'new URL("../css/pave.css", import.meta.url)' in SOURCE_JS and os.path.isfile(PAVE_CSS), "")
chk("pave.js écrit l'API en tête : monterPave, attacher, detacher, fermer, element, taper, finir, « pave:taille », --pave-hauteur",
    all(x in SOURCE_JS.split("export const TOUCHES")[0] for x in ("monterPave(conteneur, { champ, surSuivant, surValider, surAnnuler, suivant })",
        "attacher(champ)", "detacher()", "fermer()", "element", "taper(texte, touche, curseur, fin)", "finir(texte)", "pave:taille", "--pave-hauteur",
        'inputmode="none"')), "")

# ------------------------------------------------------------------ 4. la feuille
CSS = open(PAVE_CSS, encoding="utf-8").read()
CSS_CODE = re.sub(r"/\*.*?\*/", "", CSS, flags=re.S)
couleurs = re.findall(r"#[0-9a-fA-F]{3,8}\b|\b(?:rgba?|hsla?)\s*\(", CSS_CODE)
chk("pave.css : aucune couleur écrite en dur — les jetons de css/charte.css", not couleurs, couleurs)
chk("pave.css : aucune ressource externe (ni url(), ni @import, ni @font-face)", not re.search(r"url\s*\(|@import|@font-face", CSS_CODE), "")
chk("pave.css : le thème sombre a ses règles ([data-theme=\"dark\"], comme la charte)", CSS_CODE.count('[data-theme="dark"]') >= 3, "")
_compact = re.search(r"@media \(max-height: 560px\) \{(.*)", CSS_CODE, re.S)
chk("pave.css : touches de 50 px de haut (≥ 48), 40 px dans une fenêtre de 560 px de haut ou moins (le défaut de --pave-touche)",
    re.search(r"\.pave \{[^}]*--pave-touche-defaut: 50px;", CSS_CODE) is not None and _compact is not None
    and re.search(r"\.pave \{[^}]*--pave-touche-defaut: 40px;", _compact.group(1)) is not None, "")


def juger_css(css):
    """Les règles de la hauteur des touches : nom → (vrai, ce qui a été vu)."""
    code = re.sub(r"/\*.*?\*/", "", css, flags=re.S)
    tete = css.split("*/")[0]
    rangees = re.findall(r"grid-template-rows: ([^;]+);", code)
    return {
        "publique": ("--pave-touche " in tete and "PUBLIQUE" in tete and "sur .pave" in tete and "pointer: coarse" in tete and "44 px" in tete, tete[:200]),
        "lue": (not re.search(r"--pave-touche\s*:", code)
                and "--pave-rangee: var(--pave-touche, var(--pave-touche-defaut));" in code
                and len(rangees) >= 2 and all(re.fullmatch(r"repeat\([24], var\(--pave-rangee\)\)", x) for x in rangees), rangees),
        "doigt": (re.search(r"@media \(pointer: coarse\) \{\s*\.pave-grille \{ --pave-rangee: max\(44px, var\(--pave-touche, "
                            r"var\(--pave-touche-defaut\)\)\); \}\s*\}", code) is not None, "@media (pointer: coarse)"),
    }


CSS_JUGE = juger_css(CSS)
chk("pave.css : --pave-touche est PUBLIQUE et documentée en tête (l'écran la pose sur .pave ou un ancêtre ; 44 px au moins au doigt)",
    *CSS_JUGE["publique"])
chk("pave.css ne pose jamais --pave-touche : il la lit (var(--pave-touche, défaut)), et chaque grid-template-rows lit la rangée qui en dépend",
    *CSS_JUGE["lue"])
chk("pave.css : au doigt (pointer: coarse), une touche n'a jamais moins de 44 px — max(44px, --pave-touche), même en fenêtre basse",
    *CSS_JUGE["doigt"])
chk("pave.css : chaque touche a sa case (seize zones), et « OK » prend celle de « Suivant › » quand il est caché",
    all(re.search(r"\.pave-%s \{ grid-area: %s; \}" % (z, z), CSS_CODE) for z in
        ["c%d" % i for i in range(10)] + ["eff", "sig", "vir", "ann", "sui", "ok"])
    and '"c1 c2 c3 ok"' in CSS_CODE and '"sig c0 vir ok"' in CSS_CODE, "")

# ------------------------------------------------------------------ 5. le BANC : pave.js dans un faux document
# Ce que le pavé fait du DOM, sans navigateur : des éléments (attributs, dataset, style, innerHTML des seize touches),
# la propagation (capture, cible, bulle ; signal et once), le focus (focusin, focusout), les feuilles de <head> (chargées
# au tour suivant), l'observateur de taille (déclenché à la main), une horloge à la main. Le navigateur, lui, est joué
# hors dépôt (le harnais du pavé, six formats).
BANC = r"""
const st0 = setTimeout;
const tour = () => new Promise((ok) => st0(ok, 5));
let horloge = 1000;
performance.now = () => horloge;
const kebab = (k) => "data-" + String(k).replace(/[A-Z]/g, (c) => "-" + c.toLowerCase());
let actif = null;
class Ev {
  constructor(type, o = {}) { Object.assign(this, { bubbles: false, detail: 0 }, o); this.type = type; this.defaultPrevented = false; this.arrete = false; this.isTrusted = false; }
  preventDefault() { this.defaultPrevented = true; }
  stopPropagation() { this.arrete = true; }
}
globalThis.Event = Ev;
globalThis.CustomEvent = class extends Ev {};
globalThis.KeyboardEvent = class extends Ev {};
// un sélecteur simple : balise, .classe, [attr], [attr="v"], [attr~="v"] ; une liste à virgules
function correspond(n, s) {
  const m = /^([a-z]*)((?:\.[\w-]+)*)((?:\[[^\]]+\])*)$/i.exec(s);
  if (!m) throw new Error("sélecteur inconnu du banc : " + s);
  if (m[1] && n.tagName !== m[1].toUpperCase()) return false;
  for (const c of m[2].match(/\.[\w-]+/g) || []) if (!n.className.split(/\s+/).includes(c.slice(1))) return false;
  for (const a of m[3].matchAll(/\[([\w-]+)(?:(~?=)"([^"]*)")?\]/g)) {
    const v = n.getAttribute(a[1]);
    if (v === null || (a[2] === "=" && v !== a[3]) || (a[2] === "~=" && !v.split(/\s+/).includes(a[3]))) return false;
  }
  return true;
}
class N {
  constructor(tag, attrs = {}) {
    this.tagName = tag.toUpperCase(); this.a = new Map(); this.enfants = []; this.parent = null; this.ec = [];
    this.hidden = false; this.disabled = false; this.readOnly = false; this.vu = 0; this.offset = 0; this.poses = 0;
    this.selectionStart = null; this.selectionEnd = null;
    for (const [k, v] of Object.entries(attrs)) this.a.set(k, String(v));
    this.value = this.defaultValue = attrs.value ?? "";
    const st = new Map();
    this.style = { get display() { return st.get("display") || ""; }, set display(v) { st.set("display", v); },
      setProperty: (k, v) => st.set(k, v), removeProperty: (k) => st.delete(k), getPropertyValue: (k) => st.get(k) || "" };
    this.dataset = new Proxy({}, { get: (_, k) => this.a.get(kebab(k)), set: (_, k, v) => { this.a.set(kebab(k), String(v)); return true; },
      deleteProperty: (_, k) => { this.a.delete(kebab(k)); return true; } });
  }
  setAttribute(n, v) { if (n === "inputmode") this.poses += 1; this.a.set(n, String(v)); }
  getAttribute(n) { return this.a.has(n) ? this.a.get(n) : null; }
  removeAttribute(n) { this.a.delete(n); }
  get className() { return this.a.get("class") || ""; }
  set className(v) { this.a.set("class", String(v)); }
  append(...xs) { for (const x of xs) { if (x.parent) x.remove(); x.parent = this; this.enfants.push(x); } }
  remove() { if (this.parent) { this.parent.enfants = this.parent.enfants.filter((x) => x !== this); this.parent = null; } }
  contains(x) { for (let n = x; n; n = n.parent) if (n === this) return true; return false; }
  get isConnected() { let n = this; while (n.parent) n = n.parent; return n === DOC; }
  matches(sel) { return sel.split(",").some((s) => correspond(this, s.trim())); }
  closest(sel) { for (let n = this; n && n !== DOC; n = n.parent) if (n.matches(sel)) return n; return null; }
  querySelectorAll(sel) { const out = []; const voir = (n) => { for (const e of n.enfants) { if (e.matches(sel)) out.push(e); voir(e); } }; voir(this); return out; }
  querySelector(sel) { return this.querySelectorAll(sel)[0] || null; }
  set innerHTML(html) {
    this.enfants = [];
    const pile = [this];
    for (const t of html.matchAll(/<(\/?)([a-zA-Z]+)([^>]*?)(\/?)>/g)) {
      if (t[1]) { pile.pop(); continue; }
      const e = new N(t[2]);
      for (const a of t[3].matchAll(/([\w:-]+)="([^"]*)"/g)) e.a.set(a[1], a[2]);
      pile[pile.length - 1].append(e);
      if (!t[4]) pile.push(e);
    }
  }
  addEventListener(type, f, o = {}) {
    const opts = typeof o === "boolean" ? { capture: o } : o || {};
    if (opts.signal && opts.signal.aborted) return;
    const e = { type, f, capture: !!opts.capture, once: !!opts.once };
    this.ec.push(e);
    if (opts.signal) opts.signal.addEventListener("abort", () => { this.ec = this.ec.filter((x) => x !== e); }, { once: true });
  }
  dispatchEvent(ev) {
    ev.target = this;
    const chemin = [];
    for (let n = this; n; n = n.parent) chemin.push(n);
    const appeler = (n, phase) => {
      for (const e of n.ec.slice()) {
        if (e.type !== ev.type || ev.arrete || (phase === "capture" && !e.capture) || (phase === "bulle" && e.capture)) continue;
        if (e.once) n.ec = n.ec.filter((x) => x !== e);
        e.f.call(n, ev);
      }
    };
    for (let i = chemin.length - 1; i > 0; i--) appeler(chemin[i], "capture");
    appeler(this, "cible");
    if (ev.bubbles) for (let i = 1; i < chemin.length; i++) appeler(chemin[i], "bulle");
    return !ev.defaultPrevented;
  }
  focus() {
    if (actif === this) return;
    const avant = actif;
    actif = this;
    if (avant) avant.dispatchEvent(new Ev("focusout", { bubbles: true }));
    this.dispatchEvent(new Ev("focusin", { bubbles: true }));
  }
  blur() { if (actif === this) { actif = null; this.dispatchEvent(new Ev("focusout", { bubbles: true })); } }
  getBoundingClientRect() { return { top: 0, left: 0, right: 0, width: 0, height: this.vu, bottom: this.vu }; }
  get offsetHeight() { return this.offset; }
  setSelectionRange(a, b) { this.selectionStart = a; this.selectionEnd = b; }
}
const DOC = new N("#document"), HTML = new N("html"), HEAD = new N("head"), BODY = new N("body");
DOC.append(HTML);
HTML.append(HEAD, BODY);
function lien() {
  const l = new N("link");
  l.sheet = null;
  const reflet = (nom, poser) => Object.defineProperty(l, nom, { get: () => l.getAttribute(nom) || "", set: (v) => { l.setAttribute(nom, v); if (poser) poser(); } });
  reflet("rel");
  reflet("media");
  reflet("href", () => st0(() => { l.sheet = { disabled: false }; l.dispatchEvent(new Ev("load")); }, 0));
  return l;
}
globalThis.document = { documentElement: HTML, head: HEAD, body: BODY, get activeElement() { return actif || BODY; },
  createElement: (t) => (t === "link" ? lien() : new N(t)), querySelectorAll: (s) => DOC.querySelectorAll(s), querySelector: (s) => DOC.querySelector(s) };
const observateurs = [];
globalThis.ResizeObserver = class { constructor(f) { this.f = f; this.cibles = []; observateurs.push(this); } observe(el, o) { this.cibles.push({ el, o: o || null }); } disconnect() { this.cibles = []; } };
const m = await import(process.argv[1]);
const R = {};
const feuilleDe = (...xs) => { const f = new N("section"); BODY.append(f); f.append(...xs); return f; };

// 1. le double montage : l'écran monte le pavé à son « focusin » s'il n'en a pas (les Soudures, sans leur drapeau)
{
  const champ = new N("input", { inputmode: "decimal", value: "150" }), zone = new N("div"), f = feuilleDe(champ, zone);
  let pave = null, montages = 0;
  const monter = () => { montages += 1; return m.monterPave(zone, { champ: () => champ }); };
  f.addEventListener("focusin", (ev) => { if (ev.target === champ && !pave) pave = monter(); });
  pave = monter();
  const retour = { actif: actif === champ, mode: champ.getAttribute("inputmode") };
  await tour();
  R.focus = { montages, paves: zone.enfants.filter((x) => x.className === "pave").length, poses: champ.poses, retour,
              actif: actif === champ, mode: champ.getAttribute("inputmode") };
  pave.fermer(); champ.blur(); f.remove();
}
// 1 bis. le focus différé ne vole pas le champ que l'écran a attaché entre-temps ; un pavé fermé aussitôt ne focalise rien
{
  const a = new N("input", { inputmode: "decimal" }), b = new N("input", { inputmode: "decimal" }), zone = new N("div"), f = feuilleDe(a, b, zone);
  const p = m.monterPave(zone, { champ: () => a });
  p.attacher(b);
  await tour();
  const vole = { actif: actif === b ? "b" : actif === a ? "a" : null, modes: [a.getAttribute("inputmode"), b.getAttribute("inputmode")] };
  p.fermer(); b.blur();
  const q = m.monterPave(zone, { champ: () => a });
  q.fermer();
  await tour();
  R.focusDiffere = { vole, ferme: { actif: actif === a, mode: a.getAttribute("inputmode") } };
  f.remove();
}
// 3. le clic fantôme : une touche ne joue qu'au clic d'un appui commencé sur elle, par le même pointeur
{
  const champ = new N("input", { inputmode: "decimal" }), zone = new N("div"), f = feuilleDe(champ, zone);
  const p = m.monterPave(zone, { champ: () => champ });
  await tour();
  const k = (t) => p.element.querySelector(`[data-touche="${t}"]`);
  const ev = (b, type, o) => b.dispatchEvent(new Ev(type, { bubbles: true, button: 0, ...o }));
  const toucher = (b, id) => { ev(b, "pointerdown", { pointerId: id }); horloge += 40; ev(b, "pointerup", { pointerId: id }); horloge += 10; };
  const vus = [];
  const lire = () => vus.push(champ.value);
  toucher(k("8"), 3); ev(k("8"), "click", { pointerId: 3, detail: 1 }); lire();         // un vrai toucher : « 8 »
  ev(k("5"), "click", { pointerId: 4, detail: 1 }); lire();                             // le clic de compatibilité, sans appui : rien
  toucher(k("7"), 5); ev(k("9"), "click", { pointerId: 5, detail: 1 }); lire();         // appui sur « 7 », clic sur « 9 » : rien
  ev(k("2"), "click", { pointerId: -1, detail: 0 }); lire();                            // Entrée sur « 2 » focalisée : « 82 »
  toucher(k("4"), 6); ev(k("4"), "click", { detail: 1 }); lire();                       // un clic sans identifiant, juste après son appui
  ev(k("4"), "click", { pointerId: 6, detail: 1 }); lire();                             // le même appui ne joue pas deux fois
  ev(k("6"), "click", { detail: 1 }); lire();                                           // un clic sans identifiant ni appui : rien
  ev(k("1"), "pointerdown", { pointerId: 7 }); ev(k("2"), "pointerdown", { pointerId: 8 });  // deux doigts, chacun sa touche
  ev(k("1"), "pointerup", { pointerId: 7 }); ev(k("1"), "click", { pointerId: 7, detail: 1 });
  ev(k("2"), "pointerup", { pointerId: 8 }); ev(k("2"), "click", { pointerId: 8, detail: 1 }); lire();
  ev(k("3"), "pointerdown", { pointerId: 9 }); ev(k("3"), "pointercancel", { pointerId: 9 }); ev(k("3"), "click", { pointerId: 9, detail: 1 }); lire();
  toucher(k("5"), 10); horloge += 1500; ev(k("5"), "click", { detail: 1 }); lire();     // un appui lâché il y a 1,5 s n'attend plus son clic
  R.clic = vus;
  // le mousedown de compatibilité du même toucher tombe aussi sur la touche : empêché (il ne prend pas le focus au champ)
  R.mousedown = !k("8").dispatchEvent(new Ev("mousedown", { bubbles: true, button: 0, detail: 1 }));
  p.fermer(); champ.blur(); f.remove();
}
// 2. la hauteur VUE : getBoundingClientRect au pixel supérieur, observée sur la boîte entière
{
  const zone = new N("div"), f = feuilleDe(zone);
  const tailles = [];
  zone.addEventListener("pave:taille", (e) => tailles.push(e.detail.hauteur));
  const p = m.monterPave(zone, {});
  const o = observateurs[observateurs.length - 1];
  await tour();
  const boite = o.cibles.length && o.cibles[0].o ? o.cibles[0].o.box : null;
  p.element.vu = 226.4; p.element.offset = 226;     // la boîte vue (bordures, marges internes) ; offsetHeight l'arrondit
  o.f([{ target: p.element }]);
  const v1 = HTML.style.getPropertyValue("--pave-hauteur");
  p.element.vu = 218; p.element.offset = 218;
  o.f([{ target: p.element }]);
  const v2 = HTML.style.getPropertyValue("--pave-hauteur");
  p.fermer();
  R.hauteur = { boite, v1, v2, tailles, fin: HTML.style.getPropertyValue("--pave-hauteur") };
  f.remove();
}
console.log(JSON.stringify(R));
"""


def jouer_banc(chemin):
    """Le banc joué par node sur le module ``chemin`` (le vrai, ou un mutant) ; le JSON rendu (ou l'erreur)."""
    s = None
    try:
        s = subprocess.run(["node", "--input-type=module", "-e", BANC, "file://" + chemin], capture_output=True, text=True, timeout=120)
        return json.loads(s.stdout.strip().split("\n")[-1])
    except Exception as e:  # noqa: BLE001
        return {"erreur": f"{e} | {(s.stderr if s else '')[-400:]}"}


def juger_banc(res):
    """Chaque contrôle du banc : nom → (vrai, ce qui a été vu)."""
    f, d, h = res.get("focus") or {}, res.get("focusDiffere") or {}, res.get("hauteur") or {}
    return {
        "double montage": (f.get("montages") == 1 and f.get("paves") == 1 and f.get("poses") == 1 and f.get("actif") is True
                           and f.get("mode") == "none" and f.get("retour") == {"actif": False, "mode": "none"}, res.get("erreur") or f),
        "focus différé": (d.get("vole") == {"actif": "b", "modes": ["decimal", "none"]} and d.get("ferme") == {"actif": False, "mode": "decimal"},
                          res.get("erreur") or d),
        "clic fantôme": (res.get("clic") == ["8", "8", "8", "82", "824", "824", "824", "82412", "82412", "82412"], res.get("erreur") or res.get("clic")),
        "mousedown": (res.get("mousedown") is True, res.get("erreur") or res.get("mousedown")),
        "hauteur vue": (h.get("boite") == "border-box" and h.get("v1") == "227px" and h.get("v2") == "218px" and h.get("tailles") == [227, 218, 0]
                        and h.get("fin") == "", res.get("erreur") or h),
    }


BANC_RES = jouer_banc(PAVE_JS)
BANC_JUGE = juger_banc(BANC_RES)
LIBELLES_BANC = {
    "double montage": "banc · un écran qui monte le pavé à son « focusin » (les Soudures sans drapeau) n'en monte qu'UN : au retour de monterPave le "
                      "champ est attaché (inputmode none) mais pas focalisé ; le focus vient ensuite (une microtâche), le pavé ne se rattache pas",
    "focus différé": "banc · ce focus différé ne vole pas le champ que l'écran a attaché entre-temps (attacher(b)) ; un pavé fermé aussitôt ne focalise rien",
    "clic fantôme": "banc · une touche ne joue qu'au clic d'un appui commencé sur elle, par le même pointeur : le clic sans appui (compatibilité), "
                    "l'appui sur « 7 » cliqué sur « 9 », l'appui annulé, l'appui vieux de 1,5 s n'écrivent rien ; le clavier (detail 0), deux doigts, "
                    "un moteur au clic sans identifiant (juste après son appui) écrivent",
    "mousedown": "banc · le mousedown de compatibilité de ce toucher, tombé sur une touche, est empêché : il ne prend pas le focus au champ",
    "hauteur vue": "banc · la hauteur annoncée est la hauteur VUE (getBoundingClientRect 226,4 → 227 px, pas offsetHeight 226), observée sur la boîte "
                   "entière (border-box) ; « pave:taille » 227, 218 puis 0 ; --pave-hauteur retirée à la fermeture",
}
for cle, libelle in LIBELLES_BANC.items():
    chk(libelle, *BANC_JUGE[cle])

# ------------------------------------------------------------------ 6. les mutations : chaque contrôle sait rougir
MUTATIONS = [
    ("le « −0 » permis", "jamais −0", '  if (t === "-0") { t = "-"; x = Math.min(x, 1); y = Math.min(y, 1); }\n', ""),
    ("la seconde virgule acceptée", "virgule", '    if ((t.slice(0, x) + t.slice(y)).includes(",")) return rien;\n', ""),
    ("« ± » posé au curseur", "± au début, au milieu, à la fin", '    else { t = "-" + t; x += 1; y += 1; }',
     '    else { t = t.slice(0, x) + "-" + t.slice(x); x += 1; y += 1; }'),
    ("« . » non lu", "point", 'const k = touche === "." ? "," : String(touche);', "const k = String(touche);"),
    ("les zéros de tête gardés", "zéros de tête", '  while (t[s0] === "0" && t[s0 + 1] >= "0" && t[s0 + 1] <= "9") {', "  while (false) {"),
]
with tempfile.TemporaryDirectory() as d:
    for nom, cible, avant, apres in MUTATIONS:
        if SOURCE_JS.count(avant) != 1:
            chk(f"mutation « {nom} » : le texte à muter est dans pave.js, une fois", False, avant)
            continue
        f = os.path.join(d, "pave.js")
        with open(f, "w", encoding="utf-8") as h:
            h.write(SOURCE_JS.replace(avant, apres))
        chk(f"mutation « {nom} » : le contrôle « {cible} » rougit", not juger(jouer(f))[cible][0], cible)
_mutant = SOURCE_JS.replace('  el.addEventListener("pointerup", relacher, { signal });', '  el.addEventListener("pointerup", relacher);')
chk("mutation « un écouteur sans signal » : le contrôle des écouteurs rougit", _mutant != SOURCE_JS and not juger_source(_mutant)["signal"][0], "")

# les correctifs du 04/12 : l'ANCIEN code remis (le contrôle du correctif rougit), puis ce qui garde chacun
FOCUS_DIFFERE = ("  if (o.champ) {\n    const c = o.champ();\n    attacherChamp(c, false);\n"
                 "    queueMicrotask(() => { if (!signal.aborted && c && c === attache && c.isConnected) donnerFocus(c); });\n  }\n")
MUTATIONS_BANC = [
    ("correctif 1 : le focus donné PENDANT le montage (l'ancien code)", "double montage", FOCUS_DIFFERE, "  if (o.champ) attacherChamp(o.champ(), true);\n"),
    ("correctif 2 : la hauteur lue par offsetHeight (l'ancien code)", "hauteur vue", "annoncer(hauteurVue())", "annoncer(el.offsetHeight)"),
    ("correctif 2 : l'observateur sur la seule boîte de contenu (l'ancien code)", "hauteur vue", 'taille.observe(el, { box: "border-box" });',
     "taille.observe(el);"),
    ("correctif 3 : le clic joué sans son appui (l'ancien code)", "clic fantôme",
     "    if (ev.detail !== 0 && !appuiDuClic(ev, b)) return;   // un clic de pointeur sans son appui sur cette touche\n", ""),
    ("le clic sans pointeur (le clavier) refusé", "clic fantôme", "if (ev.detail !== 0 && !appuiDuClic(ev, b)) return;",
     "if (!appuiDuClic(ev, b)) return;"),
    ("l'identifiant du pointeur ignoré (le dernier appui seul)", "clic fantôme", "    let id = ev.pointerId;\n", "    let id;\n"),
    ("l'appui qui attend son clic sans limite", "clic fantôme", " || performance.now() - d.lache > CLIC_APRES_MS", ""),
    ("le mousedown de compatibilité laissé faire", "mousedown", '  el.addEventListener("mousedown", (ev) => ev.preventDefault(), { signal });\n', ""),
    ("le focus différé sans garde (il volerait le champ attaché entre-temps)", "focus différé", "c && c === attache && c.isConnected", "c && c.isConnected"),
]
with tempfile.TemporaryDirectory() as d:
    for nom, cible, avant, apres in MUTATIONS_BANC:
        if SOURCE_JS.count(avant) != 1:
            chk(f"mutation « {nom} » : le texte à muter est dans pave.js, une fois", False, avant)
            continue
        f = os.path.join(d, "pave.js")
        with open(f, "w", encoding="utf-8") as h:
            h.write(SOURCE_JS.replace(avant, apres))
        rendu = juger_banc(jouer_banc(f))
        chk(f"mutation « {nom} » : le contrôle « {cible} » du banc rougit", not rendu[cible][0], rendu[cible][1])
_COARSE = "@media (pointer: coarse) {\n  .pave-grille { --pave-rangee: max(44px, var(--pave-touche, var(--pave-touche-defaut))); }\n}\n"
chk("mutation « correctif 4 : le plancher de 44 px au doigt retiré (l'ancien code) » : le contrôle du doigt rougit",
    CSS.count(_COARSE) == 1 and not juger_css(CSS.replace(_COARSE, ""))["doigt"][0], "")
chk("mutation « --pave-touche posée par la feuille (l'ancien code : 50 px sur .pave) » : le contrôle « lue » rougit",
    not juger_css(CSS.replace("--pave-touche-defaut: 50px;", "--pave-touche: 50px;"))["lue"][0], "")

print(f"\nRÉSULTAT : {len(OK)} OK, {len(KO)} échec(s)")
for nom, info in KO:
    print("   -", nom, "|", str(info)[:200])
sys.exit(1 if KO else 0)
