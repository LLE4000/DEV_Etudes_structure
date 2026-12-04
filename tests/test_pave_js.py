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
   externe ; touches de 50 px, 40 px dans une fenêtre de 560 px de haut ou moins.
5. Les MUTATIONS : chaque contrôle principal sait rougir (le « −0 » permis, la seconde virgule acceptée, « ± » posé
   au curseur, « . » non lu, un écouteur sans signal).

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
chk("pave.css : touches de 50 px de haut (≥ 48), 40 px dans une fenêtre de 560 px de haut ou moins",
    re.search(r"\.pave \{[^}]*--pave-touche: 50px;", CSS_CODE) is not None and _compact is not None
    and re.search(r"\.pave \{[^}]*--pave-touche: 40px;", _compact.group(1)) is not None, "")
chk("pave.css : chaque touche a sa case (seize zones), et « OK » prend celle de « Suivant › » quand il est caché",
    all(re.search(r"\.pave-%s \{ grid-area: %s; \}" % (z, z), CSS_CODE) for z in
        ["c%d" % i for i in range(10)] + ["eff", "sig", "vir", "ann", "sui", "ok"])
    and '"c1 c2 c3 ok"' in CSS_CODE and '"sig c0 vir ok"' in CSS_CODE, "")

# ------------------------------------------------------------------ 5. les mutations : chaque contrôle sait rougir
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

print(f"\nRÉSULTAT : {len(OK)} OK, {len(KO)} échec(s)")
for nom, info in KO:
    print("   -", nom, "|", str(info)[:200])
sys.exit(1 if KO else 0)
