# -*- coding: utf-8 -*-
"""Les essais JAVASCRIPT du site, joués par node : ils se suffisent (ni relevé du moteur, ni construction). SORTIS de
tests/test_site_web.py le 28/11/2026, à l'identique — mêmes noms, mêmes comptes (``lancer_tests.py --comparer`` le
prouve) : un fils node rend une suite « non suivie », rejouée à CHAQUE lancement ; test_site_web (le paquet du moteur et
son relevé, la plus longue des suites) est désormais du Python pur, SUIVI, rejoué seulement quand ce qu'il lit change.
Celle-ci reste non suivie (node), et courte.

- la sonde du démarrage (js/sonde.js) : une seule porte, fermée par défaut ;
- js/plans.js : l'attente d'un plan se dit et a une fin ; un échec dit l'étape, les Mo reçus, l'appareil ; l'écran gardé
  allumé ;
- js/commun.js : un nom de fichier venu du moteur nettoyé ; le taux écrit comme la pastille du moteur ; une saisie refusée
  qui dit pourquoi ; la casse d'une unité, d'un symbole dans un titre en capitales ;
- js/bibliotheque.js : l'adresse ne porte que l'écran ouvert ;
- js/notes.js : la mémoire des notes abîmée n'est jamais écrasée en silence ;
- js/meteo.js (fetch simulé) : ce qui part vers Open-Meteo, ce qui revient, chaque panne en message ;
- verifier_site.js : les fonctions pures de la décision du passage complet (sous-filtres du démarrage, bilan, code de sortie).

    python3 tests/test_site_js.py
"""
import json
import os
import re
import subprocess
import sys

RACINE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
WEB = os.path.join(RACINE, "site", "web")
sys.path.insert(0, RACINE)
from beton.maturite import meteo as MTO  # noqa: E402  (les adresses d'Open-Meteo : la source)

OK, KO = [], []


def chk(nom, cond, info=""):
    (OK if cond else KO).append((nom, info))
    print(("OK   " if cond else "KO   ") + nom + ("" if cond else f"  | {str(info)[:240]}"))


# 1 bis. la sonde du démarrage (js/sonde.js) : une MESURE, fermée par défaut. Une seule porte — performance.mark ne
# s'écrit nulle part ailleurs dans js/ — qui ne s'ouvre que sur « sonde=1 » dans l'adresse ; fermée, elle ne marque
# rien et rend la promesse qu'on lui donne telle quelle. Joué par node ; le comportement de l'établi entier, avec et sans
# la sonde, se contrôle dans le vrai navigateur (verifier_site.js, filtre « sonde »).
JS = os.path.join(WEB, "js")
hors_porte = [f for f in sorted(os.listdir(JS)) if f.endswith(".js") and f != "sonde.js"
              and "performance.mark" in open(os.path.join(JS, f), encoding="utf-8").read()]
chk("la sonde du démarrage n'a qu'une porte : performance.mark ne s'écrit que dans js/sonde.js", not hors_porte, hors_porte)
SONDE_URL = json.dumps("file://" + os.path.join(JS, "sonde.js"))
ESSAI_SONDE = """
const p = Promise.resolve(1), lus = [];
for (const [cle, adresse] of [["a", "http://x/poutre?note=n1"], ["b", "http://x/poutre?sonde=0"], ["c", "http://x/poutre?sonde=oui"],
                              ["d", "http://x/poutre?sonde=1&note=n1"]]) {
  globalThis.self = { location: { href: adresse } };
  performance.clearMarks();
  const m = await import(%s + "?" + cle);
  m.marquer("x"); m.marquerUneFois("y"); m.marquerUneFois("y");
  const meme = m.finir("z", p) === p;
  await new Promise((ok) => setTimeout(ok, 0));
  lus.push({ sonde: m.SONDE, meme, marques: performance.getEntriesByType("mark").map((e) => e.name), absolues: m.marquesAbsolues().map((e) => e[0]) });
}
console.log(JSON.stringify(lus));
""" % SONDE_URL
try:
    sortie = subprocess.run(["node", "--input-type=module", "-e", ESSAI_SONDE], capture_output=True, text=True, timeout=60)
    sondes = json.loads(sortie.stdout.strip().split("\n")[-1])
except Exception as e:  # noqa: BLE001
    sondes = [str(e)]
FERMEE = {"sonde": False, "meme": True, "marques": [], "absolues": []}
chk("sonde fermée (adresse sans « sonde=1 », ou « sonde=0 », « sonde=oui ») : aucune marque, la même promesse rendue",
    sondes[:3] == [FERMEE] * 3, sondes[:3])
chk("sonde ouverte (« ?sonde=1 ») : chaque marque une fois, préfixée « stab: », la fin d'une promesse marquée",
    sondes[3:] == [{"sonde": True, "meme": False, "marques": ["stab:x", "stab:y", "stab:z"], "absolues": ["x", "y", "z"]}], sondes[3:])

# 4 ter. js/plans.js joué par node (le travailleur des plans remplacé par un bouchon) : l'ATTENTE d'un plan se dit et elle a
# une fin. Le premier essai du propriétaire, sur sa tablette (12/11/2026) : « 30 secondes, rien reçu » — rien ne disait si
# le moteur de RBAR se téléchargeait, dessinait ou était bloqué. Les étapes du travailleur parviennent à qui attend (même à
# qui rejoint un calcul déjà en cours) ; un travailleur muet est arrêté après le délai, et l'erreur dit l'étape et le dernier
# incident ; un moteur qui n'a pas pu se charger est arrêté (la demande suivante en refait un neuf) ; le même fichier ne se
# recalcule pas ; le préchauffage n'envoie qu'une demande, sans délai.
ESSAI_PLANS = """
const base = %s;
const crees = [];
class Bouchon {
  constructor(url, opts) { this.url = String(url); this.opts = opts; this.recus = []; this.arrete = false; crees.push(this); }
  postMessage(m) { this.recus.push(m); if (Bouchon.reponse) Bouchon.reponse(this, m); }
  terminate() { this.arrete = true; }
  dire(d) { if (this.onmessage) this.onmessage({ data: d }); }
}
globalThis.Worker = Bouchon;
const tic = (ms = 0) => new Promise((ok) => setTimeout(ok, ms));
const out = {};
{
  const m = await import(base + "?normal");
  Bouchon.reponse = (w, msg) => setTimeout(() => {
    w.dire({ id: msg.id, etape: "chargement", mo: 1.5 });
    w.dire({ id: msg.id, etape: "calcul" });
    w.dire({ id: msg.id, version: "0.4.38", resultat: { rapport: { ok: true }, pdfs: [{ plan: "coffrage", octets: new Uint8Array([37]) }] },
             chargement_ms: 900, calcul_ms: 300, pret_ms: 1200 });
  }, 5);
  const etapes = [];
  const r1 = await m.plansPdf("{}", "a.json", { suivre: (e) => etapes.push(e) });
  const r2 = await m.plansPdf("{}", "a.json");
  const w = crees.at(-1);
  out.normal = { etapes, r1: { ok: r1.rapport.ok, reutilise: r1.reutilise, pret_ms: r1.pret_ms, calcul_ms: r1.calcul_ms, version: r1.version },
                 r2: { reutilise: r2.reutilise }, postes: w.recus.length, workers: crees.length, type: w.opts.type,
                 url: w.url.endsWith("/js/plans-travailleur.js"), delai: m.DELAI_PLANS_S };
}
{
  const m = await import(base + "?partage");
  crees.length = 0;
  let w0 = null, id0 = null;
  Bouchon.reponse = (w, msg) => { w0 = w; id0 = msg.id; };
  const vus1 = [], vus2 = [];
  const p1 = m.plansPdf("{p}", "p.json", { suivre: (e) => vus1.push(e.etape) });
  await tic(1);
  w0.dire({ id: id0, etape: "chargement", mo: 2 });
  const p2 = m.plansPdf("{p}", "p.json", { suivre: (e) => vus2.push(e.etape) });
  w0.dire({ id: id0, etape: "calcul" });
  w0.dire({ id: id0, resultat: { rapport: { ok: true }, pdfs: [] }, chargement_ms: 0, calcul_ms: 2 });
  const [a, b] = await Promise.all([p1, p2]);
  out.partage = { vus1, vus2, a: a.reutilise, b: b.reutilise, postes: w0.recus.length };
}
{
  const m = await import(base + "?muet");
  crees.length = 0;
  Bouchon.reponse = (w, msg) => setTimeout(() => w.dire({ id: msg.id, etape: "chargement", mo: null }), 1);
  let e = null;
  try { await m.plansPdf("{}", "b.json", { delai_s: 0.05 }); } catch (x) { e = String(x.message); }
  const premier = crees[0];
  Bouchon.reponse = (w, msg) => setTimeout(() => w.dire({ id: msg.id, resultat: { rapport: { ok: true }, pdfs: [] }, chargement_ms: 0, calcul_ms: 1 }), 1);
  const r = await m.plansPdf("{}", "b.json");
  out.muet = { e, arrete: premier.arrete, workers: crees.length, ensuite: r.rapport.ok, reutilise: r.reutilise };
}
{
  const m = await import(base + "?incident");
  crees.length = 0;
  Bouchon.reponse = (w, msg) => setTimeout(() => { w.dire({ id: null, incident: "RangeError: Out of memory" }); w.dire({ id: msg.id, etape: "calcul" }); }, 1);
  let e = null;
  try { await m.plansPdf("{}", "c.json", { delai_s: 0.05 }); } catch (x) { e = String(x.message); }
  Bouchon.reponse = (w, msg) => setTimeout(() => w.dire({ id: msg.id, erreur: "Importing a module script failed.", pret: false }), 1);
  let e2 = null;
  try { await m.plansPdf("{x}", "c.json"); } catch (x) { e2 = String(x.message); }
  out.incident = { e, e2, arrete: crees.at(-1).arrete, workers: crees.length };
}
{
  const m = await import(base + "?prechauffe");
  crees.length = 0;
  Bouchon.reponse = null;
  m.prechaufferPlans(); m.prechaufferPlans();
  await tic(80);
  out.prechauffe = { workers: crees.length, postes: crees[0].recus.map((x) => x.fonction), arrete: crees[0].arrete };
}
console.log(JSON.stringify(out));
""" % json.dumps("file://" + os.path.join(JS, "plans.js"))
try:
    _sortie_plans = subprocess.run(["node", "--input-type=module", "-e", ESSAI_PLANS], capture_output=True, text=True, timeout=60)
    PL = json.loads(_sortie_plans.stdout.strip().split("\n")[-1])
except Exception as e:  # noqa: BLE001
    PL = {"erreur": str(e), "stderr": locals().get("_sortie_plans") and _sortie_plans.stderr[-600:]}
_pn = PL.get("normal", {})
chk("plans (js/plans.js) : les étapes du travailleur parviennent à qui attend (chargement, avec les Mo reçus ; dessin) ; le "
    "résultat dit la durée du moteur et du dessin ; le même fichier ne se recalcule pas ; un travailleur « module », le bon",
    _pn.get("etapes") == [{"etape": "chargement", "mo": 1.5}, {"etape": "calcul", "mo": None}]
    and _pn.get("r1") == {"ok": True, "reutilise": False, "pret_ms": 1200, "calcul_ms": 300, "version": "0.4.38"}
    and _pn.get("r2") == {"reutilise": True} and _pn.get("postes") == 1 and _pn.get("workers") == 1 and _pn.get("type") == "module"
    and _pn.get("url") is True and isinstance(_pn.get("delai"), (int, float)) and 60 <= _pn["delai"] <= 300, PL)
chk("plans : qui rejoint un calcul en cours reçoit l'étape où il en est, puis les suivantes — et rien n'est recalculé",
    PL.get("partage") == {"vus1": ["chargement", "calcul"], "vus2": ["chargement", "calcul"], "a": False, "b": True, "postes": 1}, PL)
chk("plans : un travailleur MUET est arrêté au bout du délai ; l'erreur dit l'étape (le chargement : réessayer en Wi-Fi) ; "
    "la demande suivante en refait un neuf, qui répond",
    PL.get("muet") == {"e": "le moteur de RBAR ne s'est pas chargé en 0,05 s — réessaie, de préférence en Wi-Fi (il se télécharge la première fois)",
                       "arrete": True, "workers": 2, "ensuite": True, "reutilise": False}, PL)
chk("plans : bloqué pendant le dessin, l'erreur le dit avec le dernier incident du travailleur ; un moteur qui n'a pas pu se "
    "charger rend sa raison telle quelle et son travailleur est arrêté",
    PL.get("incident") == {"e": "RBAR n'a pas fini de dessiner les feuilles en 0,05 s (dernier incident : RangeError: Out of memory)",
                           "e2": "Importing a module script failed.", "arrete": True, "workers": 2}, PL)
chk("plans : le préchauffage (menu « Exporter » ouvert) n'envoie qu'une demande « charger », sans délai qui l'arrête",
    PL.get("prechauffe") == {"workers": 1, "postes": ["charger"], "arrete": False}, PL)

# 4 quater. ce qu'un ÉCHEC de plan doit dire, et l'écran gardé allumé (js/plans.js, joué par node ; RBAR, 12/11/2026, nuit :
# un plan qui ne vient pas sur une tablette se comprend par l'appareil, l'étape et sa durée, les Mo reçus, la page cachée —
# Android gèle un onglet caché sans rien lever). Navigateurs simulés : Chrome sur une tablette Samsung (userAgentData, et
# le modèle lu d'avance), Samsung Internet sans userAgentData, Safari d'un iPad en mode ordinateur.
ESSAI_DIAG = """
const m = await import(%s + "?diag");
const chrome = { userAgent: "Mozilla/5.0 (Linux; Android 10; K) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36",
  userAgentData: { brands: [{ brand: "Not_A Brand", version: "24" }, { brand: "Chromium", version: "131" }, { brand: "Google Chrome", version: "131" }],
                   platform: "Android", mobile: false }, deviceMemory: 8, hardwareConcurrency: 8 };
const haut = { platform: "Android", platformVersion: "14.0.0", model: "SM-X710" };
const samsung = { userAgent: "Mozilla/5.0 (Linux; Android 14; SM-X710) AppleWebKit/537.36 (KHTML, like Gecko) SamsungBrowser/26.0 Chrome/122.0.0.0 Safari/537.36",
  deviceMemory: 4 };
const ipad = { userAgent: "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/605.1.15 (KHTML, like Gecko) Version/17.5 Safari/605.1.15",
  hardwareConcurrency: 6 };
const out = {
  chrome: m.appareil(chrome, haut), chromeSansModele: m.appareil(chrome, null), samsung: m.appareil(samsung, null), ipad: m.appareil(ipad, null),
  rien: m.appareil(null, null),
  diag: m.diagnosticPlans({ etape: "calcul", depuis_ms: 45200, mo: 4.3, cachee: true }, chrome, haut),
  diagDebut: m.diagnosticPlans({ etape: "fichier", depuis_ms: 800, mo: null, cachee: false }, ipad, null),
};
// l'écran gardé allumé : demandé une fois (« screen »), relâché à la fin ; refusé, absent ou relâché avant d'être obtenu :
// aucune erreur, et rien ne reste tenu
const journal = [];
const verrou = () => ({ release: () => { journal.push("relâché"); return Promise.resolve(); } });
const ok = { wakeLock: { request: (t) => { journal.push(`demandé ${t}`); return Promise.resolve(verrou()); } } };
let r = m.garderEcranAllume(ok); await new Promise((f) => setTimeout(f, 5)); r();
const tot = { wakeLock: { request: () => { journal.push("demandé tôt"); return new Promise((f) => setTimeout(() => f(verrou()), 20)); } } };
r = m.garderEcranAllume(tot); r(); await new Promise((f) => setTimeout(f, 40));
const refuse = { wakeLock: { request: () => Promise.reject(new Error("NotAllowedError")) } };
let erreurs = 0;
try { m.garderEcranAllume(refuse)(); m.garderEcranAllume({})(); m.garderEcranAllume(null)(); } catch (e) { erreurs += 1; }
await new Promise((f) => setTimeout(f, 5));
out.ecran = { journal, erreurs };
out.etapes = m.ETAPES_PLAN;
out.heures = [m.horodatage(new Date(2026, 10, 13, 0, 29, 5)), m.horodatage(new Date(2026, 0, 2, 9, 5, 59)), typeof m.horodatage()];
console.log(JSON.stringify(out));
""" % json.dumps("file://" + os.path.join(JS, "plans.js"))
try:
    _sortie_diag = subprocess.run(["node", "--input-type=module", "-e", ESSAI_DIAG], capture_output=True, text=True, timeout=60)
    DG = json.loads(_sortie_diag.stdout.strip().split("\n")[-1])
except Exception as e:  # noqa: BLE001
    DG = {"erreur": str(e), "stderr": locals().get("_sortie_diag") and _sortie_diag.stderr[-600:]}
chk("plans : l'appareil en quelques mots — système (et sa version, lue d'avance), navigateur et sa version, modèle, mémoire, "
    "cœurs ; sans userAgentData, lus dans l'agent (Samsung Internet, Safari) ; rien à lire : rien",
    DG.get("chrome") == "Android 14.0.0 · Google Chrome 131 · SM-X710 · 8 Go de mémoire · 8 cœurs"
    and DG.get("chromeSansModele") == "Android · Google Chrome 131 · 8 Go de mémoire · 8 cœurs"
    and DG.get("samsung") == "Android 14 · Samsung Internet 26 · 4 Go de mémoire"
    and DG.get("ipad") == "macOS · Safari 17.5 · 6 cœurs" and DG.get("rien") == "", DG)
chk("plans : le diagnostic d'un échec dit l'étape et depuis quand, les Mo reçus, la page cachée, l'appareil — dans cet ordre",
    DG.get("diag") == "étape : dessin des feuilles par RBAR depuis 45 s · 4,3 Mo reçus · page cachée pendant le calcul · "
                      "Android 14.0.0 · Google Chrome 131 · SM-X710 · 8 Go de mémoire · 8 cœurs"
    and DG.get("diagDebut") == "étape : écriture du fichier de l'ouvrage depuis 1 s · macOS · Safari 17.5 · 6 cœurs", DG)
chk("plans : l'écran gardé allumé pendant le plan — demandé (« screen »), relâché à la fin, même obtenu après la fin ; refusé "
    "ou absent, aucune erreur",
    (DG.get("ecran") or {}).get("journal") == ["demandé screen", "relâché", "demandé tôt", "relâché"] and (DG.get("ecran") or {}).get("erreurs") == 0, DG)
chk("plans : l'heure de l'export dans le nom du PDF (« 2026-11-13 00h29 », chiffres sur deux places) — chaque export a son nom : "
    "un plan dépassé ne garde plus le nom du nouveau (13/11/2026 : le propriétaire a ouvert l'ancien, en C30/37)",
    DG.get("heures") == ["2026-11-13 00h29", "2026-01-02 09h05", "string"]
    and "${b.dataset.nom || pdf.nom} - ${horodatage()}.pdf" in open(os.path.join(JS, "etabli.js"), encoding="utf-8").read(), DG.get("heures"))

# 5 ter. un nom de fichier rendu par le moteur (télécharger) ou tiré d'une note : jamais de chemin, jamais « .. »
NOMS = {"../../dossier/essai..json": "essai.json", "C:\\x\\a:b?.json": "a_b_.json", "...": "fichier", "note<script>.json": "note_script_.json",
        " .cache": "cache", "a/../../b": "b",
        # les caractères INVISIBLES : l'inversion du sens d'écriture (U+202E) ferait lire « facture[U+202E]nosj.exe » comme un
        # « .exe » ; les marques de sens, les séparateurs de ligne, l'espace sans largeur
        "facture\u202enosj.exe.json": "facture_nosj.exe.json", "a\u200fb\u2028c\u200bd.json": "a_b_c_d.json", "\u2066x\u2069.csv": "_x_.csv"}
essai = ("const m = await import(" + json.dumps("file://" + os.path.join(WEB, "js", "commun.js")) + ");"
         "console.log(JSON.stringify(" + json.dumps(list(NOMS)) + ".map((n) => m.nomDeFichier(n)).concat([m.nomDeFichier('a'.repeat(300) + '.json')])));")
try:
    sortie = subprocess.run(["node", "--input-type=module", "-e", essai], capture_output=True, text=True, timeout=60)
    lus = json.loads(sortie.stdout.strip().split("\n")[-1])
except Exception as e:  # noqa: BLE001
    lus = [str(e)]
chk("un nom de fichier venu du moteur est nettoyé (ni chemin, ni « .. », ni caractère réservé ni invisible ; l'extension survit)",
    lus[:-1] == list(NOMS.values()) and len(lus[-1]) == 150 and lus[-1].endswith(".json"), lus)

# 5 quater. le taux d'une note (en-tête du téléphone, carte de l'accueil) s'écrit comme les pastilles du moteur : la
# même fonction écrit les deux (js/commun.js, texteTaux), et elle écrit ce qu'écrit commun._taux_txt — « > 999 % » au
# delà du plafond, la valeur exacte au survol. Le plafond est une COPIE (deux langages) : liée ici.
sys.path.insert(0, RACINE)
from api_web import commun as CW  # noqa: E402
import html as _html  # noqa: E402

COMMUN_JS = open(os.path.join(WEB, "js", "commun.js"), encoding="utf-8").read()
plafond_js = re.findall(r"export const PLAFOND_TAUX = (\d+);", COMMUN_JS)
chk(f"le plafond des taux est le même à l'écran (js/commun.js) et dans le moteur (commun.PLAFOND_TAUX = {CW.PLAFOND_TAUX})",
    plafond_js == [str(CW.PLAFOND_TAUX)], plafond_js)
TAUX = [0, 64, 63.7, -3, 99.5, 100.2, 999, 999.4, 1000, 1040.8, 12345678, 101, 5.5]
essai = ("const m = await import(" + json.dumps("file://" + os.path.join(WEB, "js", "commun.js")) + ");"
         "console.log(JSON.stringify(" + json.dumps(TAUX) + ".map((t) => m.texteTaux(t)).concat([m.texteTaux(null), m.texteTaux(undefined), m.texteTaux('abc')])));")
try:
    sortie = subprocess.run(["node", "--input-type=module", "-e", essai], capture_output=True, text=True, timeout=60)
    ecrits = json.loads(sortie.stdout.strip().split("\n")[-1])
except Exception as e:  # noqa: BLE001
    ecrits = [str(e)] * (len(TAUX) + 3)


def _attendu(t):
    txt, titre = CW._taux_txt(t)
    return {"texte": _html.unescape(txt), "titre": _html.unescape(titre.split('"')[1]) if titre else ""}


ecarts = [(t, e, _attendu(t)) for t, e in zip(TAUX, ecrits) if e != _attendu(t)]
chk(f"l'écran écrit le taux comme la pastille du moteur ({len(TAUX)} taux, dont « > 999 % » et sa valeur exacte au survol)",
    not ecarts and len(ecrits) == len(TAUX) + 3, ecarts[:3] or ecrits[-3:])
chk("un taux absent ou illisible ne s'écrit pas (ni « null % », ni « NaN % »)", ecrits[-3:] == [{"texte": "", "titre": ""}] * 3, ecrits[-3:])
ETABLI_JS = open(os.path.join(WEB, "js", "etabli.js"), encoding="utf-8").read()
ACCUEIL_JS = open(os.path.join(WEB, "js", "accueil.js"), encoding="utf-8").read()
chk("l'en-tête du téléphone et la carte de l'accueil écrivent le taux par texteTaux (jamais String(taux) à la main)",
    "texteTaux(res.taux)" in ETABLI_JS and "texteTaux(r.taux)" in ACCUEIL_JS
    and not re.search(r"String\((res|r)\.taux\)", ETABLI_JS + ACCUEIL_JS))
# (second audit du 23/12/2026, CROI-02) une note SANS VERDICT — un élément impossible, à compléter, sans effort — dit son ÉTAT, jamais
# le taux d'un autre de ses éléments : la même fonction pour l'accueil, la liste des notes et l'en-tête du téléphone (js/notes.js,
# etatSansVerdict), jouée ici sur chaque niveau de l'écran (tests/test_niveau_note.py lie les niveaux)
RESUMES = {k: {"taux": 80, "niveau": k, "statut": t, **({"court": CW.STATUTS_COURTS[k]} if k in CW.STATUTS_COURTS else {})} for k, (_, t) in CW.STATUTS.items()}
RESUMES.update(piece={"niveau": "c", "statut": "Pièce à choisir"}, saf={"niveau": "n", "statut": "Données incomplètes"}, neuve={})
essai = ("const m = await import(" + json.dumps("file://" + os.path.join(WEB, "js", "notes.js")) + ");"
         "const r = " + json.dumps(RESUMES, ensure_ascii=False) + ";"
         "console.log(JSON.stringify(Object.fromEntries(Object.keys(r).map((k) => [k, m.etatSansVerdict(r[k])]))));")
try:
    sortie = subprocess.run(["node", "--input-type=module", "-e", essai], capture_output=True, text=True, timeout=60)
    dits = json.loads(sortie.stdout.strip().split("\n")[-1])
except Exception as e:  # noqa: BLE001
    dits = {"erreur": str(e)}
INCOMPLET = {"texte": "Incomplet", "titre": "Données incomplètes"}
chk("une note sans verdict dit son état en un mot qui tient dans la pastille d'une carte (« Impossible », « À compléter », « Incomplet »), son statut "
    "entier au survol ; un verdict garde son taux",
    dits == {**{k: None for k in [*CW.STATUTS, "neuve"]}, "x": {"texte": "Impossible", "titre": "Calcul impossible"}, "c": {"texte": "À compléter", "titre": ""},
             "n": INCOMPLET, "saf": INCOMPLET, "piece": {"texte": "À compléter", "titre": "Pièce à choisir"}}, dits)

# 5 quater bis. UNE SAISIE REFUSÉE PAR LA PAGE DIT POURQUOI (js/commun.js : valeurSaisie, motRefus — joués par node, sur de
# faux champs). Un nombre hors des bornes de son champ (data-min, data-max, écrits par le moteur) n'est pas envoyé au
# moteur : la page le refuse elle-même — et « Valeur refusée : « 80 » » ne disait pas la borne (les barres en acier,
# 14/11/2026 : une portée de 80 m). Les bornes sont COMPRISES ; la virgule et les espaces des milliers se lisent.
SAISIES = [
    # (sorte, min, max, valeur tapée) → (acceptée ?, la raison du refus)
    (("nombre", "0.05", "60.0", "80"), (False, "entre 0,05 et 60")), (("nombre", "0.05", "60.0", "0,01"), (False, "entre 0,05 et 60")),
    (("nombre", "0", None, "-1"), (False, "0 au moins")), (("nombre", None, "60", "61"), (False, "60 au plus")),
    (("nombre", "0.05", "60.0", "abc"), (False, "un nombre est attendu")), (("nombre", None, None, ""), (False, "un nombre est attendu")),
    (("entier", "1", "6", "7"), (False, "entre 1 et 6")),
    # (audit du 23/12/2026, BETO-06) un champ ENTIER refuse une décimale — « 2,5 » barres en devenaient 2 dans deux modules, sans un
    # mot ; « 3,0 » et « 1 250 » sont des entiers, et un champ de nombre garde ses décimales
    (("entier", "1", "6", "2,5"), (False, "un nombre entier est attendu")), (("entier", None, None, "0.4"), (False, "un nombre entier est attendu")),
    (("entier", "1", None, "3,0"), (True, None)), (("entier", None, None, "1\u202f250"), (True, None)), (("nombre", "1", "6", "2,5"), (True, None)),
    (("nombre", "0.05", "60.0", "60"), (True, None)), (("nombre", "0.05", "60.0", "0,05"), (True, None)), (("nombre", "0.05", "60.0", "6,5"), (True, None)),
    (("nombre", None, None, "1\u202f250,5"), (True, None)), (("entier", "1", "6", "3"), (True, None)), (("texte", None, None, "Poutre 80"), (True, None)),
    # (lot DH, étape 4, T2) le signe moins « − » que le site écrit dans ses textes, collé dans un champ, se lit comme « - »
    (("nombre", "0", None, "\u22121"), (False, "0 au moins")), (("nombre", None, None, "\u22120,875"), (True, None)),
    (("nombre", "-5", "5", "\u22122,5"), (True, None)),
]
essai = ("const m = await import(" + json.dumps("file://" + os.path.join(WEB, "js", "commun.js")) + ");"
         "const champ = ([sorte, min, max, valeur]) => { const dataset = { sorte }; if (min !== null) dataset.min = min; if (max !== null) dataset.max = max;"
         " return { type: 'text', dataset, value: valeur }; };"
         "console.log(JSON.stringify(" + json.dumps([c for c, _ in SAISIES]) + ".map((c) => { const el = champ(c), v = m.valeurSaisie(el);"
         " return { ok: v.ok, pourquoi: v.pourquoi === undefined ? null : v.pourquoi, valeur: v.valeur, dit: v.ok ? null : m.motRefus(el, v) }; })"
         ".concat([m.valeurSaisie({ type: 'checkbox', checked: true, dataset: {} }), m.motRefus({ value: 'x' }, { ok: false })])));")
try:
    sortie = subprocess.run(["node", "--input-type=module", "-e", essai], capture_output=True, text=True, timeout=60)
    lues = json.loads(sortie.stdout.strip().split("\n")[-1])
except Exception as e:  # noqa: BLE001
    lues = [{"erreur": str(e)}] * (len(SAISIES) + 2)
faux = [(c, lu) for (c, (ok, pourquoi)), lu in zip(SAISIES, lues)
        if lu.get("ok") is not ok or lu.get("pourquoi") != pourquoi or lu.get("valeur") != c[3]
        or lu.get("dit") != (None if ok else f"Valeur refusée : « {c[3]} » — {pourquoi}")]
chk(f"une saisie refusée par la page DIT POURQUOI ({len(SAISIES)} champs : « Valeur refusée : « 80 » — entre 0,05 et 60 », « 0 au moins », « 60 au plus », "
    "« un nombre est attendu », « un nombre entier est attendu ») ; les bornes sont comprises, la virgule et l'espace des milliers se lisent ; une case rend son état ; sans raison, le "
    "refus se dit quand même", not faux and len(lues) == len(SAISIES) + 2 and lues[-2] == {"ok": True, "valeur": True} and lues[-1] == "Valeur refusée : « x »",
    faux[:3] or lues[-2:])
chk("la page des notes et celle des paramètres disent le refus par la même fonction (motRefus) — jamais un message écrit à la main",
    all("toast(motRefus(el, v), true)" in open(os.path.join(WEB, "js", f), encoding="utf-8").read()
        and "Valeur refusée" not in open(os.path.join(WEB, "js", f), encoding="utf-8").read() for f in ("etabli.js", "ecran_parametres.js")))

# 5 quater ter. L'ADRESSE d'une bibliothèque (js/bibliotheque.js, parametresDe — joué par node) ne porte que l'écran ouvert : ce que
# la rubrique garde des autres éléments regardés (« memoire », relecture du 24/12/2026, R-beton-01) reste dans la page
essai = ("const m = await import(" + json.dumps("file://" + os.path.join(WEB, "js", "bibliotheque.js")) + ");"
         "console.log(JSON.stringify(String(m.parametresDe(" + json.dumps({"rubrique": "enrobages", "params": {
             "element": "dalle", "h": 200, "porteur": False, "h_grand": None, "feu": "", "memoire": {"vu": "dalle", "poutre": {"phi": 12}}, "classe": "C30/37"}}) + "))));")
try:
    sortie = subprocess.run(["node", "--input-type=module", "-e", essai], capture_output=True, text=True, timeout=60)
    adresse = json.loads(sortie.stdout.strip().split("\n")[-1])
except Exception as e:  # noqa: BLE001
    adresse = str(e)
chk("l'adresse d'une bibliothèque : la rubrique et les paramètres de l'écran ouvert, sans les vides ni ce qu'elle garde des autres éléments",
    adresse == "rubrique=enrobages&element=dalle&h=200&porteur=false&classe=C30%2F37", adresse)

# 5 quinquies. la mémoire des notes ABÎMÉE n'est jamais écrasée en silence (js/notes.js, joué par node, localStorage
# simulé). Une mémoire illisible n'est pas une mémoire vide : son texte brut est copié une fois à part
# (« stab.notes.v1.illisible.<heure> ») AVANT toute écriture, et si la copie échoue, rien n'est écrit et l'écriture est
# refusée (ecrire rend false, raison « illisible »). Défaut mesuré avant la correction : 30 notes, le JSON tronqué d'un
# octet, une écriture → 1 note, le texte d'origine perdu.
ESSAI_NOTES = r"""
const m = await import(%s);
class Memoire {
  constructor(refuser = () => null, depart = {}) { this.m = new Map(Object.entries(depart)); this.refuser = refuser; }
  get length() { return this.m.size; }
  key(i) { return [...this.m.keys()][i] ?? null; }
  getItem(k) { return this.m.has(k) ? this.m.get(k) : null; }
  setItem(k, v) { const e = this.refuser(k); if (e) throw e; this.m.set(k, String(v)); }
  removeItem(k) { this.m.delete(k); }
}
const CLE = "stab.notes.v1", t = 1762500000000;
const trente = {};
for (let i = 0; i < 30; i++) {
  const id = `n${String(i).padStart(2, "0")}`;
  trente[id] = { id, module: "poutre", nom: `Poutre P${i + 1}`, chantier: "Réalex", dossier: "Fondations", indice: "A", cree: t + i, modifie: t + i,
                 etat: { poutres: [{ nom: `P${i + 1}`, b: 25, h: 50 }] }, resume: { taux: 40 + i, niveau: "p" }, vignette: "" };
}
const entier = JSON.stringify(trente), abime = entier.slice(0, -1);
const plein = () => new DOMException("plein", "QuotaExceededError");
const out = { longueur: abime.length };
// chaque scène dans son propre localStorage simulé ; une exception y est notée, les autres scènes se jouent quand même
const jouer = (nom, memoire, f) => { globalThis.localStorage = memoire; try { out[nom] = f(memoire); } catch (e) { out[nom] = { erreur: String(e) }; } };
const copiesDe = (mem) => [...mem.m.keys()].filter((k) => k.startsWith("stab.notes.v1.illisible."));
// LE DÉFAUT MESURÉ PAR LE JURY, avec la seule API d'avant (nouvelle, ecrire) : 30 notes, le JSON tronqué d'un octet, une
// écriture → le texte d'origine doit survivre, sous sa clé ou dans une copie
jouer("jury", new Memoire(() => null, { [CLE]: abime }), (mem) => {
  const ok = m.ecrire(m.nouvelle({ module: "poutre", nom: "Nouvelle" }));
  return { ok, survit: [...mem.m.values()].includes(abime), cles: mem.m.size };
});
// A. la même mémoire abîmée, vue de près : lue « illisible » ; la copie, une fois, datée ; la mémoire neuve ensuite
jouer("copie", new Memoire(() => null, { [CLE]: abime }), (mem) => {
  const avant = { etat: m.memoire().etat, lisibles: Object.keys(m.toutes()).length, recentes: m.recentes().length };
  const ok = m.ecrire(m.nouvelle({ module: "poutre", nom: "Nouvelle" })), b = m.bilan();
  const ok2 = m.ecrire(m.nouvelle({ module: "poutre", nom: "Deuxième" }));
  return { avant, ok, ok2, b, copies: copiesDe(mem).length, liste: m.copies().map((c) => [c.taille, c.quand !== null]),
           texte: m.texteCopie(b.copie) === abime, apres: { etat: m.memoire().etat, notes: Object.keys(m.toutes()).length } };
});
// B. mémoire abîmée, la copie échoue : rien n'est écrit, l'écriture est refusée et dit pourquoi
jouer("sans_copie", new Memoire((k) => (k.startsWith("stab.notes.v1.illisible.") ? plein() : null), { [CLE]: abime }), (mem) => {
  const ok = m.ecrire(m.nouvelle({ module: "poutre" })), b = m.bilan ? m.bilan() : null, sup = m.supprimer("n00");
  return { ok, b, sup, intacte: mem.getItem(CLE) === abime, cles: [...mem.m.keys()] };
});
// C. autre chose qu'un objet de notes (un tableau) : illisible aussi
jouer("tableau", new Memoire(() => null, { [CLE]: "[1,2]" }), (mem) => {
  const etat = m.memoire ? m.memoire().etat : null, ok = m.ecrire(m.nouvelle({ module: "poutre" }));
  return { etat, ok, survit: [...mem.m.values()].includes("[1,2]") };
});
// D. mémoire absente puis lue : une écriture ordinaire, sans copie ; les 30 notes lisibles restent
jouer("absente", new Memoire(), (mem) => {
  const etat = m.memoire().etat, ok = m.ecrire(m.nouvelle({ module: "poutre" }));
  return { etat, ok, b: m.bilan(), cles: [...mem.m.keys()] };
});
jouer("lue", new Memoire(() => null, { [CLE]: entier }), (mem) => {
  const ok = m.ecrire(m.nouvelle({ module: "poutre" }));
  return { etat: m.memoire().etat, ok, notes: Object.keys(m.toutes()).length, copies: copiesDe(mem).length };
});
// E. stockage plein : refus « plein » ; l'import d'un .stab refuse d'ouvrir une note qu'il n'a pas pu enregistrer
jouer("plein", new Memoire(() => plein(), { [CLE]: entier }), (mem) => ({ ok: m.ecrire(m.nouvelle({ module: "poutre" })), b: m.bilan ? m.bilan() : null,
  intacte: mem.getItem(CLE) === entier }));
// F. rouvrir sans modifier : ecrire(note, {date: false}) réécrit la note (ses caches) SANS avancer sa date ; une écriture
// ordinaire (une modification) l'avance
jouer("date", new Memoire(), (mem) => {
  const n = m.nouvelle({ module: "poutre" });
  n.modifie = t;
  const ok = m.ecrire(n, { date: false }), garde = JSON.parse(mem.getItem(CLE))[n.id].modifie;
  const ok2 = m.ecrire(n), apres = JSON.parse(mem.getItem(CLE))[n.id].modifie;
  return { ok, ok2, garde: garde === t, avance: apres > t };
});
globalThis.localStorage = new Memoire(() => plein(), { [CLE]: entier });
const fichier = { text: async () => JSON.stringify({ format: "stab", version: 1, note: { module: "poutre", nom: "Importée", etat: { poutres: [] } } }) };
try { await m.importer(fichier); out.importer = "ouverte"; } catch (e) { out.importer = e.message; }
console.log(JSON.stringify(out));
""" % json.dumps("file://" + os.path.join(WEB, "js", "notes.js"))
try:
    sortie = subprocess.run(["node", "--input-type=module", "-e", ESSAI_NOTES], capture_output=True, text=True, timeout=60)
    JN = json.loads(sortie.stdout.strip().split("\n")[-1])
except Exception as e:  # noqa: BLE001
    JN = {"_": str(e), "stderr": locals().get("sortie") and sortie.stderr[-400:]}
J = JN.get("jury", {})
chk("notes.js : le défaut du jury — 30 notes, le JSON tronqué d'un octet, une écriture : le texte d'origine SURVIT (sous sa clé ou dans une copie)",
    J.get("ok") is True and J.get("survit") is True, (J, JN.get("stderr")))
A = JN.get("copie", {})
chk("notes.js : une mémoire abîmée (30 notes, le JSON tronqué d'un octet) se lit « illisible », sans note lisible — jamais « vide »",
    A.get("avant") == {"etat": "illisible", "lisibles": 0, "recentes": 0}, (A.get("avant"), JN.get("stderr")))
chk("notes.js : écrire sur une mémoire abîmée copie d'abord son texte brut à part (stab.notes.v1.illisible.<heure>) — le texte d'origine survit, "
    "à l'octet ; la note s'écrit ensuite dans une mémoire neuve",
    A.get("ok") is True and A.get("texte") is True and (A.get("b") or {}).get("copie", "").startswith("stab.notes.v1.illisible.")
    and A.get("apres") == {"etat": "lue", "notes": 2}, A)
chk("notes.js : la copie se fait UNE fois (deux écritures, une copie), datée et mesurée (copies())",
    A.get("ok2") is True and A.get("copies") == 1 and A.get("liste") == [[JN.get("longueur"), True]] and JN["longueur"] > 1000, (A.get("liste"), JN.get("longueur")))
B = JN.get("sans_copie", {})
chk("notes.js : si la copie échoue, RIEN n'est écrit — ecrire et supprimer rendent false, raison « illisible » ; la mémoire abîmée reste intacte",
    B.get("ok") is False and B.get("sup") is False and (B.get("b") or {}).get("raison") == "illisible" and B.get("intacte") is True
    and B.get("cles") == ["stab.notes.v1"], B)
chk("notes.js : autre chose qu'un objet de notes (un tableau JSON) est illisible aussi : copié avant d'écrire",
    JN.get("tableau") == {"etat": "illisible", "ok": True, "survit": True}, JN.get("tableau"))
# (11/11/2026 : la note créée s'inscrit aussi au JOURNAL d'activité, sous sa propre clé — aucune copie « .illisible. »)
chk("notes.js : une mémoire absente s'écrit sans copie (les notes, et la ligne du journal sous sa clé) ; une mémoire lue garde ses 30 notes et n'est pas copiée",
    (JN.get("absente") or {}).get("etat") == "absente" and JN["absente"].get("ok") is True
    and sorted(JN["absente"].get("cles") or []) == ["stab.journal.v1", "stab.notes.v1"]
    and JN.get("lue") == {"etat": "lue", "ok": True, "notes": 31, "copies": 0}, (JN.get("absente"), JN.get("lue")))
chk("notes.js : écrire sans dater (rouvrir une note sans la modifier) garde sa date ; une modification l'avance",
    JN.get("date") == {"ok": True, "ok2": True, "garde": True, "avance": True}, JN.get("date"))
chk("notes.js : stockage plein → ecrire rend false, raison « plein », la mémoire intacte ; un .stab importé qui ne s'enregistre pas ne s'ouvre "
    "pas (l'établi l'aurait remplacé par une note neuve, sans un mot)",
    (JN.get("plein") or {}).get("ok") is False and (JN["plein"].get("b") or {}).get("raison") == "plein" and JN["plein"].get("intacte") is True
    and "pas pu être enregistrée" in str(JN.get("importer")) and "plein" in str(JN.get("importer")), (JN.get("plein"), JN.get("importer")))
NOTES_JS = open(os.path.join(WEB, "js", "notes.js"), encoding="utf-8").read()
# (11/11/2026 : trois gestes passent la porte — ecrire, supprimer, et reclasser, qui renomme un projet sur toutes ses
# notes ; chacun garde le verdict de changer() pour inscrire le geste au journal SEULEMENT s'il est écrit)
chk("notes.js : toute écriture de la mémoire passe par changer() (une seule porte : ecrire, supprimer, reclasser)",
    len(re.findall(r"localStorage\.setItem\(CLE", NOTES_JS)) == 1 and len(re.findall(r"\bconst ok = changer\(", NOTES_JS)) == 3
    and len(re.findall(r"(?<!function )\bchanger\(", NOTES_JS)) == 3 and len(re.findall(r"localStorage\.setItem\(", NOTES_JS)) == 2,
    (re.findall(r"localStorage\.setItem\([^)]*\)", NOTES_JS), len(re.findall(r"(?<!function )\bchanger\(", NOTES_JS))))

# js/meteo.js joué par node, fetch simulé : ce qui part (adresses, paramètres), ce qui revient (réponses brutes), les pannes
ESSAI_METEO = r"""
const m = await import(%s);
const plan = %s;
const journal = [];
const geo = {results: [{name: "Bruxelles", admin1: "Bruxelles-Capitale", country: "Belgique", latitude: 50.85045, longitude: 4.34878}]};
const jour = (u) => ({daily: {time: [new URL(u).searchParams.get("start_date")], temperature_2m_mean: [7.5]}});
// de VRAIES réponses (Response de node, comme celles de fetch) : le corps se lit comme dans le navigateur
const reponse = (status, corps, entetes = {}) => new Response(typeof corps === "string" || corps instanceof ReadableStream ? corps : JSON.stringify(corps),
  {status, headers: {"content-type": "application/json", ...entetes}});
// une réponse ÉNORME (50 Mo, par morceaux de 64 ko, sans taille annoncée) : on compte ce qui en est tiré
let tire = 0;
const enorme = () => new ReadableStream({pull(c) { if (tire >= 50 * 1024 * 1024) return c.close(); const b = new Uint8Array(65536).fill(32); tire += b.byteLength; c.enqueue(b); }});
const service = (mode) => async (u, init) => {
  journal.push(u);
  if (mode === "reseau") throw new TypeError("Failed to fetch");
  if (mode === "lent") return new Promise((ok, ko) => init.signal.addEventListener("abort", () => ko(Object.assign(new Error("abort"), {name: "AbortError"}))));
  if (mode === "429" || (mode === "429-puis" && journal.filter((x) => x === u).length === 1)) return reponse(429, {reason: "Too many"});
  if (mode === "500") return reponse(500, {error: true, reason: "Panne <b>simulée</b>"});
  if (mode === "illisible") return reponse(200, "pas du JSON {");
  if (mode === "enorme") return reponse(200, enorme());
  if (mode === "annonce") return reponse(200, enorme(), {"content-length": String(50 * 1024 * 1024)});
  if (u.startsWith(m.ADRESSES.geocodage)) return reponse(200, mode === "inconnu" ? {generationtime_ms: 0.4} : geo);
  return reponse(200, jour(u));
};
const out = {};
for (const mode of ["bon", "inconnu", "reseau", "lent", "429", "429-puis", "500", "illisible", "enorme", "annonce"]) {
  tire = 0;
  journal.length = 0;
  const attentes = [];
  const r = await m.recupererMeteo(plan, {fetch: service(mode), attendre: async (ms) => attentes.push(ms), delai: 50});
  out[mode] = {r, journal: [...journal], attentes, tire};
}
out.erreur = await m.recupererMeteo({erreur: "Période entièrement au-delà"}, {fetch: service("bon")});
out.malicieux = await m.recupererMeteo({...plan, appels: [{source: "ailleurs", parametres: {}}]}, {fetch: service("bon")});
journal.length = 0;
out.parametre = await m.recupererMeteo({...plan, appels: [{source: "archive", parametres: {start_date: "2026-11-01", callback: "x"}}]}, {fetch: service("bon")});
out.parametre_journal = [...journal];
journal.length = 0;
out.position = await m.recupererMeteo({...plan, lieu: undefined, geocodage: undefined, position: {latitude: 50.5, longitude: 4.9}}, {fetch: service("bon")});
out.position_journal = [...journal];
out.adresse = m.adresse("geocodage", {name: "Saint-Gilles & Co/1 «é»", count: 1, language: "fr"});
console.log(JSON.stringify(out));
"""
PLAN_M = MTO.plan("Bruxelles, Belgique", "2026-10-24", "2026-11-07", "2026-11-07")
try:
    sortie = subprocess.run(["node", "--input-type=module", "-e", ESSAI_METEO % (json.dumps("file://" + os.path.join(WEB, "js", "meteo.js")), json.dumps(PLAN_M))],
                            capture_output=True, text=True, timeout=60)
    JM = json.loads(sortie.stdout.strip().split("\n")[-1])
except Exception as e:  # noqa: BLE001
    JM = {"_": str(e), "stderr": locals().get("sortie") and sortie.stderr[-400:]}
bon = JM.get("bon", {})
att_urls = [MTO.ADRESSES["geocodage"] + "?name=Bruxelles%2C+Belgique&count=1&language=fr"] + [
    MTO.ADRESSES[a["source"]] + "?" + "&".join(f"{k}={str(v).replace(':', '%3A')}" for k, v in MTO.parametres(a, {"latitude": 50.85045, "longitude": 4.34878}).items())
    for a in PLAN_M["appels"]]
chk("js/meteo.js : le géocodage puis chaque appel du plan, vers les adresses d'Open-Meteo, paramètres dans l'ordre de l'écran (latitude, longitude, dates, fuseau, variable), encodés",
    bon.get("journal") == att_urls, (bon.get("journal"), att_urls, JM.get("stderr")))
chk("js/meteo.js : les réponses BRUTES partent au module avec le plan et le lieu ({lieu, plan, geocodage, reponses})",
    bon.get("r", {}).get("ok") and bon["r"]["valeur"]["plan"] == PLAN_M and bon["r"]["valeur"]["lieu"] == "Bruxelles, Belgique"
    and bon["r"]["valeur"]["geocodage"]["results"][0]["name"] == "Bruxelles" and len(bon["r"]["valeur"]["reponses"]) == 2, bon.get("r"))
chk("js/meteo.js : un lieu introuvable part au module sans réponses (c'est le module qui le dit), sans autre appel",
    JM.get("inconnu", {}).get("r", {}).get("valeur", {}).get("reponses") == [] and len(JM["inconnu"]["journal"]) == 1, JM.get("inconnu"))
MSG = {"reseau": "Pas de réseau", "lent": "ne répond pas", "429": "saturé", "500": "Service météo en panne (erreur 500 — Panne <b>simulée</b>)",
       "illisible": "Réponse illisible"}
chk("js/meteo.js : pas de réseau, service muet (délai), saturé (429 deux fois), en panne (500 et sa raison), réponse illisible → un message en "
    "français, jamais une exception ; le calcul hors ligne est rappelé",
    all(not JM.get(k, {}).get("r", {}).get("ok", True) and v in JM[k]["r"]["erreur"] and "hors ligne" in JM[k]["r"]["erreur"] for k, v in MSG.items()),
    {k: JM.get(k, {}).get("r") for k in MSG})
chk("js/meteo.js : un « trop de demandes » (429) est réessayé une fois, 2 s après (comme l'écran) — chaque appel du plan, puis il passe ; deux 429 de suite arrêtent tout",
    JM.get("429-puis", {}).get("r", {}).get("ok") and JM["429-puis"]["attentes"] == [2000] * 3 and len(JM["429-puis"]["journal"]) == 6
    and JM.get("429", {}).get("attentes") == [2000] and len(JM["429"]["journal"]) == 2, {k: JM.get(k, {}).get("attentes") for k in ("429", "429-puis")})
chk("js/meteo.js : un plan impossible (dates hors de portée) rend son message, sans appel ; une source inconnue ou un paramètre non permis sont refusés",
    JM.get("erreur") == {"ok": False, "erreur": "Période entièrement au-delà"} and not JM.get("malicieux", {}).get("ok", True)
    and not JM.get("parametre", {}).get("ok", True) and "callback" in JM["parametre"]["erreur"]
    and all("callback" not in u for u in JM.get("parametre_journal", ["callback"])), (JM.get("malicieux"), JM.get("parametre")))
# (relecture adverse : ce contrôle ne regardait que « ok » — un écran qui géocodait quand même le passait ; il lit
# maintenant le journal des appels : aucun géocodage, chaque appel du plan à la position donnée)
chk("js/meteo.js : un plan qui donne la position (le détail horaire) ne géocode pas — chaque appel part à la position donnée ; les "
    "paramètres sont encodés",
    JM.get("position", {}).get("ok") and len(JM.get("position_journal", [])) == len(PLAN_M["appels"])
    and not any("geocoding" in u for u in JM["position_journal"]) and all("latitude=50.5&longitude=4.9&" in u for u in JM["position_journal"])
    and JM.get("adresse") == MTO.ADRESSES["geocodage"] + "?name=Saint-Gilles+%26+Co%2F1+%C2%AB%C3%A9%C2%BB&count=1&language=fr",
    (JM.get("position"), JM.get("position_journal"), JM.get("adresse")))
# une réponse énorme (relecture adverse : elle était lue tout entière, puis envoyée au travailleur) : la lecture s'arrête à
# 5 Mo, rien ne part au moteur, le message le dit ; annoncée trop grosse, elle n'est même pas lue
ENO = JM.get("enorme", {})
chk("js/meteo.js : une réponse énorme (50 Mo) n'est lue que jusqu'à 5 Mo, puis refusée en message ; annoncée trop grosse, elle n'est pas lue du tout",
    ENO.get("r", {}).get("ok") is False and "trop volumineuse" in ENO["r"].get("erreur", "") and "hors ligne" in ENO["r"]["erreur"]
    and 5 * 1024 * 1024 < ENO.get("tire", 0) <= 5 * 1024 * 1024 + 4 * 65536 and len(ENO.get("journal", [])) == 1
    and JM.get("annonce", {}).get("r", {}).get("ok") is False and "trop volumineuse" in JM["annonce"]["r"].get("erreur", "")
    and JM["annonce"].get("tire", 99e9) <= 4 * 65536,
    {k: (JM.get(k, {}).get("r"), JM.get(k, {}).get("tire")) for k in ("enorme", "annonce")})
# 11. le passage COMPLET du harnais (verifier_site.js sans filtre) joue AUSSI verifier_demarrage.js, à la fin, et son
# verdict compte ; un contrôle qui a REFUSÉ de conclure n'est jamais un succès silencieux (code 3, nommé au bilan). Les
# fonctions de la décision sont PURES et exportées : jouées ici par node, playwright remplacé par un bouchon (le parcours
# ne part pas : require.main n'est pas le harnais) ; l'appel, lui, se lit dans tests/test_site_web.py (le texte de
# principal()).
ESSAI_PASSAGE = r"""
const Module = require('module');
const charger = Module._load;
Module._load = function (q, ...r) { return q === 'playwright' ? { chromium: null, devices: {} } : charger.call(this, q, ...r); };
const V = require(process.argv[1]);
const T = 'KO  demarrage · PC · temps : non mesurable  charge sur 1 min 3.40 ≥ 3.00 (0,75 × 4 cœurs) pendant 60 s';
const A = 'KO  demarrage · PC · aperçu : visible au plus 300 ms après DOMContentLoaded  {"ms":420}';
console.log(JSON.stringify({
  sous: ['', 'demarrage', 'demarrage:temps,apercu', 'poutre', 'formats:poutre', 'demarrages', 'module:demarrage'].map(V.sousFiltresDemarrage),
  bilans: [[0, 'OK  x\ndemarrage : 0 KO'], [1, T + '\ndemarrage : 1 KO'], [1, T + '\n' + A], [2, ''], [1, ''], [0, A]].map(([s, t]) => V.bilanDemarrage(s, t).code),
  nonMesures: V.bilanDemarrage(1, T).nonMesures,
  codes: [[0, { code: 0 }], [0, { code: 1 }], [0, { code: 3 }], [2, { code: 0 }], [2, { code: 3 }]].map(([k, d]) => V.codeSortie(k, d)),
}));
"""
_sortie_passage = None
try:
    _sortie_passage = subprocess.run(["node", "-e", ESSAI_PASSAGE, os.path.join(WEB, "verifier_site.js")], capture_output=True, text=True, timeout=60)
    _passage = json.loads(_sortie_passage.stdout.strip().split("\n")[-1])
except Exception as e:  # noqa: BLE001
    _passage = {"erreur": str(e), "stderr": _sortie_passage.stderr[-300:] if _sortie_passage else ""}
chk("verifier_site.js : sans filtre, le passage joue TOUS les sous-filtres de demarrage ; « demarrage[:…] » les siens ; aucun autre filtre ne le joue",
    _passage.get("sous") == ["", "", "temps,apercu", None, None, None, None], _passage)
chk("verifier_site.js : un « non mesurable » seul rend le passage NON CONCLUANT (code 3, nommé) — jamais un succès ; un vrai KO, ou un passage "
    "qui a planté, l'emporte (code 1)", _passage.get("bilans") == [0, 3, 1, 1, 1, 1] and _passage.get("codes") == [0, 1, 3, 1, 1]
    and len(_passage.get("nonMesures") or []) == 1 and "temps : non mesurable" in _passage["nonMesures"][0], _passage)

# 12. (lot DH, étape 5) dans un titre en capitales, une unité, un symbole garde sa casse (js/commun.js, horsDesMots) : « s = 28 · t = 15 mm »
# ne se lit pas « S = 28 · T = 15 MM ». Attendu écrit à la main : ce qui, dans chaque titre, n'est PAS un mot
CASSE = [
    ("Section 1 · aile horizontale · pied du congé · s = 28 · t = 15 mm", False, ["s", "t", "mm"]), ("k [kN/m³]", False, ["k", "[kN/m³]"]),
    ("Flambement autour de y-y", False, ["y-y"]), ("Élancements c/t", False, ["c/t"]), ("dx (m)", False, ["dx", "m"]),
    ("Le détail du calcul de l'aile d'acier", False, []), ("Par mètre de largeur (b = 1,2 m)", False, ["b", "m"]), ("Porte-à-faux", False, []),
    ("f", True, ["f"]), ("pied", True, ["pied"]), ("hef = 100", False, ["hef"]), ("2e travée", False, ["2e"]), ("Masse linéique kg/m", False, ["kg/m"]),
    ("Déversement (fourches, courbe d)", False, ["d"]), ("η max", False, ["η"]), ("Position · Portée", False, []), ("Module E en MPa", False, ["MPa"]),
    ("Aile horizontale · nu de l'aile verticale · s = 15", False, ["s"]), ("jusqu'à x", False, ["x"]), ("n° de l'élément", False, ["n°"]), ("rotation en mrad", False, ["mrad"]), ("Vérification", False, []),
]
essai = ("const m = await import(" + json.dumps("file://" + os.path.join(WEB, "js", "commun.js")) + ");"
         "const cas = " + json.dumps([[t, s] for t, s, _ in CASSE]) + ";"
         "console.log(JSON.stringify(cas.map(([t, s]) => m.horsDesMots(t, s).map(([a, b]) => t.slice(a, b)))));")
try:
    r = subprocess.run(["node", "--input-type=module", "-e", essai], capture_output=True, text=True, timeout=60)
    _casse = json.loads(r.stdout.strip().split("\n")[-1])
except Exception as e:  # noqa: BLE001
    _casse = [str(e)] * len(CASSE)
_nus = lambda l: [x.strip("[]()") for x in l]
_faux = [(t, lu, att) for (t, _s, att), lu in zip(CASSE, _casse) if not isinstance(lu, list) or _nus(lu) != _nus(att)]
chk(f"js/commun.js : dans un titre en capitales, les unités et les symboles gardent leur casse, les mots non ({len(CASSE)} titres, attendus à la main)",
    not _faux, _faux[:4])
_grec = [[x for x in re.findall(r"[α-ω]", t)] for t, _s, _a in CASSE]      # (avant l'étape 5 : les seules lettres grecques)
chk("mutation · ne garder que les lettres grecques, comme avant : le contrôle rougit",
    any(_nus(g) != _nus(att) for (_t, _s, att), g in zip(CASSE, _grec)))

# 13. (lot DH, étape 5) le bandeau d'un refus écrit ses symboles comme l'écran (« N_Ed » : N<sub>Ed</sub>) — js/commun.js, phrase : une COPIE
# NOMMÉE de api_web/commun._SYMBOLE. Le lien : tout symbole que Python compose, le bandeau le compose de même, caractère par caractère
# (27/12/2026, réunion de l'étape 5) … HORS de ce que le refus CITE entre guillemets : la saisie refusée, le nom d'une note se lisent
# tels qu'ils ont été tapés (« Date illisible « P_12 » ») — la règle écrite est api_web/commun.refus_html, le bandeau en est la copie
_bases = [chr(n) for n in range(0x21, 0x2400) if CW.symb_math(f"{chr(n)}_x") != _html.escape(f"{chr(n)}_x", quote=False)]
_indices = [chr(n) for n in range(0x21, 0x2400) if chr(n) not in "&<>" and CW.symb_math(f"N_{chr(n)}").endswith("</sub>")]
_REFUS = [f"{c}_x" for c in _bases] + [f"N_{c}" for c in _indices] + [
    "Saisie refusée : N_Ed est l'effort de COMPRESSION, donc positif", "longueur d'appui s_s : de 0 à 2 000 mm", "σ_Ed,max et W_el,y ; λ̄_LT ; Ø_étr",
    "Saisie refusée — Date illisible « P_12 » (JJ/MM/AAAA)", "« tw » n'est pas un nombre : t_w attendu, « h_c » non plus ; N_Ed", "« P_1 » reprise",
    "un guillemet seul « N_Ed ; puis » M_Rd", "une note_perdue <img src=x onerror=alert(1)> & « N_Ed »"]
essai = ("const m = await import(" + json.dumps("file://" + os.path.join(WEB, "js", "commun.js")) + ");"
         "console.log(JSON.stringify(" + json.dumps(_REFUS) + ".map(m.phrase)));")
try:
    r = subprocess.run(["node", "--input-type=module", "-e", essai], capture_output=True, text=True, timeout=60)
    _dits = json.loads(r.stdout.strip().split("\n")[-1])
except Exception as e:  # noqa: BLE001
    _dits = [str(e)] * len(_REFUS)
_faux = [(t, d) for t, d in zip(_REFUS, _dits) if d.replace("&#39;", "'").replace("&quot;", '"') != CW.refus_html(t)]
chk(f"js/commun.js : le bandeau compose chaque symbole comme api_web/commun ({len(_bases)} lettres de base, {len(_indices)} d'indice, 8 refus), et rien "
    "de tapé n'y devient une balise", not _faux and len(_bases) > 100 and len(_indices) > 100 and "<img" not in _dits[-1], _faux[:4])
_cites = dict(zip(_REFUS, _dits))
chk("js/commun.js : ce qu'un refus CITE entre guillemets reste tel qu'il a été tapé (« P_12 », « tw », « h_c », « P_1 »), ses symboles hors "
    "citation gardent leur indice",
    "« P_12 »" in _cites["Saisie refusée — Date illisible « P_12 » (JJ/MM/AAAA)"] and _cites["« P_1 » reprise"] == "« P_1 » reprise"
    and _cites["« tw » n'est pas un nombre : t_w attendu, « h_c » non plus ; N_Ed"].replace("&#39;", "'")
    == "« tw » n'est pas un nombre : t<sub>w</sub> attendu, « h_c » non plus ; N<sub>Ed</sub>",
    [_cites.get(k) for k in ("Saisie refusée — Date illisible « P_12 » (JJ/MM/AAAA)", "« P_1 » reprise")])
chk("mutation · la règle écrite sans les citations (symb_math seul) : le bandeau ne lui ressemble plus — le lien rougit",
    any(d.replace("&#39;", "'").replace("&quot;", '"') != CW.symb_math(t) for t, d in zip(_REFUS, _dits)))

print(f"\nRÉSULTAT : {len(OK)} OK, {len(KO)} échec(s)")
for nom, info in KO:
    print("   -", nom, "|", str(info)[:200])
sys.exit(1 if KO else 0)
