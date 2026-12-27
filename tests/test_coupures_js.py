# -*- coding: utf-8 -*-
"""LA RÈGLE DES COUPURES EN DEUX LANGAGES (lot DH, étape 5, K3.2) : ``ndc_pdf/coupures.py`` (les notes : la SOURCE) et
``site/web/js/coupures.js`` (l'écran : sa COPIE NOMMÉE) rendent la même réponse, phrase par phrase.

Le navigateur ne lit pas du Python : la copie est écrite à la main et versionnée ; ce test est ce qui la tient. Les deux
langages jouent le MÊME corpus — chaque phrase des photos de référence de l'écran (``tests/reference_refonte/*.json``,
plus de 15 000) et chaque paire de la table des règles (``tests/test_coupures.py``, INTERDITES et PERMISES) — :

1. ``motif`` : à CHAQUE espace de chaque phrase, dans les deux conventions (FIN : l'écran et ``Doc.wrap`` ; TETE :
   ``riche.envelopper``), la même réponse, le même texte ;
2. ``lignes_texte`` / ``lignesTexte`` : le repli entier (glouton par groupes, repli de secours D5, dernier cran R3) à
   plusieurs largeurs, la largeur étant ici un NOMBRE DE CARACTÈRES (la même mesure dans les deux langages) ;
3. ``coupures_permises`` ; les classes de caractères (lettre, chiffre) sur tout le plan multilingue de base ;
4. les tables (désignations, relations, signes), mot à mot.

MUTATIONS : la copie désaccordée d'une seule table ou d'une seule règle → le test le voit (une par règle).

    /usr/bin/python3.12 tests/test_coupures_js.py
"""
import glob
import json
import os
import re
import subprocess
import sys
import tempfile
import unicodedata

RACINE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, RACINE)
from ndc_pdf import coupures as CP  # noqa: E402

COPIE = os.path.join(RACINE, "site", "web", "js", "coupures.js")
LARGEURS = (6, 11, 18, 30)
OK, KO = [], []


def chk(nom, cond, info=""):
    (OK if cond else KO).append((nom, info))
    print(("OK   " if cond else "KO   ") + nom + ("" if cond else f"  | {str(info)[:900]}"))


# ------------------------------------------------------------------ le corpus
def phrases_des_photos():
    out = set()

    def lire(o):
        if isinstance(o, dict):
            for v in o.values():
                lire(v)
        elif isinstance(o, list):
            for v in o:
                lire(v)
        elif isinstance(o, str):
            t = " ".join(re.split(r"[ \t\r\n]+", o)).strip(" ")
            if " " in t:
                out.add(t)
    for f in sorted(glob.glob(os.path.join(RACINE, "tests", "reference_refonte", "*.json"))):
        with open(f, encoding="utf-8") as fh:
            lire(json.load(fh).get("cas"))
    return sorted(out)


def paires_des_regles():
    """Les phrases de la table de test_coupures (sa SOURCE lue, pas la suite jouée) : chaque « a ⏎ b », recollé."""
    with open(os.path.join(RACINE, "tests", "test_coupures.py"), encoding="utf-8") as fh:
        source = fh.read()
    espace = {"CP": CP}
    out = []
    for nom in ("INTERDITES", "PERMISES"):
        m = re.search(rf"^{nom} = \[\n.*?^\]\n", source, re.S | re.M)
        exec(m.group(0), espace)  # noqa: S102  (une table littérale du dépôt)
        out += [f"{x[1]} {x[2]}" for x in espace[nom]]
    return out


# un cas par règle, y compris les formes d'écran que ni les photos ni la table ne portent (le repli de secours, R3)
CAS = [
    "0,5·aLT·λ̄0²·My,Ed/(χLT·Mpl,y,Rd)·Mz,Ed/Mpl,z,Rd ≤ 1", "k = (1 + 2/3)·(a/b)×c", "Padm = 934,8\u00a0kN", "1\u202f234,5\u00a0kN",
    "Σ\u00a0R\u00a0=\u00a012,5\u00a0+\u00a07,3\u00a0=\u00a019,8\u00a0kN", "σ⊥ = τ⊥ = 12,5 N/mm²", "− 1,50 kN", "à − 3 °C", "« HEA 200 »", "[ 1 ; 2 ]",
    "x < 3 et y > 4 → OK", "100 % de 3 µm", "l’EN 1168 ; d'EN 206", "M20 8.8 et M8 1", "B 51-001", "annexe C, tableau 6.1", "2 560,0 kN", "20 560 kN",
    "a = b = c = 3", "= 3", "≤", "·", "a · b", "± 5 mm", "η₁ = 0,7", "3² 2", "² mm", "1.1 (trou)", "5 ½ pouces", "½ 5", "10³ kN", "un_mot- 3", "é- 3",
    "Ductilité_non_assurée_un_mot_très_long", "((a·b)/c·d)×(e/f)", "x·/y", "·x·", "/a/b/", "a = = 3", "=3 b", "N= 3", "= = =", "(= 3", "12, 5", "12 , 5",
]

REGLES = sorted(set(paires_des_regles()) | set(CAS))
PHRASES = REGLES + sorted(set(phrases_des_photos()) - set(REGLES))
MOTS = [[m for m in s.split(" ") if m] for s in PHRASES]
# les mutations se jouent sur un corpus réduit (les cas des règles et une phrase des photos sur douze) : elles coûtent un
# node chacune, et une règle désaccordée s'y voit des dizaines de fois
REDUIT = len(REGLES)


# ------------------------------------------------------------------ Python
def reponses_python():
    motifs = {None: 0}

    def code(m):
        return motifs.setdefault(m, len(motifs))
    rm, rl, rp = [], [], []
    for s, mots in zip(PHRASES, MOTS):
        rm.append([[code(CP.motif(mots, i, c)) for i in range(len(mots) - 1)] for c in (CP.FIN, CP.TETE)])
        rl.append([CP.lignes_texte(s, lambda t, n=n: len(t) <= n, c) for n in LARGEURS for c in (CP.FIN, CP.TETE)])
        rp.append([list(x) for x in CP.coupures_permises(s)])
    return [m or "" for m in motifs], rm, rl, rp


# ------------------------------------------------------------------ JavaScript (node, le fichier que la page charge)
ESSAI = r"""
import fs from "node:fs";
const { copie, corpus, sortie } = JSON.parse(fs.readFileSync(0, "utf8"));
const C = await import("file://" + copie);
const { phrases, largeurs, motifs } = JSON.parse(fs.readFileSync(corpus, "utf8"));
const rang = new Map(motifs.map((m, i) => [m || null, i]));
const inconnus = new Set();
const code = (m) => { if (!rang.has(m)) { inconnus.add(String(m)); return -1; } return rang.get(m); };
const long = (t) => [...t].length;
const rm = [], rl = [], rp = [];
for (const s of phrases) {
  const mots = s.split(" ").filter(Boolean);
  rm.push([C.FIN, C.TETE].map((c) => mots.slice(0, -1).map((_, i) => code(C.motif(mots, i, c)))));
  const l = [];
  for (const n of largeurs) for (const c of [C.FIN, C.TETE]) l.push(C.lignesTexte(s, (t) => long(t) <= n, c));
  rl.push(l);
  rp.push(C.coupuresPermises(s));
}
const lettres = [], chiffres = [];
for (let c = 0; c < 0x10000; c++) {
  if (c >= 0xd800 && c < 0xe000) continue;
  const x = String.fromCharCode(c);
  if (C.estLettre(x)) lettres.push(c);
  if (C.estChiffre(x)) chiffres.push(c);
}
fs.writeFileSync(sortie, JSON.stringify({ rm, rl, rp, inconnus: [...inconnus], lettres, chiffres,
  tables: { designations: [...C.DESIGNATIONS].sort(), relations: [...C.RELATIONS].sort(), signes: [...C.SIGNES].sort(), insecables: C.INSECABLES,
    produits: C.PRODUITS, division: C.DIVISION, fin: C.FIN, tete: C.TETE } }));
"""


def reponses_js(copie, corpus):
    with tempfile.TemporaryDirectory() as d:
        sortie = os.path.join(d, "sortie.json")
        p = subprocess.run(["node", "--input-type=module", "-e", ESSAI], input=json.dumps({"copie": copie, "corpus": corpus, "sortie": sortie}),
                           capture_output=True, text=True, timeout=300)
        if p.returncode:
            return {"erreur": p.stderr[-800:]}
        with open(sortie, encoding="utf-8") as fh:
            return json.load(fh)


def desaccords(py, js, rangs=None):
    """[(phrase, quoi, Python, JavaScript)] — le premier de chaque phrase. ``rangs`` : les phrases jouées (toutes)."""
    motifs, rm, rl, rp = py
    if rangs is not None:
        rm, rl, rp = ([x[k] for k in rangs] for x in (rm, rl, rp))
    out = []
    for k, s in enumerate(PHRASES if rangs is None else [PHRASES[k] for k in rangs]):
        if rm[k] != js["rm"][k]:
            conv = 0 if rm[k][0] != js["rm"][k][0] else 1
            i = next(i for i, (a, b) in enumerate(zip(rm[k][conv], js["rm"][k][conv])) if a != b)
            dit = [motifs[x] if x >= 0 else "un motif inconnu" for x in (rm[k][conv][i], js["rm"][k][conv][i])]
            out.append((s, f"motif, espace {i + 1}, {('FIN', 'TETE')[conv]}", *dit))
        elif rl[k] != js["rl"][k]:
            i = next(i for i, (a, b) in enumerate(zip(rl[k], js["rl"][k])) if a != b)
            out.append((s, f"lignes à {LARGEURS[i // 2]} caractères, {('FIN', 'TETE')[i % 2]}", rl[k][i], js["rl"][k][i]))
        elif rp[k] != js["rp"][k]:
            out.append((s, "coupures permises", rp[k], js["rp"][k]))
    return out


PY = reponses_python()
with tempfile.TemporaryDirectory() as DOSSIER:
    CORPUS = os.path.join(DOSSIER, "corpus.json")
    with open(CORPUS, "w", encoding="utf-8") as fh:
        json.dump({"phrases": PHRASES, "largeurs": LARGEURS, "motifs": PY[0]}, fh, ensure_ascii=False)
    RANGS = list(range(REDUIT)) + list(range(REDUIT, len(PHRASES), 12))
    CORPUS_REDUIT = os.path.join(DOSSIER, "corpus_reduit.json")
    with open(CORPUS_REDUIT, "w", encoding="utf-8") as fh:
        json.dump({"phrases": [PHRASES[k] for k in RANGS], "largeurs": LARGEURS, "motifs": PY[0]}, fh, ensure_ascii=False)
    JS = reponses_js(COPIE, CORPUS)
    chk("la copie JavaScript se charge et joue le corpus", "erreur" not in JS, JS.get("erreur"))
    n_esp = sum(max(0, len(m) - 1) for m in MOTS)
    chk(f"le corpus : au moins 3 000 phrases ({len(PHRASES)}, {n_esp} espaces), et chaque motif de la règle y paraît",
        len(PHRASES) >= 3000 and len(PY[0]) == 15, (len(PHRASES), PY[0]))
    if "erreur" not in JS:
        ec = desaccords(PY, JS)
        chk(f"motif, repli et coupures permises : Python et JavaScript rendent la même réponse sur les {len(PHRASES)} phrases",
            not ec and not JS["inconnus"], (len(ec), JS["inconnus"], ec[:5]))
        T = JS["tables"]
        chk("les tables : désignations, relations, signes, insécables, signes de produit et de division, noms des conventions",
            T["designations"] == sorted(CP.DESIGNATIONS) and T["relations"] == sorted(CP.RELATIONS) and T["signes"] == sorted(CP.SIGNES)
            and T["insecables"] == CP.INSECABLES and T["produits"] == CP.PRODUITS and T["division"] == CP.DIVISION
            and T["fin"] == CP.FIN and T["tete"] == CP.TETE, T)
        # les classes de caractères : tout le plan de base ; les seuls écarts admis sont des caractères que la base Unicode de
        # l'un des deux langages ne connaît pas encore (« Cn » en Python, né depuis dans celle de node)
        neufs = {c for c in range(0x10000) if unicodedata.category(chr(c)) == "Cn"}
        lettres = {c for c in range(0x10000) if not 0xD800 <= c < 0xE000 and chr(c).isalpha()}
        chiffres = {c for c in range(0x10000) if not 0xD800 <= c < 0xE000 and chr(c).isdigit()}
        el, ech = (lettres ^ set(JS["lettres"])) - neufs, (chiffres ^ set(JS["chiffres"])) - neufs
        chk("une lettre, un chiffre : les mêmes caractères dans les deux langages (tout le plan de base)", not el and not ech,
            ([hex(c) for c in sorted(el)[:8]], [hex(c) for c in sorted(ech)[:8]]))

    # -------------------------------------------------------------- les mutations : la copie désaccordée se voit
    with open(COPIE, encoding="utf-8") as fh:
        SOURCE = fh.read()
    MUTATIONS = [
        ("une désignation oubliée (« annexe »)", '"annexe", ', ""),
        ("une relation oubliée (« → »)", 'ens("≤≥<>≈≠→")', 'ens("≤≥<>≈≠")'),
        ("« = » devant une valeur permis", "if (egalEnFin(a) && (estValeur(mots, i + 1) || estExpressionNumerique(mots, i + 1))) return MOTIF_VALEUR;", ""),
        ("la valeur écrite par son calcul oubliée", "(estValeur(mots, i + 1) || estExpressionNumerique(mots, i + 1))", "estValeur(mots, i + 1)"),
        ("la chaîne d'égalités oubliée (R11)", "if (egalEnFin(a) && estChaineValeur(mots, i + 1)) return MOTIF_CHAINE;", ""),
        ("« nombre + mot » permis", 'if (estNombre(a) && estMot(b)) return "entre un nombre et son mot";', ""),
        ("« = » en tête permis", 'if (db === "=") return "avant « = »";', ""),
        ("les milliers permis", "if (PETIT_NOMBRE.test(a) && GROUPE_3.test(b))", "if (false)"),
        ("le séparateur « · » permis en tête", 'if (b === "·")', "if (false)"),
        ("la ponctuation haute permise en tête", 'if (db && ";:?!»,)]".includes(db))', "if (false)"),
        ("l'autre convention du signe", "if (convention === FIN && SIGNES.has(b))", "if (convention === TETE && SIGNES.has(b))"),
        ("le repli de secours sans « devant = »", "for (const devantEgal of [true, false])", "for (const devantEgal of [false])"),
        ("le repli de secours sans l'insécable", "if (x.insecables && x.scinder)", "if (false)"),
        ("le dernier cran (R3) oublié", "return x.signes && x.couper ? dernierCran(reste, tient, x) : null;", "return null;"),
        ("le dernier cran au mauvais niveau", ".sort(compare);\n  for (const n of niveaux)", ".sort((a, b) => compare(b, a));\n  for (const n of niveaux)"),
    ]
    for i, (nom, avant, apres) in enumerate(MUTATIONS):
        present = SOURCE.count(avant) == 1
        f = os.path.join(DOSSIER, f"mutation_{i}.js")
        with open(f, "w", encoding="utf-8") as fh:
            fh.write(SOURCE.replace(avant, apres))
        r = reponses_js(f, CORPUS_REDUIT) if present else {"erreur": "le texte à muter n'est plus dans la copie"}
        vus = desaccords(PY, r, RANGS) if "erreur" not in r else []
        table = "erreur" not in r and (r["tables"]["designations"] != sorted(CP.DESIGNATIONS) or r["tables"]["relations"] != sorted(CP.RELATIONS))
        chk(f"mutation « {nom} » → rouge ({len(vus)} phrase(s){', la table aussi' if table else ''})", present and (bool(vus) or table),
            r.get("erreur"))

print(f"\nRÉSULTAT : {len(OK)} OK, {len(KO)} échec(s)")
sys.exit(1 if KO else 0)
