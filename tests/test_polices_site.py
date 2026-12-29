# -*- coding: utf-8 -*-
"""La police du site est LIVRÉE avec le site (23/12/2026).

La charte nommait « Inter » sans la servir : un téléphone ou un poste qui ne l'a pas écrivait le site dans sa propre police. Les
contrôles, eux, mesuraient avec Inter, installée sur leur machine — des lignes coupées et des colonnes hors de leur boîte que
personne ne voyait ici. Ce que tient cette suite :
- chaque règle ``@font-face`` de la charte vise un fichier du site, dont le nom porte l'empreinte du contenu ; aucun fichier en
  trop, aucune adresse d'un tiers ; la licence est publiée ; l'adresse se garde un an (_headers) ;
- chaque graisse, droite ou italique, que les feuilles et les dessins emploient tombe dans UNE règle (sinon le navigateur
  la fabrique, avec d'autres largeurs) ;
- chaque signe que le code écrit est dans les blocs de l'outil, ou dans la liste des signes qu'Inter ne porte pas.
Le navigateur, lui, contrôle que la page s'écrit bien avec ces fichiers (verifier_site.js, « la police que le site sert »).

    /usr/bin/python3.12 tests/test_polices_site.py
"""
import hashlib
import importlib.util
import os
import re
import sys

import feuilles_ecran as FE

RACINE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
WEB = os.path.join(RACINE, "site", "web")
OK = KO = 0


def chk(nom, cond, info=""):
    global OK, KO
    if cond:
        OK += 1
        print(f"  OK  {nom}")
    else:
        KO += 1
        print(f"  KO  {nom}  {str(info)[:600]}")


def lire(*chemin):
    with open(os.path.join(*chemin), encoding="utf-8") as f:
        return f.read()


_spec = importlib.util.spec_from_file_location("polices", os.path.join(WEB, "outils", "polices.py"))
PO = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(PO)
CHARTE = lire(WEB, "css", "charte.css")


# ------------------------------------------------------------------ 1. les fichiers et leurs règles
def regles(css):
    """[(famille, style, (min, max) des graisses, adresse, texte de la règle)] : les ``@font-face`` d'une feuille."""
    out = []
    for r in re.findall(r"@font-face\s*\{(.*?)\}", css, re.S):
        p = {k.strip(): v.strip() for k, _, v in (d.partition(":") for d in re.sub(r'url\("[^"]*"\)', lambda m: m.group(0).replace(";", "%3B"), r).split(";")) if v}
        g = [int(x) for x in p["font-weight"].split()]
        out.append((p["font-family"].strip('"'), p.get("font-style", "normal"), (g[0], g[-1]), re.findall(r'url\("([^"]+)"\)', p["src"]), r))
    return out


def fautes_fichiers(css, dossier, noms):
    f = []
    R = regles(css)
    if not R:
        return ["aucune règle @font-face"]
    vises = []
    for famille, style, _g, urls, texte in R:
        if len(urls) != 1 or not re.fullmatch(r"\.\./polices/[a-z0-9-]+\.[0-9a-f]{10}\.woff2", urls[0]):
            f.append(f"{famille} {style} : adresse {urls}")
            continue
        nom = urls[0].rsplit("/", 1)[-1]
        vises.append(nom)
        chemin = os.path.join(dossier, nom)
        if not os.path.isfile(chemin):
            f.append(f"{nom} : absent")
            continue
        with open(chemin, "rb") as fh:
            octets = fh.read()
        if octets[:4] != b"wOF2":
            f.append(f"{nom} : pas un woff2")
        if hashlib.sha256(octets).hexdigest()[:10] != nom.split(".")[1]:
            f.append(f"{nom} : l'empreinte du nom n'est pas celle du fichier (un navigateur garderait l'ancien un an)")
        if len(octets) > 80 * 1024:
            f.append(f"{nom} : {len(octets) // 1024} ko (80 au plus)")
        if "font-display: swap" not in texte:
            f.append(f"{nom} : sans « swap », le texte resterait invisible pendant le chargement")
    f += [f"{n} : visé deux fois" for n in set(vises) if vises.count(n) > 1]
    f += [f"{n} : publié, jamais visé" for n in noms if n.endswith(".woff2") and n not in vises]
    return f


DOSSIER = os.path.join(WEB, "polices")
NOMS = sorted(os.listdir(DOSSIER))
_f = fautes_fichiers(CHARTE, DOSSIER, NOMS)
chk(f"les {len(regles(CHARTE))} règles de la charte visent chacune un fichier du site, au nom porteur de son empreinte ; aucun fichier en trop", not _f, _f)
# (le contrôle « css/charte.css (publiée) porte les mêmes règles que la charte des maquettes » est parti le 28/12/2026 avec
#  la copie : la charte lue ici EST celle que le site publie)
chk("les règles viennent de l'outil : mêmes familles, styles et graisses que FICHES, dans l'ordre",
    [(a, b, " ".join(map(str, sorted({*g})))) for a, b, g, _u, _t in regles(CHARTE)] == [(fam, st, " ".join(map(str, sorted({int(x) for x in g.split()})))) for fam, _s, _n, g, st in PO.FICHES])
_lic = lire(DOSSIER, "LICENCE-Inter.txt")
chk("la licence de la police est publiée avec elle (OFL 1.1, son auteur, la réduction dite) et nommée dans LICENCES.md",
    "SIL OPEN FONT LICENSE Version 1.1" in _lic and "The Inter Project Authors" in _lic and "subset" in _lic and "PERMISSION & CONDITIONS" in _lic
    and "polices/LICENCE-Inter.txt" in lire(WEB, "LICENCES.md"))
_h = lire(WEB, "_headers")
chk("_headers garde /polices/* un an (l'adresse change avec le contenu) ; la politique du site suffit (default-src 'self', aucune police d'un tiers)",
    re.search(r"^/polices/\*\n  Cache-Control: public, max-age=31536000, immutable$", _h, re.M) and "default-src 'self'" in _h and "font-src" not in _h)
_css = {}
for d, _ds, fs in os.walk(os.path.join(WEB, "css")):
    for nom in fs:
        if nom.endswith(".css"):
            _css[os.path.relpath(os.path.join(d, nom), WEB).replace(os.sep, "/")] = lire(d, nom)
chk("aucune feuille ne charge une police ni une feuille d'ailleurs", not [n for n, t in _css.items() if re.search(r"@import|url\(\s*['\"]?https?:", t)])
_REGLE_SVG = re.compile(r"^svg text, svg tspan \{ font-family: var\(--font\) !important; \}$", re.M)
chk("chaque texte d'un dessin s'écrit dans la police du site, quelle que soit celle que le dessin nomme (« system-ui », celle de la note)",
    len(_REGLE_SVG.findall(CHARTE)) == 1 and re.search(r'^  --font: "Inter",', CHARTE, re.M) and re.search(r'^  --font-display: "Inter Display",', CHARTE, re.M))
chk("la construction à part (--dossier) emporte le dossier des polices", '"polices"' in re.search(r"^FIXES = .*$", lire(WEB, "construire.py"), re.M).group(0))


# ------------------------------------------------------------------ 2. les graisses employées
def graisses(textes):
    """Les graisses écrites dans des feuilles ou des dessins : « font-weight: 650 », « font: 600 12px … », « font-weight="700" ».
    Une feuille se donne APPLIQUÉE (``feuilles_ecran.appliquee``) : écrite « font-weight: var(--g-fort) », elle ne montre pas sa graisse."""
    g = set()
    for t in textes:
        t = re.sub(r"@font-face\s*\{.*?\}", "", t, flags=re.S)
        g |= {int(x) for x in re.findall(r"font-weight[=:]\s*[\"']?(\d{3})\b", t)}
        g |= {int(x) for x in re.findall(r"font:\s*(?:italic\s+)?(\d{3})\s", t)}
        g |= {{"bold": 700, "normal": 400}[x] for x in re.findall(r"font-weight[=:]\s*[\"']?(bold|normal)\b", t)}
    return g


def fautes_graisses(R, g):
    f = []
    for famille, style, demandees in (("Inter", "normal", g), ("Inter", "italic", {x for x in g if x <= 799}), ("Inter Display", "normal", {x for x in g if x >= 600})):
        for x in sorted(demandees):
            n = sum(a == famille and s == style and lo <= x <= hi for a, s, (lo, hi), _u, _t in R)
            if n != 1:
                f.append(f"{famille} {style} {x} : {n} règle(s)")
    return f


_py = []
for d, ds, fs in os.walk(RACINE):
    rel = os.path.relpath(d, RACINE).replace(os.sep, "/")
    ds[:] = [x for x in ds if not x.startswith(".") and x not in ("__pycache__", "vendor", "modules_streamlit")]
    if rel.split("/")[0] in ("tests", "docs", "tools", "outils", "modules", "ndc_pdf") or rel.startswith("site/maquettes"):
        ds[:] = []
        continue
    _py += [os.path.join(d, n) for n in fs if n.endswith((".py", ".js")) and not n.startswith("verifier_")]
_textes = {os.path.relpath(p, RACINE).replace(os.sep, "/"): lire(p) for p in _py}
# (28/12/2026, la charte en jetons — la comptabilité des contrôles a TROUVÉ) depuis que les feuilles écrivent le NOM d'un jeton,
# ce relevé, fait sur leur texte, ne voyait plus que 8 graisses sur 10 et le contrôle restait vert. Les feuilles se lisent donc
# telles que le navigateur les applique ; le contrôle qui suit et sa mutation rougissent si on revient au texte brut.
_appliquees = [FE.appliquee(t) for t in _css.values()]
_g_jetons = {int(v) for k, v in FE.JETONS.items() if k.startswith("--g-")}
chk(f"le relevé des graisses voit celles que les feuilles écrivent par un JETON de la charte ({len(_g_jetons)} jetons « --g- »)",
    len(_g_jetons) >= 5 and _g_jetons <= graisses(_appliquees), sorted(_g_jetons - graisses(_appliquees)))
_G = graisses(_appliquees + [t for n, t in _textes.items() if n.startswith(("api_web/", "acier/", "beton/", "bois/", "plancher/", "rdm/", "site/web/js/"))])
_f = fautes_graisses(regles(CHARTE), _G)
chk(f"chaque graisse employée ({', '.join(map(str, sorted(_G)))}) tombe dans une règle, et une seule", len(_G) >= 6 and not _f, _f)

# ------------------------------------------------------------------ 3. les signes
# Ce qu'Inter 4.000 ne porte pas (relevé le 23/12/2026) : la police de l'appareil les écrit, comme avant. Un signe neuf qui n'est
# ni dans les blocs ni ici se choisit : l'ajouter aux BLOCS (et relancer l'outil), ou l'écrire ici si Inter ne l'a pas. Les trois
# premiers ne s'écrivent jamais à l'écran : des repères du code (la marque d'ordre d'un fichier, les bornes des accents combinants).
HORS_INTER = set("\ufeff\u036f\u1fff" "Ͱᵀ\u2060\u2063↦↶↷⇄∇∈∓∘∠∣∥∩∬∮≡⊆⊙⊥⋯⌀⌈⌉⌊⌋⌐⌒⑩⑪⑫⑬⑭⑮⑯⑰⑱⑲⑳ⓘ─┼▨▬▸▾◉◠⛔✅✕❌❔➕➖⟨⟩⧉⬅⬇\ufe0f＋🏠💾📂📄📋📥🔄🔒🔓🔴🗑")


def fautes_signes(textes, blocs):
    f = {}
    for n, t in textes.items():
        for c in set(t):
            o = ord(c)
            if o > 0x7E and c not in HORS_INTER and not any(a <= o <= b for a, b in blocs):
                f.setdefault(f"{c} U+{o:04X}", n)
    return f


_ecran = {n: t for n, t in {**_textes, **{f"site/web/{k}": v for k, v in _css.items()}}.items() if "/" in n}      # hors des scripts de la racine
_f = fautes_signes(_ecran, PO.BLOCS)
chk(f"chaque signe du code ({len(_ecran)} fichiers) est dans les blocs de la police, ou dans la liste de ce qu'elle ne porte pas", not _f, _f)

# ------------------------------------------------------------------ mutations
MUT = {
    "une adresse d'un tiers": lambda: fautes_fichiers(CHARTE.replace("../polices/inter-400.", "https://fonts.example/inter-400.", 1), DOSSIER, NOMS),
    "un fichier manquant": lambda: fautes_fichiers(re.sub(r"inter-600\.[0-9a-f]{10}", "inter-600.0123456789", CHARTE, count=1), DOSSIER, NOMS),
    "un fichier publié que rien ne vise": lambda: fautes_fichiers(CHARTE, DOSSIER, NOMS + ["ancien.0123456789.woff2"]),
    "« swap » retiré": lambda: fautes_fichiers(CHARTE.replace(" font-display: swap;", "", 1), DOSSIER, NOMS),
    "la charte sans ses règles": lambda: fautes_fichiers(re.sub(r"@font-face\s*\{.*?\}", "", CHARTE, flags=re.S), DOSSIER, NOMS),
    "une graisse sans règle (900 italique absente, 350)": lambda: fautes_graisses(regles(CHARTE), _G | {350}),
    "une règle de moins (le gras)": lambda: fautes_graisses([r for r in regles(CHARTE) if r[2] != (650, 799)], _G),
    "les feuilles lues sans leurs jetons (le relevé perd des graisses)": lambda: _g_jetons - graisses(list(_css.values())),
    "un signe neuf hors des blocs": lambda: fautes_signes({"x.py": "Ж ≤ 3"}, PO.BLOCS),
    "un bloc oublié (le grec)": lambda: fautes_signes({"x.py": "σ ≤ f"}, [b for b in PO.BLOCS if b[0] != 0x370]),
}
for nom, fait in MUT.items():
    chk(f"mutation rougit : {nom}", bool(fait()))

print(f"\nRÉSULTAT : {OK} OK, {KO} échec(s)")
sys.exit(1 if KO else 0)
