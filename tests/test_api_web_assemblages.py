# -*- coding: utf-8 -*-
"""Le module « Assemblages métalliques » du site (api_web/assemblages.py et ses aides par famille) : ce que l'écran du
site calcule et affiche est ce que calcule l'écran Streamlit. Chaque contrôle rougit si l'on retire ce qu'il protège.

  1. Le registre : MODULE / PAGE, les sept configurations dans l'ordre du registre des assemblages, chacune calcule.
  2. Les copies NOMMÉES de l'écran Streamlit (le site ne peut pas importer ses fichiers d'écran, qui chargent
     streamlit) : valeur_widget = carte.valeur_widget, les dimensions provisoires = ecran_saisie.DIMENSIONS, les
     listes « non revérifiés » = ecran_resultats.NON_REVERIFIES, les « paramètres retenus » et le « détail de la
     solution retenue » = ce que _parametres_retenus et onglet_predim ÉCRIVENT (rejoués avec un faux « st »).
  3. La parité du calcul (fichier → saisies → moteur), sans écran, sur plusieurs centaines de jeux : les jeux de
     référence (tests/ref_*.json), les exemples publiés, et des tirages au hasard (profilés du catalogue ou
     personnalisés, dimensions vides, textes « 12,5 », options inconnues, prédimensionnement). Le chemin de l'écran
     Streamlit (carte.valeur_widget → carte.dimensions_vides → carte.provisoire → compute) et celui du site
     (normaliser → calculer) donnent la MÊME empreinte : chaque vérification (E_d, R_d, η, active, vérifiée), les
     alertes, les pinces, le statut — au bit près (repr des flottants).
  4. L'écran Streamlit LUI-MÊME (AppTest, l'application réelle) : pour les trois attaches poutre–poutre, des jeux
     chargés dans son état comme le fait « Ouvrir » ; le résultat qu'il calcule (``_fpl_R``, ``_asm_R``,
     ``_pab_R``) a l'empreinte de celui du site.
  5. Ce que le site AFFICHE = le moteur : verdict, une ligne par pièce (taux de synthese.taux_par_element), les
     E_d / R_d de chaque vérification dans sa fenêtre, les dessins (SVG identiques à ceux des schémas du moteur),
     la note texte, la méthode, la validation (benchmark rejoué).
  6. La saisie : une valeur acceptée est celle du widget ; une saisie que Streamlit ramène EN SILENCE à une valeur
     fausse (rangées 2,4 → 2, γ_M2 = 0, V_Ed vide → 0, épaisseur négative) est REFUSÉE avec un message, et
     l'assemblage reste intact. Le moteur fait bien ce que le refus évite (contrôle du défaut lui-même).
  7. La note : ajouter, copier, supprimer (jamais le dernier), ouvrir ; le menu Configuration ; le résumé de la note.
  8. Les sélecteurs (boulon, profilés, cornière, solutions du prédimensionnement) : triés, retenu ✓, optimal ★,
     taux recalculés par le moteur ; un choix change les saisies comme l'écran Streamlit.
  9. Échappement : un texte saisi n'entre jamais brut dans un fragment.
 10. Mutations : le comparateur de parité ROUGIT si l'on abîme valeur_widget ou les dimensions provisoires.
 11. Pureté : le module se charge et calcule dans un sous-processus où streamlit, pandas, reportlab, matplotlib,
     scipy, PIL, fitz sont REFUSÉS — c'est le chemin du navigateur.

    /usr/bin/python3.12 tests/test_api_web_assemblages.py        (streamlit requis pour 2 et 4)
"""
import collections
import contextlib
import copy
import html
import io
import json
import logging
import os
import random
import math
import re
import subprocess
import sys

RACINE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.chdir(RACINE)
sys.path.insert(0, RACINE)
sys.path.insert(0, os.path.join(RACINE, "tests"))

from acier import registre as RG  # noqa: E402
from acier.bibliotheques import DB, PERSO  # noqa: E402
from acier.assemblages import corrections as CO  # noqa: E402
import compositions_dessin as CD  # noqa: E402
from api_web import assemblages as A  # noqa: E402
from api_web import assemblages_poutre as PP  # noqa: E402
from api_web import commun as C  # noqa: E402
from api_web import dessin_formats as DF  # noqa: E402
from api_web import dessin_kit as DK  # noqa: E402
from acier import projet as PJ_  # noqa: E402

OK, KO = [], []
TIRAGES = int(os.environ.get("TIRAGES", "70"))       # jeux tirés au hasard par configuration (partie 3)
CAS_ECRAN = int(os.environ.get("CAS_ECRAN", "12"))   # jeux rejoués dans l'écran Streamlit (partie 4)



def eta_tete(R):
    """Le taux de TÊTE attendu : le η max du moteur (celui de l'écran Streamlit), porté au rapport de la pire pince
    NON conforme quand il est plus grand (07/11/2026 : un boulon trop gros pour la platine montrait « 52 % » rouge
    sans dire pourquoi ; le moteur qui trouve la géométrie non valide ne calcule plus ce qui en dépend). « Vérifié
    sous réserve » ne s'écrit plus que sous un verdict vérifié, comme dans l'écran Streamlit."""
    eta = R.eta_max
    ko = [x for x in (R.get("dist") or []) if not x.ok]
    if ko and isinstance(eta, (int, float)) and math.isfinite(eta):
        eta = max(eta, max(A._taux_distance(x) for x in ko))
    return eta


def geometrie_gouverne(R):
    """La tête nomme la GÉOMÉTRIE (et la ligne « Géométrie » est marquée gouvernante) : une pince non conforme dont le
    rapport atteint le η du moteur, ou, sans pince en cause, une alerte bloquante quand le moteur reste sous 100 %."""
    if R.get("dist_ok", True) and R.get("geo_ok", True):
        return False
    g = R.get("gov")
    eta = A.eta_vu(R.eta_max, g.ok if g is not None else bool(R.verified))
    if not (isinstance(eta, (int, float)) and math.isfinite(eta)):
        return False
    ko = [x for x in (R.get("dist") or []) if not x.ok]
    if ko:
        return max(A._taux_distance(x) for x in ko) >= eta
    return eta <= 1 and any(a.block for a in R.alerts)

def chk(nom, cond, info=""):
    (OK if cond else KO).append((nom, info))
    print(("OK   " if cond else "ÉCHEC ") + nom + (f"   [{str(info)[:300]}]" if info and not cond else ""))


POUTRE_POUTRE = {"plat_ame": "acier.assemblages.poutre_poutre.plat_ame",
                 "doubles_cornieres": "acier.assemblages.poutre_poutre.doubles_cornieres",
                 "platine_about": "acier.assemblages.poutre_poutre.platine_about"}
TOUS = dict(POUTRE_POUTRE, plat_ame_poteau="acier.assemblages.poutre_poteau.plat_ame_poteau",
            doubles_cornieres_poteau="acier.assemblages.poutre_poteau.doubles_cornieres_poteau",
            platine_about_poteau="acier.assemblages.poutre_poteau.platine_about_poteau",
            platine_beton="acier.assemblages.pied_poteau.platine_beton")
PREFIXES = {"plat_ame": "fpl_", "doubles_cornieres": "asm_", "platine_about": "pab_"}


def ecran(cle, nom):
    """Un fichier d'écran Streamlit d'une configuration (ecran_saisie, ecran_resultats, interface)."""
    import importlib
    return importlib.import_module(f"{TOUS[cle]}.{nom}")


def etat_de(cle, values=None, **el):
    e = A.nouvel_etat()
    A.modifier(e, ["type"], cle)
    if values is not None:
        e = A.normaliser({"assemblages": [dict({"type": cle, "values": values}, **el)], "actif": 0})
    return e


def r_de(e):
    el = A._actif(e)
    return A.calculer(A._cfg(el), el)[0]


# ------------------------------------------------------------------ l'empreinte d'un résultat
def _x(v):
    return repr(v) if isinstance(v, float) else v


def empreinte(R):
    """Tout ce que l'écran montre d'un résultat, flottants en repr (égalité AU BIT)."""
    if R is None:
        return None
    d = {"eta_max": _x(R.eta_max), "verified": R.verified, "statut": R.statut, "geo_ok": R.get("geo_ok"),
         "dist_ok": R.get("dist_ok"), "gov": R.gov.label if R.gov else None, "pred": R.get("pred"),
         "reserve": R.get("reserve"), "boulon": R.get("boulon")}
    d["checks"] = [(c.grp, c.key, c.label, bool(c.active), bool(c.ok), _x(c.eta), _x(c.Ed), _x(c.Rd)) for c in R.checks]
    d["alerts"] = [(a.id, bool(a.block)) for a in R.alerts]
    d["dist"] = [(x.lab, _x(x.val), _x(x.min), _x(x.max), bool(x.ok)) for x in (R.get("dist") or [])]
    return d


def _html_esc(x):
    return html.escape(str(x))


def ecarts(a, b, chemin="", out=None):
    out = [] if out is None else out
    if isinstance(a, dict) and isinstance(b, dict):
        for k in sorted(set(a) | set(b), key=str):
            ecarts(a.get(k), b.get(k), f"{chemin}.{k}", out)
    elif isinstance(a, (list, tuple)) and isinstance(b, (list, tuple)):
        if len(a) != len(b):
            out.append((chemin, f"longueur {len(a)} ≠ {len(b)}"))
        for i, (x, y) in enumerate(zip(a, b)):
            ecarts(x, y, f"{chemin}[{i}]", out)
    elif a != b:
        out.append((chemin, a, b))
    return out


# ------------------------------------------------------------------ les jeux de saisies
def tirage(cle, rng):
    """Un jeu de saisies BRUT (comme un fichier) : défauts perturbés, profilés du catalogue ou personnalisés, textes à
    virgule, valeurs vides, options inconnues, prédimensionnement."""
    cfg = A.CONFIGS[cle]
    E = cfg.E
    d = E.defaults()
    if cle == "doubles_cornieres":
        import alea_double_corniere as ADC
        d.update(ADC.tirage(rng))
    for k, f in E.CHAMPS.items():
        if k in cfg.listes or k.startswith("id_"):
            continue
        r = rng.random()
        if f["t"] == "s" and r < 0.22:
            d[k] = rng.choice(list(f["o"]))
        elif f["t"] == "n" and isinstance(d.get(k), (int, float)) and r < 0.30:
            x = d[k] * rng.choice([0.5, 0.75, 0.9, 1.1, 1.25, 1.6, 2.0])
            d[k] = round(x, rng.choice([0, 1])) if abs(x) > 2 else round(x, 2)
            if rng.random() < 0.15:
                d[k] = str(d[k]).replace(".", ",")              # un fichier écrit à la française
    if rng.random() < 0.15 and "prof_S" in d:
        d["prof_S"] = PERSO
        if rng.random() < 0.5:                                    # dimensions vides : vérification suspendue
            for x in ("hS_u", "bS_u", "twS_u", "tfS_u"):
                d[x] = None
        else:
            p = rng.choice(DB["profils"])
            d.update(hS_u=p["h"], bS_u=p["b"], twS_u=p["tw"], tfS_u=p["tf"], rS_u=p["r"])
    if rng.random() < 0.05:
        d["boulon_u"] = "M99"                                     # option inconnue : la première de la liste
    if rng.random() < 0.05 and "V_Ed" in d:
        d["V_Ed"] = None                                          # vide : le moteur prend 0
    if "mode_calc" in d and rng.random() < 0.2:
        d["mode_calc"] = E.MODE_PREDIM if hasattr(E, "MODE_PREDIM") else d["mode_calc"]
    return d


def jeux(cle, n, graine=1):
    """Les jeux d'une configuration : défauts, exemples publiés, cas de référence du dépôt, puis tirages."""
    cfg = A.CONFIGS[cle]
    out = [("défaut", {})]
    for b in (getattr(cfg.bench, "BENCH", None) or []):
        out.append((f"exemple {b['id']}", copy.deepcopy(b["inp"])))
    ref = {"plat_ame": "ref_plat_ame.json", "platine_about": "ref_platine_about.json", "doubles_cornieres_poteau": "ref_dcc.json",
           "plat_ame_poteau": "ref_fpc.json", "platine_about_poteau": "ref_pac.json"}.get(cle)
    if ref:
        with open(os.path.join(RACINE, "tests", ref), encoding="utf-8") as fh:
            for nom, x in json.load(fh).items():
                if isinstance(x, dict) and isinstance(x.get("inp"), dict):
                    out.append((f"réf. {nom}", x["inp"]))
    rng = random.Random(f"{cle}-{graine}")
    out += [(f"tirage {i}", tirage(cle, rng)) for i in range(n)]
    return out


# ------------------------------------------------------------------ le chemin de l'écran Streamlit, sans écran
def chemin_streamlit(cle, src):
    """Ce que fait l'écran Streamlit d'un fichier : entrees.charger_json, chaque clé par carte.valeur_widget
    (ecrire_entrees), puis interface.show : carte.dimensions_vides, carte.provisoire, compute."""
    from acier.assemblages import carte as kit
    es = ecran(cle, "ecran_saisie")
    cfg = A.CONFIGS[cle]
    D = es.description(cfg.E.charger_json(src)) if hasattr(es, "description") else es.D
    brut = cfg.E.charger_json(src)
    compute = ecran(cle, "interface").compute                    # le calcul que l'écran appelle, importé par lui
    u = {k: kit.valeur_widget(D, k, brut.get(k)) for k in cfg.E.CLES if k not in cfg.listes}
    for k in cfg.listes:
        u[k] = brut.get(k)
    # (25/11/2026) le site n'a plus de MODE prédimensionnement (les propositions s'ouvrent du résultat) : une note
    # enregistrée dans ce mode y est relue avec la proposition du moteur RECOPIÉE (``assemblages.sans_mode_predim``) —
    # ce que fait le bouton « Appliquer » de l'onglet Prédim de l'écran Streamlit (``moteur.apply_solution``)
    if cfg.predim and getattr(cfg.E, "mode_predim", lambda u: False)(u):
        try:
            vides_ = kit.dimensions_vides(D, u)
            pd = compute(kit.provisoire(D, u) if vides_ else u).get("pd")
        except Exception:  # noqa: BLE001
            pd = None
        if pd is not None and pd.get("pick") is not None and pd.pick.get("prop"):
            b2 = cfg.E.charger_json(cfg.predim["moteur"].apply_solution(u, pd.pick))
            u = {k: (b2.get(k) if k in cfg.listes else kit.valeur_widget(D, k, b2.get(k))) for k in u}
        else:
            u = dict(u, mode_calc=cfg.E.MODE_VERIF)
    vides = kit.dimensions_vides(D, u)
    try:
        R = compute(kit.provisoire(D, u) if vides else u)
        err = None
    except Exception as e:  # noqa: BLE001
        R, err = None, type(e).__name__
    return u, sorted(vides), R, err


def en_predim(cle, src):
    """La note ``src`` est-elle enregistrée en mode prédimensionnement ? (L'écran Streamlit y reste ; le site l'en sort.)"""
    cfg = A.CONFIGS[cle]
    return bool(cfg.predim) and getattr(cfg.E, "mode_predim", lambda u: False)(cfg.E.charger_json(src))


def chemin_site(cle, src, mod=A):
    try:
        e = mod.normaliser({"assemblages": [{"type": cle, "values": src}], "actif": 0})
    except ValueError as x:
        return None, None, None, f"refus : {x}"
    el = e["assemblages"][0]
    R, vides, err = mod.calculer(mod.CONFIGS[cle], el)
    return el["values"], sorted(vides), R, (err.split(" :")[0] if err else None)


def comparer_parite(cle, cas, mod=A):
    """Les écarts entre le chemin de l'écran Streamlit et celui du site, sur une liste de jeux."""
    out = []
    for nom, src in cas:
        u1, v1, R1, e1 = chemin_streamlit(cle, src)
        u2, v2, R2, e2 = chemin_site(cle, src, mod)
        if u2 is None:
            out.append((nom, "le site refuse le fichier", e2))
            continue
        du = [k for k in u1 if k not in A.CONFIGS[cle].listes and _x(u1[k]) != _x(u2.get(k))]
        if du:
            out.append((nom, "saisies", [(k, u1[k], u2.get(k)) for k in du[:3]]))
        if v1 != v2:
            out.append((nom, "dimensions vides", v1, v2))
        if e1 != e2:
            out.append((nom, "erreur", e1, e2))
        d = ecarts(empreinte(R1), empreinte(R2))
        if d:
            out.append((nom, "résultat", d[:3]))
    return out


# =====================================================================================================================
print("=== 1. Le registre et les sept configurations ===")
from api_web import registre as REG  # noqa: E402

chk("MODULE = « assemblages », PAGE = « assemblages », le module est au registre du site",
    A.MODULE == "assemblages" and A.PAGE == "assemblages" and "assemblages" in REG.cles() and REG.module("assemblages") is A,
    REG.cles())
ids = [a.id for f in RG.FAMILLES for a in f.assemblages if a.disponible]
# (03/12/2026, le harnais SUIT : le site porte une HUITIÈME configuration, le joint par éclisses, qui n'a pas d'écran
#  Streamlit — ``registre.SITE``, rangée à la suite de sa famille ; tests/test_api_web_eclisses.py est sa suite)
ids_site = [a.id for f in RG.familles_site() for a in f.assemblages if a.disponible or a.etat == "site"]
chk("les sept configurations du registre des assemblages, dans son ordre (familles, puis attaches) — et, sur le site seul, le joint par éclisses à la suite de sa famille",
    A.ordre() == ids_site and len(ids) == 7 and [c for c in A.ordre() if c not in ids] == ["eclisses"]
    and [c for c in A.ordre() if c in ids] == ids, (A.ordre(), ids))
chk("les fichiers d'aide n'ont pas de MODULE (un seul module au registre du site)",
    not any(hasattr(m, "MODULE") for m in (PP, sys.modules["api_web.assemblages_poteau"], sys.modules["api_web.assemblages_pied"])))
for cle in A.ordre():
    e = etat_de(cle)
    r = A.resultat(e)
    cfg = A.CONFIGS[cle]
    R = r_de(e)
    dessins = [v for v in r["vues"] if v["svg"].lstrip().startswith("<svg")]
    chk(f"{cle} : la note neuve se calcule, le résumé est celui du moteur, au moins trois dessins SVG",
        R is not None and r["resume"]["taux"] == A.taux(R.eta_max) and len(dessins) >= 3
        and r["resume"]["niveau"] == A.niveau_R(R), (r["resume"], len(dessins)))

# =====================================================================================================================
print("\n=== 2. Les copies nommées de l'écran Streamlit ===")
from acier.assemblages import carte as KIT  # noqa: E402

rng = random.Random(7)
ecarts_vw = []
for cle in TOUS:
    es = ecran(cle, "ecran_saisie")
    D = es.D
    cfg = A.CONFIGS[cle]
    for k, f in cfg.E.CHAMPS.items():
        essais = [None, "", " ", "abc", "12,5", "1e3", 0, -3, 7.25, "7", True, "Oui", "Non", "nan"]
        if f["t"] == "s":
            essais += list(f["o"]) + ["inconnue", 2, 2.0, "2.0"]
        for v in essais + [rng.uniform(-100, 1000) for _ in range(3)]:
            a, b = KIT.valeur_widget(D, k, v), A.valeur_widget(cfg, k, v)
            if _x(a) != _x(b):
                ecarts_vw.append((cle, k, v, a, b))
chk("valeur_widget du site = carte.valeur_widget de l'écran Streamlit (7 configurations, chaque champ, 20 saisies)",
    not ecarts_vw, ecarts_vw[:4])
for cle in TOUS:
    chk(f"{cle} : les dimensions provisoires = ecran_saisie.DIMENSIONS", A.CONFIGS[cle].dimensions == ecran(cle, "ecran_saisie").D.DIMENSIONS,
        (A.CONFIGS[cle].dimensions, ecran(cle, "ecran_saisie").D.DIMENSIONS))
diff_neuf = []
for cle in TOUS:
    es = ecran(cle, "ecran_saisie")
    cfg = A.CONFIGS[cle]
    creer = {k: es.valeur_widget(k, v) for k, v in cfg.E.defaults().items()}      # projet_ui.creer
    creer["id_rep"] = "A1"
    neuf = A.nouvel_assemblage(cle, "A1")["values"]
    d = [k for k in creer if k not in cfg.listes and _x(creer[k]) != _x(neuf[k])]
    R1 = ecran(cle, "interface").compute(creer)
    R2 = A.calculer(cfg, {"values": neuf})[0]
    if d or ecarts(empreinte(R1), empreinte(R2)):
        diff_neuf.append((cle, d[:3], ecarts(empreinte(R1), empreinte(R2))[:2]))
chk("un assemblage neuf = « Créer » de la page projet Streamlit (projet_ui.creer : defaults() mis en forme des widgets), "
    "7 configurations, même résultat — le pied de poteau neuf s'ouvre sur le calcul à la main", not diff_neuf, diff_neuf)
for cle, copie in (("plat_ame", PP.NON_REVERIFIES_PA), ("doubles_cornieres", PP.NON_REVERIFIES_DC), ("platine_about", PP.NON_REVERIFIES_PB)):
    chk(f"{cle} : « non revérifiés » = ecran_resultats.NON_REVERIFIES", tuple(copie) == tuple(ecran(cle, "ecran_resultats").NON_REVERIFIES))
    chk(f"{cle} : visserie par défaut = entrees.VISSERIE_DEFAUT", A.VISSERIE_DEFAUT == A.CONFIGS[cle].E.VISSERIE_DEFAUT)


class FauxSt:
    """Un « st » qui enregistre au lieu d'afficher (les tableaux arrivent par tableau_md, remplacé)."""

    def __init__(self):
        self.tables, self.textes = [], []

    def markdown(self, x="", *a, **k):
        (self.tables if isinstance(x, tuple) else self.textes).append(x)

    caption = markdown

    def columns(self, spec, **k):
        return [self] * (spec if isinstance(spec, int) else len(spec))

    def container(self, *a, **k):
        return self

    expander = container

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False

    def button(self, *a, **k):
        return False

    def __getattr__(self, nom):
        return lambda *a, **k: None


@contextlib.contextmanager
def faux_st(ER):
    """ecran_resultats avec un faux « st », tableau_md qui rend ses lignes, bloc_alerte muet."""
    fs = FauxSt()
    avant = (ER.st, ER.tableau_md, getattr(ER, "bloc_alerte", None))
    ER.st = fs
    ER.tableau_md = lambda h, rows, **k: ("TAB", tuple(h), [[str(x) for x in r] for r in rows])
    ER.bloc_alerte = lambda *a, **k: None
    try:
        yield fs
    finally:
        ER.st, ER.tableau_md, ER.bloc_alerte = avant


ecarts_par, n_par = [], 0
for cle in POUTRE_POUTRE:
    ER = ecran(cle, "ecran_resultats")
    cfg = A.CONFIGS[cle]
    for nom, src in jeux(cle, 25, graine=2):
        el = A.normaliser({"assemblages": [{"type": cle, "values": src}]})["assemblages"][0]
        R, vides, err = A.calculer(cfg, el)
        if R is None or vides:
            continue
        with faux_st(ER) as fs:
            ER._parametres_retenus(R)
        ecran_ = [t for t in fs.tables if t[1] == ("Paramètre", "Valeur")][0][2]
        site = [[str(a), str(b)] for a, b in cfg.parametres(R)]
        n_par += 1
        if ecran_ != site:
            ecarts_par.append((cle, nom, ecarts(ecran_, site)[:2]))
import api_web.assemblages_pied as PIED  # noqa: E402
import importlib  # noqa: E402
ecarts_inf, n_inf = [], 0
for nom, src in jeux("platine_beton", 12, graine=3):
    el = A.normaliser({"assemblages": [{"type": "platine_beton", "values": src}]})["assemblages"][0]
    R, vides, err = A.calculer(A.CONFIGS["platine_beton"], el)
    if R is None or vides:
        continue
    manuel = PIED.CA.est_manuel_R(R)
    ER = importlib.import_module(TOUS["platine_beton"] + (".manuel.ecran" if manuel else ".ecran_resultats"))
    fs = FauxSt()
    avant = ER.st
    ER.st = fs
    try:
        ER.information(R)
    finally:
        ER.st = avant
    ecran_ = "".join(fs.textes).replace("en tête de la carte", "(section Assemblage)")
    n_inf += 1
    if ecran_ != PIED.note_information(R):
        ecarts_inf.append((nom, manuel, ecran_[:80], PIED.note_information(R)[:80]))
chk(f"pied de poteau : la phrase d'information = ecran_resultats.information / manuel.ecran.information ({n_inf} résultats, "
    "« en tête de la carte » devient « (section Assemblage) »)", n_inf >= 8 and not ecarts_inf, ecarts_inf[:2])
chk(f"« Paramètres retenus » = ce qu'écrit ecran_resultats._parametres_retenus ({n_par} résultats, trois attaches)",
    n_par > 60 and not ecarts_par, ecarts_par[:2])

# =====================================================================================================================
print("\n=== 3. La parité du calcul : fichier → saisies → moteur (écran Streamlit / site) ===")
logging.disable(logging.CRITICAL)
CAS = {}
total, couverture = 0, {}
for cle in TOUS:
    n = TIRAGES if cle in POUTRE_POUTRE else max(10, TIRAGES // 4)
    CAS[cle] = jeux(cle, n)
    diff = comparer_parite(cle, CAS[cle])
    total += len(CAS[cle])
    # « prédim » : les notes ENREGISTRÉES en mode prédimensionnement (le site les relit avec leur proposition recopiée) ;
    # « en mode prédim » : les calculs du site restés dans ce mode — il ne doit plus y en avoir (25/11/2026)
    etats = {"vérifié": 0, "non vérifié": 0, "à compléter": 0, "erreur": 0, "prédim": 0, "en mode prédim": 0}
    for _nom, src in CAS[cle]:
        _u, v, R, err = chemin_site(cle, src)
        etats["prédim"] += bool(en_predim(cle, src))
        if err:
            etats["erreur"] += 1
        elif v:
            etats["à compléter"] += 1
        elif R is not None:
            etats["vérifié" if R.verified else "non vérifié"] += 1
            etats["en mode prédim"] += bool(R.get("pred"))
    couverture[cle] = etats
    chk(f"{cle} : {len(CAS[cle])} jeux, même empreinte au bit près ({etats})", not diff, diff[:3])
for cle in POUTRE_POUTRE:
    e = couverture[cle]
    chk(f"{cle} : les jeux couvrent vérifié, non vérifié, à compléter et des notes enregistrées en mode prédimensionnement — "
        "que le site relit en vérification (aucun de ses calculs ne reste dans ce mode)",
        all(e[k] > 0 for k in ("vérifié", "non vérifié", "à compléter", "prédim")) and e["en mode prédim"] == 0, e)
print(f"     ({total} jeux comparés)")

# =====================================================================================================================
print("\n=== 4. L'écran Streamlit lui-même (AppTest, l'application réelle) ===")
try:
    from streamlit.testing.v1 import AppTest
except ImportError:                                               # pragma: no cover
    AppTest = None
    chk("streamlit est installé (python3.12)", False)
if AppTest:
    for cle, pre in PREFIXES.items():
        es = ecran(cle, "ecran_saisie")
        cfg = A.CONFIGS[cle]
        at = AppTest.from_file(os.path.join(RACINE, "streamlit_app.py"), default_timeout=240)
        at.session_state["page"] = "Assemblages métalliques"
        with contextlib.redirect_stderr(io.StringIO()):
            at.run()
            at.button(key=f"asm_btn_open_{cle}").click()
            at.run()
        ouvert = not at.exception and at.session_state["asm_courant"] == cle
        chk(f"{cle} : l'écran Streamlit s'ouvre depuis la page projet", ouvert, at.exception)
        if not ouvert:
            continue
        # (sans les notes en mode prédimensionnement : l'écran Streamlit y reste, le site les en sort — leur parité est
        #  celle du bouton « Appliquer », contrôlée plus haut par ``chemin_streamlit``)
        cas = [c for c in CAS[cle] if not en_predim(cle, c[1]) and not chemin_site(cle, c[1])[1]
               and chemin_site(cle, c[1])[3] is None][:CAS_ECRAN]
        diffs, vus = [], 0
        for nom, src in cas:
            brut = cfg.E.charger_json(src)
            for k in cfg.E.CLES:                                  # interface.ecrire_entrees : ce que fait « Ouvrir »
                at.session_state[pre + k] = es.valeur_widget(k, brut.get(k))
            at.session_state[f"_{pre}R"] = None
            with contextlib.redirect_stderr(io.StringIO()):
                at.run()
            R_ecran = at.session_state[f"_{pre}R"]
            R_site = chemin_site(cle, src)[2]
            vus += R_ecran is not None
            d = ecarts(empreinte(R_ecran), empreinte(R_site))
            if d or at.exception:
                diffs.append((nom, d[:3], at.exception))
        chk(f"{cle} : {vus} jeux chargés dans l'écran Streamlit, son résultat a l'empreinte de celui du site",
            vus == len(cas) and len(cas) >= min(CAS_ECRAN, 8) and not diffs, diffs[:2])
        # une saisie au clavier : le widget rend un flottant, le site le même
        at.session_state[pre + "V_Ed"] = 210.0
        with contextlib.redirect_stderr(io.StringIO()):
            at.run()
        e = etat_de(cle, cas[-1][1] if cas else {})
        A.modifier(e, ["v", "V_Ed"], "210")
        chk(f"{cle} : « V_Ed = 210 » saisi au clavier : même résultat à l'écran et sur le site",
            not ecarts(empreinte(at.session_state[f"_{pre}R"]), empreinte(r_de(e))))

# =====================================================================================================================
print("\n=== 5. Ce que le site affiche = le moteur ===")
# (établi compact, 12/11/2026 : le taux est au bout de la PREMIÈRE ligne ; une ligne d'information y dit « hors verdict » en mots)
RX_EL = re.compile(r'<div class="el vc( gov)?" data-calcul="([^"]+)"[^>]*><div class="l1"><b>([^<]+)</b>.*?'
                   r'<span class="(?:pct|et-mot) (\w)"[^>]*>([^<]+)</span></div><div class="l2">')


def _nu(svg):
    """Un dessin sans les attributs de ses groupes : ses formes et ses textes, ceux du moteur."""
    return re.sub(r"<g[^>]*>", "<g>", svg)


def _corps(svg, ident, n="l"):
    """Le dessin sans sa balise d'ouverture ni la marque de sa composition (« asm_plan_l ») : ce qui s'y peint, dans l'ordre."""
    return re.sub(r"^\s*<svg\b[^>]*>", "", _nu(svg), count=1).replace(f"{ident}_{n}", ident)


def _pieces(svg):
    """Les tracés (leur classe, leur chemin) et les textes d'un dessin, sans leur ordre ni leur taille."""
    traces = collections.Counter((m[1] if (m := re.search(r'class="([^"]*)"', avant + apres)) else "", d)
                                 for avant, d, apres in re.findall(r'<path\b([^>]*?)\sd="([^"]+)"([^>]*)>', svg))
    return traces, sorted(CD.textes(svg))


_SEGMENT = re.compile(r"M[-\d.]+ [-\d.]+[LVH][-\d. ]+")         # un tracé d'UN segment


def _renvoi(trace):
    """Le trait de renvoi d'une étiquette écartée de sa place (``acier/etiquettes`` : classe « ext », un seul segment)."""
    return trace[0] == "ext" and bool(_SEGMENT.fullmatch(trace[1]))


def ecarts_dessin(vue, moteur, ident):
    """Ce qui sépare un dessin de l'écran de celui du moteur, feuille par feuille (lot DH, étape 5) — rien : une liste vide.
    Une feuille où le dessin du moteur SE LIT (son plus petit texte y fait 9 px) le montre TEL QUEL, au caractère près, ses noms peints
    après ses traits (``dessin_kit.noms_dessus``). Une feuille où il ne se lit pas le montre REFAIT autour de textes plus grands
    (``dessin_kit.composition``) : les mêmes textes, les mêmes tracés — sauf les traits de renvoi des étiquettes que la passe commune
    écarte de leur place (``acier/etiquettes``) : autour d'un texte plus grand, elle en écarte d'autres, ou plus loin."""
    nus, compos, out = DK.noms_dessus(moteur), CD.compositions(vue), []
    traces, textes = _pieces(moteur)
    for n, places in zip("lme", DF.FEUILLES):
        c, marque = (compos[n], n) if n in compos else (compos["l"], "l")     # (la tablette debout sans composition à elle : celle du PC)
        if DF.taille(nus, places) >= DF.PETIT:
            if _corps(c, ident, marque) != _corps(nus, ident, marque):
                out.append((n, "tel quel"))
            continue
        tr, tx = _pieces(c)
        if tx != textes or not all(map(_renvoi, (traces - tr) + (tr - traces))):
            out.append((n, "refait"))
    return out


for cle in POUTRE_POUTRE:
    cfg = A.CONFIGS[cle]
    M = __import__(f"{TOUS[cle]}.schemas", fromlist=["x"])
    defauts = []
    for nom, src in CAS[cle][:30]:
        e = etat_de(cle, src)
        el = A._actif(e)
        R, vides, err = A.calculer(cfg, el)
        if R is None or vides or A.saisies_refusees(cfg, el["values"]):     # relue « à corriger » : pas de verdict
            continue
        r = A.resultat(e)
        lignes = RX_EL.findall(r["resultat"])
        attendu = [(nom_g, f"{C.pc(A.taux(eta))}{C.NBSP}%") for nom_g, eta, _ok, _p in cfg.S.taux_par_element(R)]
        trouve = [(b, t) for _g, _c, b, _n, t in lignes][:len(attendu)]
        noms = [g for g, *_ in A._groupes(cfg, R)]
        if [t for _, t in trouve] != [t for _, t in attendu] or [b for b, _ in trouve] != [b.replace("'", "&#x27;") for b in noms]:
            defauts.append((nom, "lignes", trouve, attendu))
        # (26/11/2026, le harnais SUIT : plus de gros taux en tête — « dans le module en béton, ça on avait supprimé »)
        # (25/12/2026, lot 3 — la suite SUIT : le même principe jusqu'au bout, une information se lit UNE fois. Le MOT du verdict est dans la
        #  tête, à droite du repère, son taux au survol ; l'en-tête du bloc « Vérifications » ne redit ni l'un ni l'autre — avant, « Conforme ·
        #  80 % » dans la bande et « 80 % » sur la ligne qui gouverne, juste dessous)
        tete_v = re.search(r'<span class="n">Vérifications</span><span class="e">([^<]*)</span>', r["resultat"])
        mot_v = re.search(r'<div class="et-rp mot(?: redit)?"><div class="l"><b>[^<]*</b><span class="vd (\w)" title="([^"]*)"><i>.*?</i>([^<]+)</span></div>',
                          r["resultat"], re.S)
        niv_v = A.niveau_R(R)
        if (tete_v is None or tete_v.group(1) != "" or mot_v is None or (mot_v.group(1), mot_v.group(3)) != C.STATUTS[niv_v]
                or html.unescape(mot_v.group(2)) != f"{C.pc(A.taux(eta_tete(R)))}{C.NBSP}%"
                or "chip xl" in r["resultat"] or 'class="verdict' in r["resultat"]):
            defauts.append((nom, "mot et taux de tête", tete_v and tete_v.group(1), mot_v and mot_v.groups()))
        gov = [x for x in lignes if x[0]]
        att_gov = "Géométrie" if geometrie_gouverne(R) else (R.gov.grp if R.gov is not None else None)
        if att_gov is not None and (len(gov) != 1 or gov[0][2] != C.esc(att_gov)):
            defauts.append((nom, "ligne gouvernante", gov))
        # chaque vérification active : sa ligne (E_d, R_d) dans la fenêtre de sa pièce
        for c in R.checks:
            if c.active:
                ed, rd, un = cfg.S.ed_rd(c)
                fen = r["volets"].split(f'id="ck-{A._slug(c.grp)}"')[1].split('class="flyout')[0]
                if f">{ed}{C.NBSP + un if un else ''}<" not in fen or f">{rd}{C.NBSP + un if un else ''}<" not in fen:      # (un nombre tient à son unité)
                    defauts.append((nom, "fenêtre", c.key, ed, rd))
        # les alertes du moteur, une par message — sauf celles que le bloc « À corriger » dit déjà, avec leurs retouches
        # (26/11/2026, le harnais SUIT : un assemblage non vérifié s'ouvre sur ses défauts de géométrie)
        defs = CO.defauts(R) if not R.verified else []
        dites = {d.alerte.id for d in defs if d.alerte is not None}
        # (lot de clôture du 27/11/2026 : un assemblage « À VÉRIFIER » dit sa raison dans UN message de plus, et pas la
        #  phrase « vérifié sous réserve » — le harnais suit)
        a_verif = bool(R.verified and R.get("a_verifier"))
        if (r["resultat"].count('class="msg') != len([a for a in R.alerts if a.id not in dites]) + a_verif
                + bool(R.get("reserve") and R.verified and not a_verif)
                or r["resultat"].count('class="asm-def"') != len(defs) or R.get("pred")):
            defauts.append((nom, "alertes", len(R.alerts)))
        # les dessins : ceux des schémas du moteur, au caractère près
        opt = M.options_ecran(R, el["cotation"], A._hl(R))
        # (26/11/2026, le harnais SUIT : le dessin se MANIPULE — le kit est rendu avec son interactivité, que
        #  ``dessin_assemblages.manipulable`` traduit ; les FORMES et les textes restent ceux du moteur, au caractère
        #  près — les attributs des groupes sont gardés par tests/test_dessin_assemblages.py)
        opt.interactive, opt.poignees, opt.editables, opt.locked = True, True, el["cotation"] >= 1, None
        vues = {v["cle"]: v for v in r["vues"]}
        # (lot DH, étape 5, 26/12/2026, la suite SUIT : à l'écran, un nom se peint APRÈS tous les traits (``dessin_kit.noms_dessus`` :
        #  l'attache d'une cote passait sur le nombre d'une autre) et un dessin trop petit pour une feuille y est refait autour de
        #  textes de 9 px (``dessin_kit.composition``). Le dessin du moteur reste, au caractère près, celui de chaque feuille où il se
        #  lit ; ailleurs, chaque texte et chaque tracé sont les siens — ``ecarts_dessin``)
        for k, f in (("elevation", M.elevation), ("plan", M.plan), ("droite", M.vue_droite)):
            if separent := ecarts_dessin(vues[k]["svg"], f(R, opt).svg(identifiant=f"asm_{k}"), f"asm_{k}"):
                defauts.append((nom, "dessin", k, separent))
        if list(vues) != ["elevation", "plan", "droite"]:
            defauts.append((nom, "vues", list(vues)))
    chk(f"{cle} : taux de tête, lignes par pièce (taux de synthese.taux_par_element), gouvernante, E_d / R_d de chaque "
        f"vérification dans sa fenêtre, alertes et dessins = le moteur ; la toile ne porte QUE les trois dessins",
        not defauts, defauts[:3])
    e = etat_de(cle)
    r = A.resultat(e)
    vues = {v["cle"]: v for v in r["vues"]}
    # (25/11/2026, le propriétaire : « dans la partie centrale, on devrait juste avoir élévation, plan, droite » — le
    #  harnais SUIT : il cherchait les onglets Prédim, Note, Méthode et Validation)
    chk(f"{cle} : la toile porte Élévation, Plan, Droite — ni Prédim, ni Note, ni Méthode, ni Validation ; l'option « note "
        "texte » a disparu avec son onglet",
        [(v["cle"], v["court"]) for v in r["vues"]] == [("elevation", "Élévation"), ("plan", "Plan"), ("droite", "Droite")]
        and all(v["svg"].lstrip().startswith("<svg") for v in r["vues"]) and "texte_complet" not in A._actif(e)
        and 'data-chemin="texte_complet"' not in r["donnees"]
        and A.modifier(e, ["texte_complet"], True) is not None, [v["cle"] for v in r["vues"]])
    R = r_de(e)
    nr = cfg.non_reverifies
    chk(f"{cle} : ce que la vérification ne couvre PAS (les {len(nr)} « non revérifiés » de l'écran Streamlit) reste écrit, au pied "
        "de chaque fenêtre de calcul — l'onglet Méthode qui les portait est retiré",
        len(nr) >= 4 and r["volets"].count("<b>Non revérifiés ici</b> : " + C.esc(" ; ".join(nr)) + ".") == len(A._groupes(cfg, R)),
        r["volets"].count("Non revérifiés ici"))
    niveaux = []
    for n in (0, 1, 2):
        A.modifier(e, ["cotation"], n)
        niveaux.append(len(A.resultat(e)["vues"][0]["svg"]))
    chk(f"{cle} : les trois niveaux de cotation changent l'élévation (vue simple < édition < complète)",
        niveaux[0] < niveaux[1] <= niveaux[2], niveaux)

# les formules : celles du moteur (formules.textes ou formules.lignes), substituées
for cle in POUTRE_POUTRE:
    cfg = A.CONFIGS[cle]
    e = etat_de(cle)
    R = r_de(e)
    vol = A.resultat(e)["volets"]
    manque = []
    for c in R.checks:
        if not c.active:
            continue
        _aide, lf = cfg.formules(R, c)
        if not lf or lf[-1]["parts"][0] != "η" or lf[-1]["res"] != f"{C.pc(A.taux(c.eta, 1))} %":
            manque.append((c.key, "η"))
        if C.lignes_fx(lf) not in vol:
            manque.append((c.key, "détail"))
    chk(f"{cle} : chaque vérification a son détail « symbole = formule = valeurs = résultat » et sa ligne η", not manque, manque[:4])
R = r_de(etat_de("doubles_cornieres"))
vol = A.resultat(etat_de("doubles_cornieres"))["volets"]
mat = PP.YDC.matrice_cornieres(R)
chk("doubles cornières : la fenêtre Cornières porte la matrice aile A · aile B (E_d / R_d de synthese.matrice_cornieres)",
    "Cornières — aile A / aile B" in vol and all(f"{x['A']['Ed']} / {x['A']['Rd']}" in vol for x in mat if x["A"]))
e = etat_de("platine_beton")
A.modifier(e, ["v", "mode"], A.CONFIGS["platine_beton"].E.CHAMPS["mode"]["o"][1])        # la vérification complète
# (24/12/2026, le harnais SUIT la raideur des tiges : sous Mx = 50, le défaut, le béton d'ancrage passe de 107,7 à 95,9 %)
A.modifier(e, ["v", "Mx_Ed"], 55)
Rp = r_de(e)
cfg = A.pour(A.CONFIGS["platine_beton"], Rp)
res = A.resultat(e)["resultat"]
anc = [x for x in RX_EL.findall(res) if x[2] == "Ancrages"]
pire = cfg.S.pire_information(Rp)
# (petits chantiers, 10/11/2026 : la ligne ne porte plus de taux — un « 108 % » gris sous « Conforme » se lisait comme un
# dépassement ignoré ; elle dit « hors périmètre » et « hors verdict ») ; lot B (brief v12 § 19.1 point 4) : au-delà de
# 100 %, le chiffre est dans le verdict « à vérifier : béton d'ancrage à 105,1 % » et la phrase d'information ne le redit
# plus (le harnais suit : une seule fois à l'écran)
chk("pied de poteau (périmètre EN 1993-1-8) : le béton d'ancrage EN 1992-4 est une ligne d'INFORMATION grise, « hors "
    "périmètre », « hors verdict » à la place du taux ; au-delà de 100 %, le verdict dit « à vérifier » et son chiffre, "
    "une seule fois",
    Rp.verified and pire is not None and pire.eta > 1 and anc and anc[0][3] == "c" and anc[0][4] == A.SANS_TAUX_INFORMATION
    and "hors périmètre" in res.split("Ancrages")[1][:200]
    # (26/11/2026, le harnais SUIT : la raison n'est plus dans un verdict de tête — l'en-tête du bloc dit « À vérifier »,
    #  et le message « À vérifier — … » la nomme, une seule fois)
    and "<b>À vérifier</b> — béton d&#x27;ancrage à 105,1 %" in res.replace("\u202f", " ").replace("\xa0", " ")
    and len(re.findall(r"105,1", res)) == 1
    and "en information, hors verdict" not in res
    # (25/12/2026, lot 3 — la suite SUIT : « À vérifier » est le mot de la TÊTE ; l'en-tête du bloc ne le redit pas)
    and re.search(r'<span class="vd v" title="[^"]*"><i>.*?</i>À vérifier</span>', res, re.S) is not None
    and '<span class="n">Vérifications</span><span class="e"></span>' in res, anc)
chk("doubles cornières : la répartition élastique par boulon (groupe S) est dans la fenêtre Boulons",
    "Répartition élastique par boulon · groupe S" in vol and all(C.fr(b.f, 2) in vol for b in R.tabS))


# (24/12/2026) une valeur écrite entre parenthèses reste ENTIÈRE dans la fenêtre : « Vpl,N,Rd = min(483,4 ; 390,2) kN » (un grugeage
# court à deux files) s'y lisait « min(483,4 » — la plus petite des deux, celle du calcul, avait disparu. Trois attaches écrivent ainsi
# les valeurs du moteur ; les doubles cornières poutre–poutre écrivent leurs substitutions, que rien ne coupe
DEUX_FILES = {"plat_ame": "n2_u", "plat_ame_poteau": "n2_u", "doubles_cornieres_poteau": "n2S_u"}


def valeurs_entieres():
    """(les lignes de la fenêtre où une parenthèse ne se referme pas, les configurations où « min(… ; …) kN » se lit) : les huit
    configurations, les grugeages courts à deux files, le pied de poteau en vérification complète."""
    etats = ([(cle, {}) for cle in A.ordre()]
             + [(cle, {"d_nt": 50.0, "l_n": 60.0, k: "2"}) for cle, k in dict(DEUX_FILES, doubles_cornieres="n2S_u").items()]
             + [("platine_beton", {"mode": A.CONFIGS["platine_beton"].E.CHAMPS["mode"]["o"][1]})])
    coupees, lues = [], set()
    for cle, v in etats:
        cfg = A.CONFIGS[cle]
        R = r_de(etat_de(cle, dict(A.valeurs_defaut(cfg), **v)))
        for c in R.checks:
            for x in (cfg.formules(R, c)[1] if c.active else []):
                t = " = ".join(x["parts"]) + " = " + str(x["res"])
                if t.count("(") != t.count(")"):
                    coupees.append((cle, c.key, t))
                if re.search(r"min\([\d,]+ ; [\d,]+\) kN", t):
                    lues.add(cle)
    return coupees, lues


_coupees, _lues = valeurs_entieres()
chk("la fenêtre de calcul écrit entière une valeur entre parenthèses, sur les huit configurations : « min(… ; …) kN » du grugeage court à "
    "deux files garde ses deux valeurs", not _coupees and _lues == set(DEUX_FILES), (_coupees[:3], _lues))
_couper = A.couper
A.couper = lambda t, signes: re.split(rf"\s+[{signes}]\s+", t or "")          # le découpage d'avant, à chaque « ; »
try:
    _rouges = valeurs_entieres()
finally:
    A.couper = _couper
chk("mutation « couper à chaque point-virgule » : le contrôle rougit sur les trois attaches",
    {cle for cle, k, _t in _rouges[0] if k == "mN"} == set(DEUX_FILES) and not _rouges[1], _rouges[0][:3])

# =====================================================================================================================
print("\n=== 6. La saisie : acceptée comme le widget, refusée quand Streamlit se tromperait en silence ===")
e = etat_de("plat_ame")
for chemin, v, attendu in ((["v", "V_Ed"], "150", 150.0), (["v", "V_Ed"], "1 250,5", 1250.5), (["v", "tp_u"], 12, 12.0),
                           (["v", "n1_u"], "4", 4.0), (["v", "n2_u"], "2", "2"), (["v", "lt_ok"], False, "Non"),
                           (["v", "N_Ed"], "-40", -40.0), (["v", "classe"], "10.9", "10.9")):
    msg = A.modifier(e, chemin, v)
    chk(f"plat d'âme : « {v} » dans {chemin[-1]} → {attendu!r}", msg is None and A._actif(e)["values"][chemin[-1]] == attendu, msg)
refus = ((["v", "n1_u"], "2,4", "rangées 2,4 (Streamlit : 2 en silence)"), (["v", "n1_u"], "0", "rangées 0 (Streamlit : 1)"),
         (["v", "g_M2"], "0", "γ_M2 = 0 (Streamlit : vérifié à 60 %)"), (["v", "V_Ed"], "", "V_Ed vide (Streamlit : 0)"),
         (["v", "tp_u"], "-10", "épaisseur négative (Streamlit : η = 10⁹)"), (["v", "hp_u"], "-190", "hauteur négative (Streamlit : erreur)"),
         (["v", "boulon_u"], "M99", "boulon inconnu"), (["v", "V_Ed"], "abc", "nombre illisible"), (["v", "inconnu"], "1", "champ inconnu"),
         (["type"], "rien", "configuration inconnue"), (["cotation"], "5", "niveau de cotation inconnu"),
         (["exemple"], "ZZ", "exemple inconnu"))
for chemin, v, quoi in refus:
    avant = copy.deepcopy(e)
    msg = A.modifier(e, chemin, v)
    chk(f"refus : {quoi} — message, assemblage intact", bool(msg) and e == avant, msg)
# le défaut lui-même : le moteur fait bien ce que le refus évite
from acier.assemblages.poutre_poutre.plat_ame import entrees as EPA, moteur as MPA  # noqa: E402
u0 = EPA.defaults()
chk("le défaut existe dans le moteur : rangées 2,4 → 2 rangées, γ_M2 = 0 → « vérifié », V_Ed vide → 0",
    MPA.compute(dict(u0, n1_u=2.4)).n_1 == 2 and MPA.compute(dict(u0, g_M2=0)).verified
    and MPA.compute(dict(u0, V_Ed=None)).eta_max < MPA.compute(u0).eta_max)
# effets de bord
e = etat_de("plat_ame")
A.modifier(e, ["v", "prof_S"], "IPE 360")
A.modifier(e, ["v", "prof_S"], PERSO)
u = A._actif(e)["values"]
ipe = [p for p in DB["profils"] if p["n"] == "IPE 360"][0]
chk("profilé « Personnalisé » : ses dimensions partent de la pièce quittée (Streamlit : vides, vérification suspendue)",
    (u["hS_u"], u["bS_u"], u["twS_u"], u["tfS_u"], u["rS_u"]) == (ipe["h"], ipe["b"], ipe["tw"], ipe["tf"], ipe["r"])
    and not A.calculer(A.CONFIGS["plat_ame"], A._actif(e))[1])
A.modifier(e, ["v", "nu_pl"], PERSO)
# lot A (16/11/2026) : le harnais suit — la reprise lisait f_y et f_u nominaux dans la bibliothèque (510, l'ancienne
# table) ; elle reprend maintenant ce que le calcul RETENAIT pour la pièce, selon son épaisseur (tableau 3.3 ANB)
chk("acier « Personnalisé » : f_y, f_u, β_w partent de ceux que le calcul retenait pour le plat quitté "
    "(S355, 10 mm : 355 / 470 / 0,9 — tableau 3.3 ANB)", (u["fy_u"], u["fu_u"], u["bw_u"]) == (355.0, 470.0, 0.9),
    (u["fy_u"], u["fu_u"], u["bw_u"]))
e_P = etat_de("plat_ame")
A.modifier(e_P, ["v", "nu_P"], PERSO)
u_P = A._actif(e_P)["values"]
chk("… et pour la porteuse HEA 400 S355 (tf = 19 mm) : f_y = 345 retenu, pas 355 nominal (le moteur le nomme : "
    "l'écran ne relit pas la table)", (u_P["fy_u"], u_P["fu_u"]) == (345.0, 470.0), (u_P["fy_u"], u_P["fu_u"]))
_cfg_pa = A.CONFIGS["plat_ame"]
_el_pa = A._actif(etat_de("plat_ame"))
_hyp = A._hypotheses(_cfg_pa, A.moteur(_cfg_pa, _el_pa["values"]), _el_pa["values"])[0]
chk("hypothèses : chaque pièce montre la valeur RETENUE et son épaisseur (principale 345 · 470 (t = 19 mm) ; "
    "plat 355 · 470 (t = 10 mm))", "principale f<sub>y</sub> = 345 · f<sub>u</sub> = 470 (t = 19 mm)" in _hyp
    and "plat f<sub>y</sub> = 355 · f<sub>u</sub> = 470 (t = 10 mm)" in _hyp, _hyp)
A.modifier(e, ["d0_impose"], True)
chk("trou imposé coché : d_0 part du trou normal du boulon (22 mm pour M20) ; décoché : vide",
    u["d0_u"] == 22.0 and A.modifier(e, ["d0_impose"], False) is None and u["d0_u"] is None, u["d0_u"])
ex = A.CONFIGS["plat_ame"].bench.BENCH[0]
A.modifier(e, ["v", "id_rep"], "R7")
A.modifier(e, ["exemple"], ex["id"])
attendu = A.valeurs_normales(A.CONFIGS["plat_ame"], dict(EPA.defaults(), **ex["inp"]))
attendu["id_rep"] = "R7"
chk("« Charger » un exemple publié : les défauts puis les données de l'exemple ; le repère est gardé",
    A._actif(e)["values"] == attendu)
A.modifier(e, ["v", "V_Ed"], "300")
A.modifier(e, ["visserie"], "2 écrous")
A.modifier(e, ["reinitialiser"], "1")
attendu = A.valeurs_normales(A.CONFIGS["plat_ame"], {})
attendu["id_rep"] = "R7"
chk("« Rétablir les valeurs par défaut » (🔄 de Streamlit) : défauts et visserie par défaut, le repère est gardé",
    A._actif(e)["values"] == attendu and A._actif(e)["visserie"] == A.VISSERIE_DEFAUT)
# le menu Configuration
e = etat_de("plat_ame")
A.modifier(e, ["v", "prof_S"], "IPE 400")
A.modifier(e, ["v", "V_Ed"], "180")
A.modifier(e, ["v", "id_rep"], "P12")
A.modifier(e, ["type"], "platine_about")
u = A._actif(e)["values"]
chk("Configuration → platine d'about (même famille) : profilés, efforts et repère suivent, le reste aux défauts",
    A._actif(e)["type"] == "platine_about" and u["prof_S"] == "IPE 400" and u["V_Ed"] == 180.0 and u["id_rep"] == "P12"
    and u["tp_u"] == A.valeur_widget(A.CONFIGS["platine_about"], "tp_u", A.CONFIGS["platine_about"].E.defaults()["tp_u"]))
A.modifier(e, ["type"], "platine_beton")
u = A._actif(e)["values"]
chk("Configuration → pied de poteau (autre famille) : seuls le repère et les efforts communs suivent",
    A._actif(e)["type"] == "platine_beton" and u["id_rep"] == "P12" and "prof_S" not in u)

# =====================================================================================================================
print("\n=== 7. La note : les assemblages ===")
e = A.nouvel_etat()
chk("note neuve : un assemblage, repère A1, visserie et cotation de l'écran Streamlit",
    len(e["assemblages"]) == 1 and A._actif(e)["values"]["id_rep"] == "A1" and A._actif(e)["visserie"] == A.VISSERIE_DEFAUT
    and A._actif(e)["cotation"] == 1)
A.modifier(e, ["type"], "platine_about")
A.gerer_elements(e, "ajouter")
chk("ajouter : même configuration que l'ouvert, valeurs par défaut, premier repère libre (A2), ouvert",
    len(e["assemblages"]) == 2 and e["actif"] == 1 and A._actif(e)["type"] == "platine_about"
    and A._actif(e)["values"]["id_rep"] == "A2")
A.modifier(e, ["v", "V_Ed"], "400")
A.gerer_elements(e, "dupliquer")
chk("copier : copie complète insérée après l'original, repère « A2 (copie) », ouverte (📋 Dupliquer de Streamlit)",
    len(e["assemblages"]) == 3 and e["actif"] == 2 and A._actif(e)["values"]["id_rep"] == "A2 (copie)"
    and A._actif(e)["values"]["V_Ed"] == 400.0)
r = A.resultat(e)
bil = [A._bilan(A._cfg(x), x) for x in e["assemblages"]]
i_max = max(range(3), key=lambda i: ((bil[i]["niveau"] == "r"), bil[i]["taux"]))
chk("le résumé de la note : son assemblage le plus chargé (non conforme d'abord)",
    r["resume"]["taux"] == C.pct(bil[i_max]["taux"]) and r["resume"]["gouvernant"].startswith(A._repere(e["assemblages"][i_max], i_max)),
    r["resume"])
chk("la liste de la ligne de l'élément : chaque repère et sa configuration ; plus de cadre « Dans cette note »",
    all(f'<span class="nom">{C.esc(x["values"]["id_rep"])}</span><span class="dim">· {C.esc(A._cfg(x).court)}</span>' in r["donnees"]
        for x in e["assemblages"]) and r["donnees"].count('data-activer="') == 3 and r["elements"] == "")
A.gerer_elements(e, "supprimer", 0)
A.gerer_elements(e, "supprimer", 0)
A.gerer_elements(e, "supprimer", 0)
chk("supprimer : jamais le dernier", len(e["assemblages"]) == 1)
A.gerer_elements(e, "activer", 9)
chk("ouvrir un rang hors liste : le dernier", e["actif"] == 0)
for abime in ({"assemblages": [{"type": "inconnu"}]}, {"assemblages": "x"}, {"assemblages": [{"type": "plat_ame", "values": 3}]}):
    try:
        A.normaliser(abime)
        lu = False
    except ValueError:
        lu = True
    chk(f"une note abîmée ({str(abime)[:40]}) : erreur claire", lu)

# =====================================================================================================================
print("\n=== 8. Les sélecteurs ===")
RX_PK = re.compile(r'<button class="pk-row( cur)?( opt)?" data-choix="([^"]+)"[^>]*>.*?<span class="chip (\w)">([^<]+)</span></button>')
for cle in POUTRE_POUTRE:
    cfg = A.CONFIGS[cle]
    e = etat_de(cle)
    u = A._actif(e)["values"]
    rows = RX_PK.findall(A.selecteur(e, "boulon"))
    attendu = []
    for b in DB["boulons"]:
        R = cfg.calculer(A.a_calculer(cfg, dict(u, boulon_u=b["n"])))
        attendu.append((b["n"], f"{C.pc(C.pct(min(eta_tete(R), 9.99)))}{C.NBSP}%", R.verified, bool(R.get("a_verifier"))))
    # ★ : le plus petit VÉRIFIÉ sans raison à justifier ; à défaut, le plus petit vérifié (lot de clôture du 27/11/2026 :
    # une platine de 10 mm avec des M12 ou des M16 dépasse la limite de ductilité — « à vérifier », orange)
    opt = next((n for n, _t, ok, av in attendu if ok and not av), None) or next(n for n, _t, ok, _av in attendu if ok)
    attendu = [(n, t, ok) for n, t, ok, _av in attendu]
    chk(f"{cle} : sélecteur de boulons — tous les boulons, taux du moteur, ✓ sur le retenu, ★ sur le plus petit qui tient",
        [(n, t) for _c, _o, n, _n, t in rows] == [(n, t) for n, t, _ in attendu]
        and [n for c, _o, n, *_ in rows if c] == [u["boulon_u"]] and [n for _c, o, n, *_ in rows if o] == [opt], rows[:3])
    A.choisir_section(e, "boulon", "M16")
    chk(f"{cle} : choisir M16 → boulon_u = M16", A._actif(e)["values"]["boulon_u"] == "M16")
    html_p = A.selecteur(e, "prof_S", ["IPE"])
    noms = [n for _c, _o, n, *_ in RX_PK.findall(html_p)]
    ipe = sorted([p for p in DB["profils"] if p["n"].startswith("IPE ")], key=lambda p: p["h"])
    chk(f"{cle} : sélecteur de profilés (famille IPE) trié par hauteur", noms == [p["n"] for p in ipe], noms[:4])
    A.choisir_section(e, "prof_S", "IPE 330")
    chk(f"{cle} : choisir IPE 330 → prof_S", A._actif(e)["values"]["prof_S"] == "IPE 330")
    try:
        A.choisir_section(e, "prof_S", "IPE 999")
        chk(f"{cle} : un profilé inconnu est refusé", False)
    except ValueError:
        chk(f"{cle} : un profilé inconnu est refusé", True)
    # les propositions du prédimensionnement (25/11/2026) : des dispositions VÉRIFIÉES par le calcul complet — leur
    # suite : tests/test_assemblages_predim.py ; ici, le sélecteur de l'écran et le clic qui recopie
    e = etat_de(cle)
    u = dict(A._actif(e)["values"])
    X = A.propositions(cfg, u)
    rows = RX_PK.findall(A.selecteur(e, "solution"))
    chk(f"{cle} : sélecteur des solutions — les {len(X.solutions)} propositions vérifiées, ★ sur la plus simple",
        len(rows) == len(X.solutions) >= 2 and [n for _c, o, n, *_ in rows if o] == [_html_esc(cfg.predim["nom"](X.solutions[0].u))],
        (len(rows), len(X.solutions)))
    s2 = X.solutions[-1]
    A.choisir_section(e, "solution", cfg.predim["nom"](s2.u))
    v2 = A._actif(e)["values"]
    R2 = r_de(e)
    chk(f"{cle} : choisir une solution la recopie — l'assemblage est vérifié, au taux annoncé ; efforts, profilés et niveaux "
        "inchangés ; toujours en vérification",
        R2.verified and abs(R2.eta_max - s2.eta) < 1e-9 and v2["mode_calc"] == cfg.E.MODE_VERIF and v2 != u
        and all(v2[k] == u[k] for k in ("V_Ed", "prof_P", "prof_S", "nu_P", "nu_S", "z_C", "d_top", "d_nt", "l_n") if k in u),
        (R2.statut, R2.eta_max, s2.eta))
    try:
        A.choisir_section(e, "solution", "solution inconnue")
        chk(f"{cle} : une solution inconnue est refusée", False)
    except ValueError:
        chk(f"{cle} : une solution inconnue est refusée", True)
e = etat_de("doubles_cornieres")
rows = RX_PK.findall(A.selecteur(e, "corniere"))
chk("doubles cornières : sélecteur des cornières EN 10056-1 (ailes puis épaisseur), ✓ sur la retenue",
    len(rows) == len(DB["cornieres"]) and [n for c, _o, n, *_ in rows if c] == [A._actif(e)["values"]["corn_u"]])

# =====================================================================================================================
print("\n=== 9. Échappement ===")
piege = '<img src=x onerror=alert(1)>"&'
for cle in POUTRE_POUTRE:
    e = etat_de(cle)
    for k in ("id_rep", "id_red", "id_projet", "id_date"):
        A.modifier(e, ["v", k], piege)
    A.modifier(e, ["visserie"], piege)
    r = A.resultat(e)
    # les fragments HTML ; le résumé, les titres et légendes des vues sont du TEXTE, que la page échappe
    frag = "".join(r[k] for k in ("resultat", "volets", "phrase", "donnees", "elements", "statut_html")) + "".join(v["svg"] for v in r["vues"])
    chk(f"{cle} : un texte saisi n'entre jamais brut dans un fragment HTML (repère, rédacteur, projet, date, visserie)",
        "<img" not in frag and frag.count("&lt;img src=x onerror=alert(1)&gt;") >= 3, frag.count("&lt;img"))

# =====================================================================================================================
print("\n=== 10. Mutations : le comparateur de parité rougit ===")


class Mutant:
    """Le module du site, une fonction remplacée."""

    def __init__(self, **k):
        self.__dict__.update({n: getattr(A, n) for n in ("normaliser", "calculer", "CONFIGS")})
        self.__dict__.update(k)


vw0 = A.valeur_widget
for nom_m, mutation in (("valeur_widget sans la virgule française", lambda cfg, k, v: vw0(cfg, k, v.replace(",", "x") if isinstance(v, str) else v)),
                        ("valeur_widget qui garde une option inconnue", lambda cfg, k, v: (str(v) if cfg.E.CHAMPS.get(k, {}).get("t") == "s" and v is not None else vw0(cfg, k, v)))):
    A.valeur_widget = mutation
    try:
        n = len(comparer_parite("plat_ame", CAS["plat_ame"]))
    finally:
        A.valeur_widget = vw0
    chk(f"mutation « {nom_m} » : la parité rougit ({n} jeux en écart)", n > 0)
ac0 = A.a_calculer
A.a_calculer = lambda cfg, u: u
try:
    n = len(comparer_parite("doubles_cornieres", CAS["doubles_cornieres"]))
finally:
    A.a_calculer = ac0
chk(f"mutation « dimensions vides non remplacées par les provisoires » : la parité rougit ({n} jeux en écart)", n > 0)
ls0 = A._lire_saisie
A._lire_saisie = lambda cfg, u, k, v: (C.lire_nombre(v) if cfg.E.CHAMPS[k]["t"] == "n" else v, None)
try:
    e = etat_de("plat_ame")
    rouge = A.modifier(e, ["v", "n1_u"], "2,4") is None
finally:
    A._lire_saisie = ls0
chk("mutation « saisie sans refus » : le contrôle des refus rougit (rangées 2,4 acceptées)", rouge)
mot0 = A.CONFIGS["platine_about"].calculer
A.CONFIGS["platine_about"].calculer = lambda u: mot0(dict(u, V_Ed=(u.get("V_Ed") or 0) * 1.0000001))
try:
    n = len(comparer_parite("platine_about", CAS["platine_about"][:15]))
finally:
    A.CONFIGS["platine_about"].calculer = mot0
chk(f"mutation « V_Ed × 1,0000001 » : l'empreinte au bit près rougit ({n} jeux)", n > 0)
from acier import materiaux as MA_  # noqa: E402
from acier.bibliotheques import find as find_  # noqa: E402
ra0 = A._reprendre_acier


def _reprise_nominale(cfg, u, k, ancien):
    """La reprise d'avant le lot A, sans épaisseur : la valeur nominale de la nuance quittée."""
    for cle, champ in A.PERSO_ACIER:
        if cle in u and not (u.get(cle) or 0) > 0:
            u[cle] = {"fy": MA_.nominale(ancien), "fu": MA_.fu(ancien, 10), "bw": find_(DB["aciers"], ancien)["bw"]}[champ]


A._reprendre_acier = _reprise_nominale
try:
    e_m = etat_de("plat_ame")
    A.modifier(e_m, ["v", "nu_P"], PERSO)
    rouge = A._actif(e_m)["values"]["fy_u"] != 345.0
finally:
    A._reprendre_acier = ra0
chk("mutation « reprise de la valeur nominale, sans épaisseur » : le contrôle de la porteuse HEA 400 rougit", rouge)

# =====================================================================================================================
print("\n=== 11. Pureté : le chemin du navigateur, sans streamlit ===")
SOUS = r'''
import json, sys
# ce que l'installation de Python de la machine a chargé AVANT toute ligne du test (ses fichiers .pth, son sitecustomize) : relevé,
# pas listé à la main — une machine neuve y a ajouté « _tarfile_data_filter_default » le 25/12/2026, et la liste tenue à la main rougissait
AVANT = {m.split(".")[0] for m in sys.modules}
INTERDITS = {"streamlit", "pandas", "reportlab", "matplotlib", "scipy", "PIL", "fitz", "pymupdf"}
refus = []
class Refus:
    def find_spec(self, nom, chemin=None, cible=None):
        if nom.split(".")[0] in INTERDITS:
            refus.append(nom)
            raise ImportError("refusé : " + nom)
        return None
sys.meta_path.insert(0, Refus())
sys.path.insert(0, sys.argv[1])
from api_web import assemblages as A
out = {}
for cle in A.ordre():
    e = A.nouvel_etat(); A.modifier(e, ["type"], cle)
    r = A.resultat(e)
    out[cle] = r["resume"]
locaux = {"acier", "api_web", "beton", "plancher", "sol", "bois", "flambement", "outils", "modules", "rdm"}
# (AVANT ne blanchit jamais un module interdit : ``interdits`` se lit sur tous les modules chargés, sans cette soustraction)
tiers = sorted({m.split(".")[0] for m in sys.modules} - set(sys.stdlib_module_names) - locaux - {"numpy", "__main__"} - (AVANT - INTERDITS - {"numpy"}))
print(json.dumps({"res": out, "refus": sorted(set(refus)), "interdits": sorted(INTERDITS & {m.split(".")[0] for m in sys.modules}), "tiers": tiers}))
'''
pr = subprocess.run([sys.executable, "-I", "-c", SOUS, RACINE], capture_output=True, text=True, check=False)
if pr.returncode != 0:
    chk("le module se charge et calcule sans streamlit", False, pr.stderr.strip().splitlines()[-3:])
else:
    out = json.loads(pr.stdout)
    ici = {}
    for cle in A.ordre():
        ici[cle] = A.resultat(etat_de(cle))["resume"]
    chk("streamlit, pandas, reportlab… REFUSÉS, et les sept configurations calculent quand même", not out["interdits"], out)
    chk("rien d'autre que la bibliothèque standard et numpy n'est chargé", not out["tiers"], out["tiers"])
    chk("mêmes résumés que dans ce processus", out["res"] == ici, ecarts(out["res"], ici)[:3])

# =====================================================================================================================
print("\n=== 12. Relecture : notes relues, bornes, tolérance du moteur ===")
import json as _json  # noqa: E402
from api_web import routeur as RT  # noqa: E402


def _calc_note(cle, values):
    return _json.loads(RT.traiter(_json.dumps({"module": "assemblages", "action": "calculer",
                                                "etat": {"assemblages": [{"type": cle, "values": values}]}})))


# (a) une note RELUE porte une donnée que la saisie refuserait : le verdict est suspendu (Streamlit la calcule en silence)
faux = []
for cle in A.ordre():
    cfg = A.CONFIGS[cle]
    for nom, src in [("défaut", cfg.E.defaults())] + [(i, d) for i, _l, d in A.exemples(cfg)] + CAS.get(cle, [])[1:12]:
        el = A.normaliser({"assemblages": [{"type": cle, "values": src}]})["assemblages"][0]
        r = A.saisies_refusees(cfg, el["values"])
        if r and not nom.startswith("tirage"):                    # un tirage peut porter V vide, exprès
            faux.append((cle, nom, r))
chk("aucune donnée par défaut, d'exemple publié ni de cas de référence n'est refusée à la relecture", not faux, faux[:3])
for values, quoi in (({"V_Ed": None}, "V_Ed vide (Streamlit : 0, « vérifié » à 60 %)"),
                     ({"g_M2": 0}, "γ_M2 = 0 (Streamlit : boulons à 0 %, « vérifié »)"),
                     ({"n1_u": 2.4}, "rangées 2,4 (Streamlit : 2)"), ({"tp_u": -10}, "épaisseur négative")):
    rep = _calc_note("plat_ame", values)
    R_st = MPA.compute(dict(EPA.defaults(), **values))
    chk(f"note relue, {quoi} : « À corriger », aucun taux, le champ en cause nommé — là où le moteur dit "
        f"« {R_st.statut.lower()} »", rep["ok"] and rep["resume"]["taux"] is None and rep["resume"]["niveau"] == "c"
        and "À corriger" in rep["resultat"] and 'class="msg grave"' in rep["resultat"] and "chip xl" not in rep["resultat"]
        and rep["etat"]["assemblages"][0]["values"][next(iter(values))] == A.valeur_widget(A.CONFIGS["plat_ame"], next(iter(values)), values[next(iter(values))]),
        (rep.get("resume"), rep.get("erreur")))
chk("le défaut existe : le moteur calcule ces notes « vérifiées » (V vide, γ_M2 = 0)",
    MPA.compute(dict(EPA.defaults(), V_Ed=None)).verified and MPA.compute(dict(EPA.defaults(), g_M2=0)).verified)
sr0 = A.saisies_refusees
A.saisies_refusees = lambda cfg, u: []
try:
    rep = _calc_note("plat_ame", {"V_Ed": None})
finally:
    A.saisies_refusees = sr0
chk("mutation « relecture sans refus » : la note à V_Ed vide redevient « Conforme » (le contrôle ci-dessus rougirait)",
    rep["resume"]["niveau"] == "p" and rep["resume"]["taux"] is not None, rep["resume"])

# (b) les bornes : un nombre de rangées ou de tiges hors bornes n'est JAMAIS calculé (n1 = 10⁹ : 14 Go, processus tué)
appels = []
cal0 = A.CONFIGS["plat_ame"].calculer
A.CONFIGS["plat_ame"].calculer = lambda u: (appels.append(u.get("n1_u")), cal0(u))[1]
try:
    rep = _calc_note("plat_ame", {"n1_u": 1e9})
    sel = _json.loads(RT.traiter(_json.dumps({"module": "assemblages", "action": "selecteur", "role": "boulon",
                                               "etat": {"assemblages": [{"type": "plat_ame", "values": {"n1_u": 1e9}}]}})))
finally:
    A.CONFIGS["plat_ame"].calculer = cal0
chk("note relue à n1 = 10⁹ rangées : le moteur n'est pas appelé (résultat, sélecteur), « Calcul impossible » dit la borne",
    rep["ok"] and not any((x or 0) > 50 for x in appels) and rep["resume"]["niveau"] == "x" and "50 au plus" in rep["resultat"]
    and sel["ok"], (appels[:3], rep.get("resume")))
e = etat_de("plat_ame")
chk("saisie : 51 rangées refusées (50 au plus), 50 acceptées",
    bool(A.modifier(e, ["v", "n1_u"], "51")) and A.modifier(e, ["v", "n1_u"], "50") is None)
e = etat_de("platine_beton")
chk("pied de poteau : une grille de 21 files refusée, 20 acceptée ; 20 × 20 tiges en vérification complète, pas 21",
    bool(A.modifier(e, ["grille", "nx"], "21")) and A.modifier(e, ["grille", "nx"], "20") is None
    and bool(A.trop_grand(A.CONFIGS["platine_beton"], dict(A._actif(e)["values"], n_ax=21.0)))
    and not A.trop_grand(A.CONFIGS["platine_beton"], dict(A._actif(e)["values"], n_ax=20.0)))
try:
    A.normaliser({"assemblages": [{"type": "platine_beton", "values": {"tiges": [{"x": 0, "y": 0}] * (A.LIGNES_MAXI + 1)}}]})
    lu = False
except ValueError:
    lu = True
chk(f"pied de poteau : une table de plus de {A.LIGNES_MAXI} boulons est une note abîmée (erreur claire)", lu)

# (c) la tolérance du moteur (η ≤ 1 + 10⁻⁹ est « vérifié ») : jamais « 101 % · Non conforme » à côté de « E_d ≤ R_d »
e = etat_de("plat_ame")
# lot A (16/11/2026) : le harnais suit — f_u = 470 (tableau 3.3 ANB) au lieu de 510 ; le taux gouvernant (pression
# diamétrale de l'âme) est proportionnel à 1/f_u : V_Ed × 470/510 garde le même taux
# lot de clôture (27/11/2026) : le harnais suit — pinces de 2d au défaut (e1 = 40, p1 = 55) : la pression diamétrale
# de l'âme gouverne toujours, à 134,5 kN
A._actif(e)["values"]["V_Ed"] = 134.4995842                       # η = 1,0000000007 : vérifié pour le moteur
R = r_de(e)
r = A.resultat(e)
# (26/11/2026, le harnais SUIT : le taux se lit dans l'en-tête du bloc « Vérifications », plus dans une pastille de tête)
# (25/12/2026, lot 3 — la suite SUIT : le mot est dans la tête, son taux au survol ; la bande du bloc garde la couleur, sans texte)
v = re.search(r'<span class="vd (\w)" title="([^"]*)"><i>.*?</i>([^<]+)</span>.*?<section class="et-bloc (\w+)" data-theme="0">.*?<span class="e">([^<]*)</span>',
              r["resultat"], re.S)
chk("η = 1 + 7·10⁻¹⁰, que le moteur déclare vérifié : la tête dit « Conforme, attention » (100 % au survol), le bloc est orange, jamais 101 %",
    R.eta_max > 1 and R.verified and v.groups() == ("f", f"100{C.NBSP}%", "Conforme, attention", "warn", "") and r["statut_html"] == ""
    and "101" not in r["resultat"] and "101" not in r["volets"].split('id="ck-geometrie"')[0], (R.eta_max, v.groups()))
# (13/12/2026, le harnais SUIT : la règle du taux d'un assemblage vit dans acier/assemblages/taux_assemblage.py, la
# source unique de l'écran, du document et de la note A3 — la mutation l'atteint là, et dans le nom de l'écran)
from acier.assemblages import taux_assemblage as TA_
ev0, ev1 = A.eta_vu, TA_.eta_vu
A.eta_vu = TA_.eta_vu = lambda eta, ok=True: eta
try:
    rouge = "101" in A.resultat(e)["resultat"]
finally:
    A.eta_vu, TA_.eta_vu = ev0, ev1
chk("mutation « sans la tolérance du moteur » : le verdict repasse à 101 % rouge", rouge)
A._actif(e)["values"]["V_Ed"] = 134.4995846                        # η = 1,0000000037 : non vérifié
chk("η = 1 + 4·10⁻⁹ (non vérifié pour le moteur) : 101 % rouge, « Non conforme »",
    not r_de(e).verified
    and re.search(rf'<span class="vd r" title="101{C.NBSP}%"><i>.*?</i>Non conforme</span>', A.resultat(e)["resultat"], re.S) is not None)
e = etat_de("plat_ame")
A.modifier(e, ["v", "p1_u"], "48,4")                                # p₁ = 2,2·d₀ = 48,400000000000006 mm
R = r_de(e)
r = A.resultat(e)
geo = re.search(r'<b>Géométrie</b>.*?<span class="pct (\w)">([^<]+)</span>', r["resultat"]).groups()
chk("p₁ = 48,4 mm = 2,2·d₀ (conforme pour le moteur, à 10⁻¹⁴ près) : la ligne Géométrie ne dit pas « 101 % » rouge",
    R.dist_ok and geo[0] != "r" and "101" not in geo[1], geo)

# (e) le cadre Données des trois attaches poutre–poutre = les champs que l'écran Streamlit montre (champ_visible), ni
# plus ni moins. (24/12/2026, le harnais SUIT : des cornières soudées des deux côtés n'ont plus de bloc BOULONS, à aucun
# écran — le moteur ne juge plus des boulons qui n'existent pas, tests/test_assemblages_reserves.py §3)
# (26/11/2026, le harnais SUIT : plus de plage de diamètres « Ø min – Ø max » dans les Options — la recherche parcourt
#  tout le catalogue des boulons)
REGLES_PREDIM = {"eta_c", "k_e1", "k_p1", "k_e2"}
ecarts_cd = []
for cle in POUTRE_POUTRE:
    cfg = A.CONFIGS[cle]
    variantes = [{}, {"cat": "B"}, {"cat": "C"}, {"trou": "Surdimensionné", "d0_u": 24.0},
                 {"prof_P": PERSO, "prof_S": PERSO, "nu_pl": PERSO}, {"N_Ed": 50.0}]
    if cle == "doubles_cornieres":
        variantes += [{"fix_P": "Soudée"}, {"fix_S": "Soudée"}, {"fix_P": "Soudée", "fix_S": "Soudée", "trou": "Surdimensionné"},
                      {"corn_u": PERSO, "nu_C": PERSO}]
    for v in variantes:
        e = etat_de(cle)
        u = A._actif(e)["values"]
        u.update(v)
        vis = {k for k in cfg.E.CHAMPS if cfg.E.champ_visible(u, k)} - ({"d0_u"} if not (u.get("d0_u") or 0) > 0 else set())
        # (25/11/2026) le site n'a plus la bascule « Mode » ; les règles du prédimensionnement, que l'écran Streamlit ne
        # montre que dans ce mode, sont toujours dans « Options » (elles règlent les propositions)
        vis = (vis - {"mode_calc"}) | REGLES_PREDIM
        don_ = A.resultat(e)["donnees"]
        # (établi compact : le repère est le NOM de l'élément, sur sa ligne — data-chemin="nom")
        site = set(re.findall(r'data-chemin="v/([^"/]+)"', don_)) | ({"id_rep"} if don_.count('data-chemin="nom"') == 1 else set())
        if vis != site:
            ecarts_cd.append((cle, v, sorted(vis - site), sorted(site - vis)))
from acier.assemblages.pied_poteau.platine_beton.manuel import elements as ELP  # noqa: E402
rep = _calc_note("platine_beton", {"elems": [{"type": ELP.TYPES_ELEM[3], "b": -200, "t": 10, "x": 0, "y": 0}]})
chk("pied de poteau : une note relue dont un élément soudé a une dimension négative (Streamlit la garde) : « À corriger »",
    rep["ok"] and rep["resume"]["niveau"] == "c" and "Élément soudé 1 : b = −200 mm" in rep["resultat"], rep.get("resume"))
chk("poutre–poutre : le cadre Données porte exactement les champs de l'écran Streamlit — sans la bascule « Mode », avec les "
    "règles du prédimensionnement (10 variantes, dont les deux ailes soudées : aucun champ de boulon)", not ecarts_cd, ecarts_cd[:3])

# =====================================================================================================================
print("\n=== L'établi compact (la mise en forme des poutres, 12/11/2026) ===")
import html as _html  # noqa: E402


def _txt(h):
    return re.sub(r"\s+", " ", _html.unescape(re.sub(r"<[^>]+>", "", h))).replace("\u202f", " ").replace("\xa0", " ").strip()


def _rub(h):
    return re.findall(r'<div class="sec( open)?" data-sec="([^"]+)"( data-secondaire="1")?>', h)


SEC2 = ' data-secondaire="1"'
e = A.nouvel_etat()
r = A.resultat(e)
d, h = r["donnees"], r["resultat"]
cfg0 = A._cfg(A._actif(e))
R0 = r_de(e)
chk("compact : la colonne de gauche est celle de l'établi compact — la ligne de l'assemblage ouvert (son REPÈRE est son nom ; la configuration "
    "se lit dans la liste), puis les rubriques de sa configuration", 'class="et-arbre et-arbre-c" data-assemblage="0"' in d
    and d.count('data-chemin="nom"') == 1 and 'data-chemin="v/id_rep"' not in d
    and f'<span class="nom">A1</span><span class="dim">· {C.esc(cfg0.court)}</span>' in d, d[:300])
for cle in A.ordre():
    ec = {"version": 1, "assemblages": [A.nouvel_assemblage(cle)], "actif": 0}
    rub = _rub(A.resultat(ec)["donnees"])
    chk(f"compact · {cle} : la première rubrique (« Assemblage ») seule ouverte ; « Options », la dernière, seule secondaire "
        "(coefficients, modèle, prédimensionnement, note, cartouche, dessins)",
        rub[0] == (" open", "as", "") and all(not o for o, _k, _s in rub[1:]) and [k for _o, k, s_ in rub if s_] == ["op"]
        and rub[-1][1] == "op", rub)
RUBRIQUES = {"plat_ame": ["as", "pt", "pl", "bo", "ef", "op"], "doubles_cornieres": ["as", "pt", "cn", "bo", "ef", "op"],
             "platine_about": ["as", "pt", "pl", "bo", "ef", "op"], "plat_ame_poteau": ["as", "pt", "pl", "bo", "ef", "op"],
             "doubles_cornieres_poteau": ["as", "pt", "cn", "bo", "ef", "op"], "platine_about_poteau": ["as", "pt", "pl", "bo", "ef", "op"]}
for cle, attendu in RUBRIQUES.items():
    ec = {"version": 1, "assemblages": [A.nouvel_assemblage(cle)], "actif": 0}
    dd = A.resultat(ec)["donnees"]
    pt = dd.split('data-sec="pt"')[1].split('data-sec="')[0]
    chk(f"compact · {cle} : Assemblage · {'Poteau et poutre' if 'poteau' in cle else 'Poutres'} · la pièce d'attache · Boulons · "
        "Efforts ELU · Options — le GRUGEAGE est dans la rubrique des poutres (plus de rubrique à part)",
        [k for _o, k, _s in _rub(dd)] == attendu and 'data-sec="gr"' not in dd
        and all(f'data-chemin="v/{k}"' in pt for k in ("prof_P", "nu_P", "prof_S", "nu_S", "d_nt", "d_nb", "l_n", "r_n", "lt_ok"))
        and "Grugeage" in pt, [k for _o, k, _s in _rub(dd)])
A.modifier(e, ["nom"], "R7")
chk("compact : le nom saisi sur la ligne de l'élément est le REPÈRE de l'assemblage (values.id_rep)",
    A._actif(e)["values"]["id_rep"] == "R7" and '<div class="et-rp mot redit"><div class="l"><b>R7</b>' in A.resultat(e)["resultat"])
A.modifier(e, ["nom"], "A1")
# (25/12/2026, lot 3 — la suite SUIT : la tête porte aussi le MOT du verdict de l'assemblage, à droite de son repère, le taux au survol)
T0 = re.search(r'<div class="et-rp mot redit"><div class="l"><b>A1</b><span class="vd (\w)" title="([^"]*)"><i>.*?</i>([^<]+)</span></div>'
               rf'<span>{re.escape(A.phrase(cfg0, A._actif(e)["values"]))}</span></div>', h, re.S)
chk("compact : la tête du résultat — le repère et le MOT de son verdict (le taux au survol), puis la configuration, les pièces et les efforts ; "
    "plus de phrase sous le titre de la page",
    T0 is not None and (T0.group(1), T0.group(3)) == C.STATUTS[A.niveau_R(R0)] and html.unescape(T0.group(2)) == f"{C.pc(A.taux(A.eta_R(R0)))}{C.NBSP}%"
    and r["phrase"] == "", h[:300])
B = re.findall(r'<section class="et-bloc ([\w -]+)" data-theme="(\d)">.*?<span class="n">([^<]+)</span><span class="e">([^<]*)</span>', h, re.S)
TOUT = re.findall(r'class="et-tout" data-calcul="([\w-]+)"', h)
niv0 = A.niveau_R(R0)
chk("compact : le bloc « Vérifications » (sa couleur, sans mot ni taux : la tête dit le mot, la ligne qui gouverne le taux ; « tout le calcul » "
    "ouvre la fenêtre de la pièce qui gouverne) et celui du prédimensionnement — lui n'a pas de « tout le calcul » : il ouvre les propositions",
    [(b[1], b[2]) for b in B] == [("0", "Vérifications"), ("1", "Prédimensionnement")]
    and B[0][0] == {"p": "ok", "f": "warn", "r": "nok"}[niv0] and B[0][3] == "" and len(re.findall(r'<div class="el vc gov"', h)) == 1
    and TOUT == [A._slug(R0.gov.grp)] and f'id="ck-{TOUT[0]}"' in r["volets"] and 'id="ck-predim"' not in r["volets"]
    and "asm-prop" in B[1][0], (B, TOUT))
lignes = RX_EL.findall(h)
CMP = [_txt(x) for x in re.findall(r'<span class="cmp">(.*?)</span>', h)]
groupes = A._groupes(cfg0, R0)
chk("compact : une ligne par pièce — ce qu'elle choisit, son taux, ce que sa vérification la plus chargée compare (nommée, valeur ≤ limite) —, "
    "puis la géométrie du Tableau 3.3 ; le prédimensionnement, lui, est une ligne « Solutions » qui s'ouvre (pas un taux)",
    [x[2] for x in lignes] == [g[1].replace("'", "&#x27;") for g in groupes] + ["Géométrie"]
    and re.search(r'<div class="el vc fixe"><div class="l1"><b>Solutions</b><button class="prof" data-pk="solution"[^>]*><span>Proposer</span>', h)
    and CMP[:len(groupes)] == [_txt(f"{A._minuscule(A._court(cfg0, g[4]))} : {A._comparaison(cfg0, g[4])}") for g in groupes]
    and CMP[len(groupes)].startswith("Tab. 3.3 · ") and sum(1 for x in lignes if x[0]) == 1, (lignes, CMP))
# (25/11/2026, le propriétaire : « au-dessus de la zone de dessin, le profilé principal, le profilé secondaire, la
# qualité d'acier juste à côté, sur une seule ligne » — le harnais SUIT : il cherchait la phrase de la liste du projet)
_ent0 = r["vues"][0].get("entete", "")
_u0 = A._actif(e)["values"]
chk("compact : chaque vue porte son en-tête technique — le titre et la configuration, UNE ligne par pièce avec son "
    "acier (« Principale HEA 400 · S355 », « Secondaire HEA 300 · S355 »), les efforts non nuls dans la bande",
    all('class="et-ent"' in v.get("entete", "") and f"<span>· {C.esc(cfg0.court)}</span>" in v["entete"] for v in r["vues"])
    and f'<div class="l2">Principale {_u0["prof_P"]} · {_u0["nu_P"]}</div>' in _ent0
    and f'<div class="l3">Secondaire {_u0["prof_S"]} · {_u0["nu_S"]}</div>' in _ent0
    and 'class="et-eff"' in _ent0 and "125,0" in _txt(_ent0) and "kN" in _txt(_ent0)
    and "N<sub>Ed</sub>" not in _ent0 and A.entete_vue(cfg0, _u0, R0)[1] == [f"Principale {A.piece_txt(_u0, 'P')}",
                                                                      f"Secondaire {A.piece_txt(_u0, 'S')}"], _ent0)
_up = dict(_u0, prof_P=PERSO, nu_S=PERSO)
chk("en-tête : un profilé saisi dimension par dimension s'écrit « personnalisé », un acier saisi « acier personnalisé »",
    A.piece_txt(_up, "P") == f"personnalisé · {_u0['nu_P']}" and A.piece_txt(_up, "S") == f"{_u0['prof_S']} · acier personnalisé",
    (A.piece_txt(_up, "P"), A.piece_txt(_up, "S")))
# (25/12/2026, lot 3 — la suite SUIT : un assemblage seul dit son mot dans la TÊTE, à droite de son repère ; l'en-tête des résultats, trente
#  pixels au-dessus, ne le redit plus — comme le bois, la cornière, le flambement)
chk("compact : plus de cadre « Dans cette note » ; un assemblage seul dit son mot dans la tête (une réserve, une géométrie non conforme "
    "ne se lisent pas dans la couleur du taux), et l'en-tête des résultats ne le redit pas", r["elements"] == "" and r["statut_html"] == ""
    and re.search(rf'<span class="vd {C.STATUTS[niv0][0]}"[^>]*><i>.*?</i>{re.escape(C.STATUTS[niv0][1])}</span>', r["resultat"], re.S) is not None,
    r["statut_html"])
A.gerer_elements(e, "ajouter")
A.gerer_elements(e, "dupliquer", 0)
chk("compact : copier A1 (par son rang) — la copie s'insère juste après lui, et s'ouvre",
    [x["values"]["id_rep"] for x in e["assemblages"]] == ["A1", "A1 (copie)", "A2"] and e["actif"] == 1, [x["values"]["id_rep"] for x in e["assemblages"]])
u_ = e["assemblages"][2]["values"]
u_["V_Ed"] = 5000.0
r2 = A.resultat(e)
chk("compact : dès deux assemblages, le statut de l'en-tête est celui de la NOTE — le moins bon de ses éléments (A2, non conforme, n'est pas ouvert)",
    "Non conforme" in r2["statut_html"] and e["actif"] == 1 and A.niveau_R(r_de({"version": 1, "assemblages": [e["assemblages"][1]], "actif": 0})) != "r",
    r2["statut_html"])

# ---- la seconde passe (12/11/2026) : rien d'écrit deux fois à droite ; les aides de groupe sous ⓘ
chk("compact : les blocs ne répètent pas la tête — pas de ligne d'efforts (le kit cache la bande vide), et la ligne « Solutions » "
    "dit ce que les propositions gardent (25/11/2026)", h.count('<div class="et-bloc-ef"></div>') == 2 and CMP[-1] == A.PROPOSITION_GARDE
    and "taux estimé" not in h
    and _txt(PJ_.description(A._actif(A.nouvel_etat())["values"])) in _txt(re.search(r'<div class="et-rp mot redit">.*?</div><span>.*?</span></div>', h, re.S).group(0)),
    (h.count('<div class="et-bloc-ef"></div>'), CMP[-1]))
AIDES_GROUPE = {   # configuration → (titre du groupe, début de son aide, en texte À PLAT)
    "doubles_cornieres": ("Fixation des cornières", "Ailes A sur l'âme de la principale"),
    "doubles_cornieres_poteau": ("Fixation des cornières", "Ailes A sur le poteau"),
    "platine_about_poteau": ("Groupe · 2 files sur le poteau, 1 plan", "Les deux files sont symétriques"),
}
vus = {}
for cle in A.ordre():
    ec = {"version": 1, "assemblages": [A.nouvel_assemblage(cle)], "actif": 0}
    dd = A.resultat(ec)["donnees"]
    for m in re.finditer(r'<div class="grp">([^<]+) <span class="aide" title="([^"]*)">', dd):
        vus.setdefault(cle, {})[_html.unescape(m.group(1))] = _html.unescape(m.group(2))
    chk(f"compact · {cle} : plus aucun paragraphe d'aide ne reprend le texte d'un ⓘ de groupe",
        not any(C.aide(C.esc(t)) in dd or C.aide(t) in dd for t in vus.get(cle, {}).values()), list(vus.get(cle, {})))
chk("compact : l'aide d'un groupe se lit sous ⓘ (survol ou toucher), en texte à plat — « p3 ≥ tw,P + 2·rP + dw », sans balise",
    all(vus.get(cle, {}).get(titre, "").startswith(debut) for cle, (titre, debut) in AIDES_GROUPE.items())
    and "p3 ≥ tw,P + 2·rP + dw" in vus.get("platine_about_poteau", {}).get("Groupe · 2 files sur le poteau, 1 plan", "")
    and not any("<" in t for v in vus.values() for t in v.values()), {k: list(v) for k, v in vus.items()})
ep = {"version": 1, "assemblages": [A.nouvel_assemblage("doubles_cornieres")], "actif": 0}
dp = A.resultat(ep)["donnees"]
# (26/11/2026, le harnais SUIT : l'aide ne parle plus de « diamètres admis » — tous les diamètres du catalogue sont essayés)
chk("compact : dans « Options », le groupe « Prédimensionnement » porte son mode d'emploi sous ⓘ (les règles des solutions proposées, "
    "tous les diamètres essayés ; ce qu'une solution ne change jamais) ; la note de calcul y a sa case « Afficher les taux », cochée par défaut",
    re.search(r'<div class="grp">Prédimensionnement <span class="aide" title="Les règles des solutions proposées[^"]*Tous les diamètres du catalogue sont essayés', dp) is not None
    and "ne change jamais un effort" not in re.sub(r'title="[^"]*"', "", dp)
    and re.search(r'<input type="checkbox" data-chemin="note_taux"[^>]* checked', dp) is not None and A.LIBELLE_NOTE_TAUX in dp
    and dp.index('data-chemin="note_taux"') > dp.index('data-sec="op"'), dp[-600:])
A.modifier(ep, ["note_taux"], False)
chk("… la case décochée est une option de la NOTE (elle vaut pour tous ses assemblages, et se relit)",
    ep["note_taux"] is False and A.normaliser(ep)["note_taux"] is False and A.normaliser({"assemblages": ep["assemblages"]})["note_taux"] is True
    and re.search(r'<input type="checkbox" data-chemin="note_taux"[^>]* checked', A.resultat(ep)["donnees"]) is None)

# =====================================================================================================================
print("\n=== 13. Lot A, reprise : aide du « Personnalisé », matériau des benchmarks, refus hors tableau ===")
from acier.assemblages import materiau as MT_  # noqa: E402


def aides_perso():
    """[(configuration, nombre de champs f_y / f_u / β_w « Personnalisé » dont l'aide dit qu'ils sont communs)]."""
    out = []
    for cle in A.ordre():
        e_ = {"version": 1, "assemblages": [A.nouvel_assemblage(cle)], "actif": 0}
        k_ = next(k for k in ("nu_pl", "nu_C", "nu_S", "nu_w") if k in A.CONFIGS[cle].E.CHAMPS)   # (« nu_w » : les éclisses du joint)
        assert A.modifier(e_, ["v", k_], PERSO) is None
        dd = A.resultat(e_)["donnees"]
        n_ = 0
        for k in ("fy_u", "fu_u", "bw_u"):
            i = dd.find(f'data-chemin="v/{k}"')
            ligne_ = dd[dd.rfind('<div class="row', 0, i):i] if i > 0 else ""      # la ligne de saisie du champ
            m = re.search(r'<span class="aide" title="([^"]*)">', ligne_)
            n_ += bool(m) and "commun à toutes les pièces en « Personnalisé » ; repris de la première" in html.unescape(m.group(1))
        out.append((cle, n_))
    return out


# (A5) f_y, f_u et β_w « Personnalisé » sont COMMUNS à toutes les pièces, et la reprise ne vaut que pour la première
# (défaut antérieur, mécanisme inchangé) : l'aide de chaque champ le dit, dans les sept configurations
# (03/12/2026, le harnais SUIT) le joint par éclisses est boulonné : β_w n'y est pas saisi — deux champs, pas trois
def aides_attendues():
    return all(n_ == (2 if cle_ == "eclisses" else 3) for cle_, n_ in aides_perso())


chk("aide des champs f_y / f_u / β_w « Personnalisé » : « commun à toutes les pièces en Personnalisé ; repris de la "
    "première » — sept configurations, trois champs chacune ; le joint par éclisses, boulonné, n'a pas β_w : deux champs",
    aides_attendues() and len(aides_perso()) == 8, aides_perso())
_ap0 = A.AIDE_PERSO_ACIER
A.AIDE_PERSO_ACIER = ""
try:
    rouge = aides_attendues()
finally:
    A.AIDE_PERSO_ACIER = _ap0
chk("mutation « aide du Personnalisé sans la mention des champs communs » : le contrôle rougit", not rouge)


def cas_benchmark():
    """[(configuration, cas, phrase du matériau lue dans le titre ou la ligne de données, dite ?)] de chaque cas BM / VAL
    des bancs de comparaison (le pied de poteau : vérification complète et calcul à la main). (25/11/2026 : l'onglet
    « Validation » de l'écran est retiré — les bancs sont rejoués par les suites du dépôt ; la phrase reste celle que le
    moteur compose, là où l'écran Streamlit l'affiche.)"""
    out = []
    bancs = [(cle, A.CONFIGS[cle].bench.run_bench()) for cle in A.ordre() if cle != "platine_beton"]
    bancs += [("platine_beton", PIED.BCO.run_bench()), ("platine_beton (à la main)", {"cas": PIED.BMA.run_bench_manuel()["cas"]})]
    for cle, B in bancs:
        for c in B.get("bench", []) + B.get("valid", []) + B.get("cas", []):
            t = c["titre"] + " " + c.get("data", "")
            m = re.search(r"[Mm]atériau de l'exemple : .*?f_y \d+ / f_u \d+.*?\([^)]*\) — "
                          r"(?:une note prend [^—]*?ANB|le matériau d'une note)", t)
            out.append((cle, c["id"], m.group(0) if m else None, bool(m)))
    return out


# (A6) chaque cas de l'onglet Benchmark dit le MATÉRIAU de son exemple (un benchmark valide des formules ; une note,
# avec les mêmes données, prend le tableau 3.3 ANB)
_cb = cas_benchmark()
chk(f"bancs de comparaison : chacun des {len(_cb)} cas BM / VAL dit le matériau de son exemple (f_y / f_u et leur source)",
    len(_cb) >= 40 and all(p and vu for _, _, p, vu in _cb), [x for x in _cb if not (x[2] and x[3])][:3])
_dc = {(c, i): p for c, i, p, _ in _cb}
chk("… VAL-A des doubles cornières : « matériau de l'exemple : S355, f_y 355 / f_u 510 (EN 1993-1-1 tab. 3.1, sans "
    "épaisseur) — une note prend le tableau 3.3 ANB » ; BM1 : S275, 275 / 430",
    _dc.get(("doubles_cornieres", "VAL-A")) == "matériau de l'exemple : S355, f_y 355 / f_u 510 (EN 1993-1-1 tab. 3.1, "
    "sans épaisseur) — une note prend le tableau 3.3 ANB" and "S275, f_y 275 / f_u 430" in (_dc.get(("doubles_cornieres", "BM1")) or ""),
    (_dc.get(("doubles_cornieres", "VAL-A")), _dc.get(("doubles_cornieres", "BM1"))))
_ae0 = MT_.avec_exemple
MT_.avec_exemple = lambda texte, R, source=None: texte
try:
    rouge = all(p and vu for _, _, p, vu in cas_benchmark())
finally:
    MT_.avec_exemple = _ae0
chk("mutation « cas de benchmark sans son matériau » : le contrôle rougit", not rouge)

# (3e passe, D3) un « Personnalisé », ce sont les valeurs SAISIES : sa phrase le dit, et la source de la table
# (« EN 1993-1-1 tab. 3.1, sans épaisseur ») n'est attribuée qu'aux pièces qui la tiennent
PERSO_BM = ("matériau de l'exemple : « Personnalisé » (cornières), valeurs saisies f_y 430 / f_u 430 ; S275, f_y 275 / "
            "f_u 430 (EN 1993-1-1 tab. 3.1, sans épaisseur) — une note prend le tableau 3.3 ANB")


def perso_benchmark():
    """{(configuration, cas): phrase} des cas Benchmark dont une pièce est en « Personnalisé », et ceux dont un groupe
    « Personnalisé » ne dit pas « valeurs saisies » ou reçoit la source de la table (avant le « ; » suivant)."""
    cas = {(c, i): p for c, i, p, _ in cas_benchmark() if p and "« Personnalisé »" in p}
    faux = [k for k, p in cas.items() for g in p.split(" — ")[0].split(" ; ")
            if "« Personnalisé »" in g and ("valeurs saisies" not in g or "tab." in g or "tableau" in g)]
    return cas, faux


_pb, _pf = perso_benchmark()
chk("onglet Benchmark : un « Personnalisé » dit « valeurs saisies » et n'est pas attribué au tab. 3.1 — BM3 des "
    "doubles cornières et BM1' des doubles cornières sur poteau : « « Personnalisé » (cornières), valeurs saisies f_y "
    "430 / f_u 430 ; S275, f_y 275 / f_u 430 (EN 1993-1-1 tab. 3.1, sans épaisseur) — une note prend le tableau "
    "3.3 ANB »",
    set(_pb) == {("doubles_cornieres", "BM3"), ("doubles_cornieres_poteau", "BM1'")}
    and all(p == PERSO_BM for p in _pb.values()) and not _pf, (_pb, _pf))
_te0 = MT_.texte_exemple


def _texte_exemple_avant(R, source=MT_.SOURCE_EXEMPLES):
    """La phrase du commit de base 0439cc5 : une seule source, en fin de phrase, pour toutes les pièces."""
    groupes = {}
    for m in (R.get("materiau") or {}).values():
        nom = "« Personnalisé »" if m.get("nom") == PERSO else m.get("nom")
        pieces = groupes.setdefault((nom, m.get("fy"), m.get("fu")), [])
        if m.get("piece") and m["piece"] not in pieces:
            pieces.append(m["piece"])
    noms = [n for n, _, _ in groupes]
    parts = [f"{nom}{(' (' + ', '.join(p) + ')') if p and (noms.count(nom) > 1 or nom == '« Personnalisé »') else ''}, "
             f"f_y {fy:g} / f_u {fu:g}" for (nom, fy, fu), p in groupes.items()]
    return f"matériau de l'exemple : {' ; '.join(parts)} ({source[0]}) — {source[1]}"


MT_.texte_exemple = _texte_exemple_avant
try:
    _pb_m, _pf_m = perso_benchmark()
    rouge = set(_pb_m) == set(_pb) and all(p == PERSO_BM for p in _pb_m.values()) and not _pf_m
finally:
    MT_.texte_exemple = _te0
chk("mutation « un « Personnalisé » rangé sous la source du tab. 3.1 (phrase d'avant) » : le contrôle rougit",
    not rouge)

# (A9) une pièce au-delà du tableau de l'ANB : « Calcul impossible » et une phrase, sans nom de classe Python
e9 = etat_de("plat_ame")
assert A.modifier(e9, ["v", "tp_u"], "300") is None
# (25/12/2026, lot 3 — la suite SUIT : « Calcul impossible » est le MOT de la tête ; dessous, sa raison sur une ligne rouge (charte E19),
#  plus un cadre « verdict »)
RX_RAISON = re.compile(r'<div class="et-avis grave"><i>.*?</i><span>(.*?)</span></div>', re.S)
r9 = A.resultat(e9)["resultat"]
v9 = RX_RAISON.search(r9)
v9 = html.unescape(v9.group(1)) if v9 else ""
chk("plat d'âme tp = 300 mm : la tête dit « Calcul impossible », la ligne dessous « plat : S355 laminé de 300 mm, au-delà du tableau 3.3 ANB "
    "(250 mm) », sans « HorsTable » ni « Données incomplètes »",
    v9 == "plat : S355 laminé de 300 mm, au-delà du tableau 3.3 ANB (250 mm)" and 'class="verdict' not in r9
    and re.search(r'<span class="vd r"><i>.*?</i>Calcul impossible</span>', r9, re.S) is not None and r9.count("Calcul impossible") == 1, v9)
chk("… un autre calcul impossible garde « Données incomplètes » et son motif",
    A.motif_impossible("ValueError : x") == "Données incomplètes : ValueError : x")
_mi0 = A.motif_impossible
A.motif_impossible = lambda err: "Données incomplètes : " + err          # l'affichage d'avant : le message brut
try:
    m9 = RX_RAISON.search(A.resultat(e9)["resultat"])
    rouge = html.unescape(m9.group(1) if m9 else "") != v9
finally:
    A.motif_impossible = _mi0
chk("mutation « refus affiché brut (« Données incomplètes : HorsTable : … ») » : le contrôle rougit", rouge)

# =====================================================================================================================
print("\n=== 14. Lot B : une dimension décimale s'écrit à la virgule (écran, fenêtres, vues, texte, note PDF) ===")
# « platine 500×500×260.5 » (en-tête du pied, signalé par la contre-vérification) : les dimensions saisies ou proposées
# passent par le formateur de l'écran (acier.formats.nb, dont api_web.commun.nb est un nom), jamais par js_str ni « :g ».
# Seuls restent à point les renvois de clause (« Tab. 6.4 ») et les classes (« 8.8 ») : ce sont ceux de la note entière.
import pymupdf  # noqa: E402
from acier import formats as FMT_  # noqa: E402
from api_web import note_assemblages as NA_  # noqa: E402

_POINT = re.compile(r"(?<![\d.,§])\d+\.\d+(?![\d.])")
COMPLET_PIED = A.CONFIGS["platine_beton"].E.MODE_COMPLET
# (configuration, mode, saisies à décimale, ce qui doit se lire)
CAS_VIRGULE = [
    ("platine_beton", None, {"tp_u": "25,5", "N_Ed": "300,5"}, ["500×500×25,5", "500 × 500 × 25,5", "N = 300,5 kN"]),
    ("platine_beton", COMPLET_PIED, {"tp_u": "25,5", "w_x": "400,5", "bc_u": "900,5"},
     ["500×500×25,5", "wx = 400,5", "massif 900,5×900"]),
    ("plat_ame", None, {"tp_u": "10,5", "a_w": "5,5", "V_Ed": "125,5"}, ["190 × 100 × 10,5", "a = 5,5 mm", "V = 125,5 kN"]),
    ("platine_about", None, {"tp_u": "10,5", "p3_u": "90,5"}, ["190 × 150 × 10,5", "p3 = 90,5 mm"]),
    ("plat_ame_poteau", None, {"tp_u": "10,5"}, ["290 × 100 × 10,5", "290×100×10,5"]),
    ("platine_about_poteau", None, {"tp_u": "10,5"}, ["290 × 220 × 10,5", "290×220×10,5"]),
    ("doubles_cornieres_poteau", None, {"LC_u": "290,5"}, ["hc 290,5", "hc = 290,5 mm"]),
    ("doubles_cornieres_poteau", None, {"corn_u": PERSO, "k1_u": "100,5", "kt_u": "10,5"}, ["L100,5×100×10,5", "tc = 10,5 mm"]),
    ("doubles_cornieres", None, {"LC_u": "190,5", "M_Ed": "1,5"}, ["hc 190,5", "M = 1,5 kNm"]),
    # (intégration du lot B, point 24 : « tc = 11 » pour 10,5 mm — l'arrondi à l'entier d'une épaisseur saisie ; « tc = 10,5 mm »)
    ("doubles_cornieres", None, {"corn_u": PERSO, "k1_u": "100,5", "kt_u": "10,5"}, ["L100,5×100×10,5", "tc = 10,5 mm"]),
]


def _textes_html(s):
    s = str(s)
    titres = " ".join(html.unescape(t) for t in re.findall(r'title="([^"]*)"', s))
    return html.unescape(re.sub(r"<[^>]+>", " ", re.sub(r"<style.*?</style>", " ", s, flags=re.S))) + " " + titres


def _sorties(e):
    r = A.resultat(e)
    out = {k: _textes_html(r.get(k, "")) for k in ("resultat", "volets", "statut_html", "donnees", "elements")}
    out["vues"] = " ".join(_textes_html(v.get("svg", "")) + " " + _textes_html(v.get("entete", "")) for v in r["vues"])
    el = A._actif(e)
    R = A.calculer(A._cfg(el), el)[0]
    # (l'export texte du moteur — l'écran Streamlit le montre ; le site ne le montre plus, 25/11/2026)
    out["texte"] = importlib.import_module(A.pour(A._cfg(el), R).S.__name__.rsplit(".", 1)[0] + ".texte").construire_texte(R)
    doc = pymupdf.open(stream=NA_.document(e, {"nom_projet": "Essai"}), filetype="pdf")
    out["pdf"] = " ".join(" ".join(p.get_text() for p in doc).split())
    return {k: " ".join(v.replace(" ", " ").split()) for k, v in out.items()}


def ctl_virgule(cas=CAS_VIRGULE):
    """Les écarts : un nombre à point qui n'est pas dans la même note aux dimensions entières, ou une écriture attendue
    absente de l'écran et de la note."""
    ecarts = []
    for cle, mode, saisies, attendus in cas:
        e0 = etat_de(cle)
        if mode:
            assert A.modifier(e0, ["v", "mode"], mode) is None
        base = {k: set(_POINT.findall(t)) for k, t in _sorties(e0).items()}
        e = copy.deepcopy(e0)
        for k, v in saisies.items():
            assert A.modifier(e, ["v", k], v) is None, (cle, k)
        s = _sorties(e)
        el_ = A._actif(e)
        R_ = A.calculer(A._cfg(el_), el_)[0]
        # les renvois de clause des vérifications (« §6.2.4 Tab. 6.2 ») : une saisie peut en ACTIVER une que la note
        # de base n'affichait pas (le tronçon en T des ailes A sous MEd, depuis le 25/11/2026)
        clauses = set(_POINT.findall(" ".join(f"{c.ref} {c.formula}" for c in R_.checks))) if R_ is not None else set()
        for k, t in s.items():
            for m in _POINT.finditer(t):
                if m.group(0) not in base[k] and m.group(0) not in clauses:
                    ecarts.append(f"{cle}{' complet' if mode else ''} · {k} : « {t[max(0, m.start() - 40):m.end() + 10]} »")
        tout = " ".join(s.values())
        ecarts += [f"{cle}{' complet' if mode else ''} : « {a} » absent" for a in attendus if a not in tout]
    return ecarts


ec = ctl_virgule()
chk(f"lot B : les dimensions et efforts décimaux s'écrivent à la virgule dans l'en-tête, les pièces, les fenêtres, les "
    f"vues, le texte et la note PDF des {len(set(c[0] for c in CAS_VIRGULE))} assemblages (« platine 500×500×25,5 », "
    f"« hc 190,5 », « V = 125,5 kN ») ; à point, seuls les renvois de clause", not ec, ec[:4])
# formats.nb / formats.fixe : copies NOMMÉES de commun._nb / commun._fixe (le moteur n'importe pas l'écran, et l'écran
# n'importe pas acier/formats.py : il entrerait dans l'empreinte de tous les modules) — ce contrôle les lie. (lot DH,
# étape 4, T2 : le signe moins d'un nombre ÉCRIT est « − » ; commun.nb = le signe du moteur, acier.ecriture.signe, posé
# sur commun._nb — la copie de formats.nb, appelé et jamais modifié, qui garde le trait d'union d'une valeur de champ.
# Le contrôle SUIT : avant, il comparait commun.nb, « −1 » contre « -1 ».)
import numpy as _np  # noqa: E402
from acier import ecriture as _EC  # noqa: E402
_VALEURS = [0, 1, -1, 0.5, -0.5, 0.4, -0.4, -0.0, -0.0001, 1.25, 2.675, 0.0625, 12.30, 120.0, 210000, 1e20, 1e30, 260.5, 8.43,
            1234.5678, -1234.5, 1 / 3, 2 / 3, 1e-7, _np.float32(0.1), _np.int64(7), float("nan"), float("inf"), None]
_dif = [(x, d, C._nb(x, d), FMT_.nb(x, d)) for x in _VALEURS for d in (0, 1, 2, 3, 6) if C._nb(x, d) != FMT_.nb(x, d)]
_dif += [(x, d, C.nb(x, d), _EC.signe(FMT_.nb(x, d))) for x in _VALEURS for d in (0, 1, 2, 3, 6)
         if C.nb(x, d) != _EC.signe(FMT_.nb(x, d))]
_dif += [(x, d, C._fixe(x, d), FMT_.fixe(x, d)) for x in _VALEURS if x is not None and math.isfinite(float(x)) for d in (0, 1, 3, 6)
         if C._fixe(x, d) != FMT_.fixe(x, d)]


def _ecarts_copie(nb_moteur):
    return [(x, d) for x in _VALEURS for d in (0, 1, 2, 3, 6) if C._nb(x, d) != nb_moteur(x, d)]


_dif += _ecarts_copie(FMT_.nb)
chk(f"… un seul formateur : acier.formats.nb et .fixe écrivent comme commun._nb et commun._fixe, et commun.nb y pose le "
    f"signe « − » du moteur ({len(_VALEURS)} valeurs, demies exactes, numpy, très grands, non finis ; « −1 », « −1234,5 »)",
    not _dif and C.nb(-1, 0) == "\u22121" and C._nb(-1, 0) == "-1", _dif[:4])
chk("mutation « la copie du moteur écrit au point » : le contrôle de la copie rougit",
    _ecarts_copie(lambda x, d=3: FMT_.nb(x, d).replace(",", ".")) != [])
from acier.assemblages.pied_poteau.platine_beton.manuel import note as _NM  # noqa: E402
from acier.assemblages.poutre_poutre.plat_ame import texte as _TPA  # noqa: E402
from acier.assemblages.poutre_poutre.doubles_cornieres import moteur as _MDC  # noqa: E402
from acier.assemblages.poutre_poteau.doubles_cornieres_poteau import moteur as _MDC2  # noqa: E402
from acier import js as JS_  # noqa: E402
_au_point = lambda x, dec=3: JS_.js_str(x)  # noqa: E731
for nom, mod, sous in [("phrase de l'en-tête (acier/projet.description, « :g »)", PJ_, None),
                       ("en-tête de la note du pied, calcul manuel (« Platine 500×500×25.5 »)", _NM, "platine_beton"),
                       ("pièces et fenêtres des attaches poutre–poutre (api_web/assemblages_poutre)", PP, "plat_ame"),
                       ("texte du plat d'âme (« plat 190x100x10.5 »)", _TPA, "plat_ame"),
                       ("cornière personnalisée (« L100.5x100x10.5 »)", _MDC, "doubles_cornieres"),
                       # (intégration du lot B, point 24) la cornière personnalisée et son épaisseur (« tc = 10,5 mm ») sur poteau
                       ("cornière personnalisée sur poteau (« L100.5x100x10.5 », « tc = 10.5 »)", _MDC2, "doubles_cornieres_poteau")]:
    avant = mod.nb
    mod.nb = _au_point
    try:
        rouge = ctl_virgule([c for c in CAS_VIRGULE if sous is None or (c[0] == sous and c[1] is None)][-2:]) != []
    finally:
        mod.nb = avant
    chk(f"mutation « {nom} au point » : le contrôle rougit", rouge)

# … et les libellés du PRÉDIMENSIONNEMENT (« M20, 3 rangées, plat 190 × 10 », liste des propositions de l'écran) : le même
# formateur. Aucune proposition n'a aujourd'hui de décimale (pinces au multiple de 5, épaisseurs et ailes du catalogue) :
# contrôle direct, sur une proposition à décimales.
from acier.js import AttrDict as _AD  # noqa: E402
from acier.assemblages.poutre_poutre.plat_ame import moteur as _MPA1  # noqa: E402
from acier.assemblages.poutre_poutre.platine_about import moteur as _MPB1  # noqa: E402
from acier.assemblages.poutre_poteau.plat_ame_poteau import moteur as _MPA2  # noqa: E402
from acier.assemblages.poutre_poteau.platine_about_poteau import moteur as _MPB2  # noqa: E402
from acier.assemblages.poutre_poteau.doubles_cornieres_poteau import moteur as _MDC2  # noqa: E402
_MOTEURS_PREDIM = [("plat d'âme", _MPA1), ("platine d'about", _MPB1), ("doubles cornières", _MDC),
                   ("plat d'âme sur poteau", _MPA2), ("platine d'about sur poteau", _MPB2),
                   ("doubles cornières sur poteau", _MDC2)]
_PROPOSITION = _AD(b={"n": "M20"}, n=3, hp=190.5, prop=_AD(tp=10.5, bp=150.5, leg=100.5, tC=10.5))


def ctl_libelles_predim():
    ec = []
    for nom, mod in _MOTEURS_PREDIM:
        txt = mod.solution_label(_PROPOSITION)
        if hasattr(mod, "nom_cornière_proposee"):
            txt += " | " + mod.nom_cornière_proposee(_PROPOSITION)
        if _POINT.search(txt) or "10,5" not in txt:
            ec.append(f"{nom} : « {txt} »")
    return ec


ec = ctl_libelles_predim()
chk("lot B : les libellés du prédimensionnement des six attaches s'écrivent à la virgule (« M20, 3 rangées, plat 190,5 × "
    "10,5 », « L100,5x100,5x10,5 »)", not ec, ec)
for nom, mod in _MOTEURS_PREDIM:
    avant = mod.nb
    mod.nb = _au_point
    try:
        rouge = ctl_libelles_predim() != []
    finally:
        mod.nb = avant
    chk(f"mutation « libellé du prédimensionnement ({nom}) au point » : le contrôle rougit", rouge)

# (25/11/2026) les PROPOSITIONS de l'écran (leur nom dans la liste, leur géométrie sous la liste) : le même formateur — une
# pince ou une épaisseur à décimale s'écrit à la virgule
_PO_ = sys.modules["api_web.assemblages_poteau"]
_V_PROP = dict(n1_u=3, n2_u=2, n1S_u=3, n2S_u=1, n1P_u=3, n2P_u=1, boulon_u="M20", classe="HR", hp_u=190.5, bp_u=150.5, tp_u=10.5,
               a_w=5.5, e1_u=40.5, p1_u=60.5, e2b_u=40.5, p2_u=60.5, p3_u=90.5, corn_u="L100x100x10", LC_u=190.5, e1S_u=40.5,
               p1S_u=60.5, gA_u=45.5, fix_S="Boulonnée", fix_P="Boulonnée", orient="")


def ctl_mots_propositions():
    ec = []
    for nom, f in (("nom du plat", PP.nom_plat), ("détail du plat", PP.detail_plat), ("nom de la platine", PP.nom_platine),
                   ("détail de la platine", PP.detail_platine), ("détail des cornières", PP.detail_cornieres),
                   ("détail des cornières sur poteau", _PO_.detail_cornieres)):
        txt = f(_V_PROP)
        if _POINT.search(txt) or ",5" not in txt:
            ec.append(f"{nom} : « {txt} »")
    return ec


ec = ctl_mots_propositions()
chk("les mots des propositions du prédimensionnement à la virgule (« 3×2 M20 · plat 190,5×150,5×10,5 », « e1 40,5 / p1 60,5 »)", not ec, ec)
avant = PP.nb
PP.nb = _au_point
try:
    rouge = ctl_mots_propositions() != []
finally:
    PP.nb = avant
chk("mutation « mots des propositions au point » : le contrôle rougit", rouge)

# =====================================================================================================================
# (lot DH, étape 4, P8 — K2.6 des assemblages, décision Q3 a) Les REPÈRES INTERNES de l'écran : ce que l'œil lit à
# chaque pas des cas de référence (texte, infobulles, messages) est lu par les motifs du JUGE COMMUN des notes
# (tests/outils_notes/juge_sans_taux.regle, IMPORTÉ, jamais recopié), comme test_api_web_profil_resultat § 9. Avant :
# « … : interprétation de l'outil » (une référence de vérification), « l'écran Streamlit les calculerait en silence »
# (le bloc « À corriger »). Les étiquettes de nature « EC + INT » restent : une légende, pas un repère.


def reperes_assemblages():
    sys.path.insert(0, os.path.join(RACINE, "tests"))
    from outils_gardes import rejeu as RJ
    from outils_notes import juge_sans_taux as JST
    M_ = RJ.cas_reference()
    vus, n = [], 0
    for c in M_.CAS.get("assemblages", []):
        _e, _rep, reps = RJ.rejouer("assemblages", c["pas"])
        for r in reps:
            if r is None or not r.get("ok"):
                continue
            n += 1
            for _ch, surf, tx in RJ.lus(r):
                vus += [(c["nom"][:50], surf, m, (tx or "")[:140]) for m in JST.regle(tx or "")]
    return vus, n


_vus26, _n26 = reperes_assemblages()
chk(f"K2.6 · l'écran des assemblages ne porte aucun repère interne ({_n26} réponses des cas de référence lues)",
    _n26 > 0 and not _vus26, _vus26[:4])
from acier.assemblages.poutre_poutre.doubles_cornieres import notation as _NO26  # noqa: E402
_NO26._REMPLACEMENTS.append(("hyp. méthode", "hyp. de l'outil"))
try:
    _rouges26, _n = reperes_assemblages()
finally:
    _NO26._REMPLACEMENTS.pop()
chk(f"mutation « hyp. de l'outil » remise dans les références courtes de l'écran : le contrôle K2.6 rougit ({len(_rouges26)})",
    any(m == "repère interne « l'outil »" for _c, _s, m, _t in _rouges26), _rouges26[:2])

print("\n=== 15. Une information se lit UNE fois (25/12/2026, charte E16, E19, E26) ===")
# Le propriétaire, 26/11/2026 : « ça ne sert à rien de l'afficher alors qu'en dessous on le voit ». Le MOT du verdict est dans la tête, à
# droite du repère (son taux au survol) ; le taux ÉCRIT est celui de la ligne qui gouverne, sous le filet bleu ; la bande du bloc
# « Vérifications » ne redit ni l'un ni l'autre ; sans calcul, la tête dit le mot et UNE ligne dessous dit pourquoi.
RX_MOT_ASM = re.compile(r'<div class="et-rp mot(?: redit)?"><div class="l"><b>[^<]*</b><span class="vd (\w)"(?: title="([^"]*)")?><i>.*?</i>([^<]+)</span></div>', re.S)
RX_AVIS_ASM = re.compile(r'<div class="et-avis( grave)?"[^>]*><i>.*?</i><span[^>]*>(.*?)</span></div>', re.S)


def ctl_une_fois_asm() -> list:
    """Les fautes de l'écran contre « une information se lit une fois » : les configurations poutre-poutre calculées, puis les trois états
    sans calcul (une dimension vide, une saisie refusée, un calcul impossible)."""
    f = []
    for cle in POUTRE_POUTRE:
        e_ = etat_de(cle)
        R_ = r_de(e_)
        res_ = A.resultat(e_)
        x = res_["resultat"]
        mot = RX_MOT_ASM.search(x)
        niv = A.niveau_R(R_)
        if res_["statut_html"]:
            f.append(f"{cle} : l'en-tête des résultats redit le mot d'un assemblage seul : {res_['statut_html'][:80]}")
        ecrit = f"{C.pc(A.taux(A.eta_R(R_)))}{C.NBSP}%"
        if not mot or (mot.group(1), mot.group(3)) != C.STATUTS[niv] or html.unescape(mot.group(2) or "") != ecrit:
            f.append(f"{cle} : la tête ne dit pas le mot du verdict et son taux au survol : {mot and mot.groups()}")
        if '<span class="n">Vérifications</span><span class="e"></span>' not in x:
            f.append(f"{cle} : la bande du bloc « Vérifications » redit le mot ou le taux")
        if 'class="verdict' in x or "chip xl" in x:
            f.append(f"{cle} : un cadre de verdict ou une grande pastille")
        gov = re.findall(r'<div class="el vc gov"[^>]*><div class="l1">.*?<span class="pct \w"[^>]*>([^<]*)</span>', x, re.S)
        if len(gov) != 1 or (R_.verified and not geometrie_gouverne(R_) and html.unescape(gov[0]) != ecrit):
            f.append(f"{cle} : la ligne qui gouverne {gov} ≠ une ligne à {ecrit}")
    # sans calcul : le mot dans la tête, UNE ligne dessous, plus de cadre
    e_ = etat_de("plat_ame")
    A._actif(e_)["values"]["V_Ed"] = None
    x = A.resultat(e_)["resultat"]
    av = RX_AVIS_ASM.findall(x)
    if not RX_MOT_ASM.search(x) or RX_MOT_ASM.search(x).group(3) != "À compléter" or 'class="verdict' in x or len(av) != 1 or not av[0][0] \
            or "<b>À corriger</b>" not in av[0][1] or 'class="msg grave"' not in x:
        f.append(f"saisie refusée : {RX_MOT_ASM.search(x) and RX_MOT_ASM.search(x).groups()} · {av}")
    e_ = etat_de("plat_ame")
    vides0 = A.dimensions_vides
    A.dimensions_vides = lambda cfg, u: [next(iter(cfg.dimensions))]
    try:
        x = A.resultat(e_)["resultat"]
    finally:
        A.dimensions_vides = vides0
    av = RX_AVIS_ASM.findall(x)
    if not RX_MOT_ASM.search(x) or RX_MOT_ASM.search(x).group(3) != "À compléter" or 'class="verdict' in x or len(av) != 1 or av[0][0] \
            or "<b>Dimensions à saisir</b>" not in av[0][1] or "et-bloc" in x:
        f.append(f"dimension vide : {RX_MOT_ASM.search(x) and RX_MOT_ASM.search(x).groups()} · {av}")
    return f


chk("une information se lit UNE fois : la tête dit le MOT du verdict (son taux au survol), ni l'en-tête des résultats ni la bande du bloc « Vérifications » ne le redisent, "
    "UNE ligne sous le filet bleu porte le taux écrit ; sans calcul (saisie refusée, dimension vide), le mot dans la tête et UNE ligne dessous",
    ctl_une_fois_asm() == [], ctl_une_fois_asm())
_statut0 = A._statut_note
A._statut_note = lambda bilans: C.statut(C.pire_niveau(b["niveau"] for b in bilans))
try:
    _r = ctl_une_fois_asm()
finally:
    A._statut_note = _statut0
chk("mutation vue rouge : l'en-tête des résultats redit le mot d'un assemblage seul", any("l'en-tête des résultats redit" in x for x in _r), _r)
_bloc0 = A.E.bloc
A.E.bloc = lambda i, titre, cls, etat_txt, *a, **k: _bloc0(i, titre, cls, f"Conforme · 80{C.NBSP}%" if titre == "Vérifications" else etat_txt, *a, **k)
try:
    _r = ctl_une_fois_asm()
finally:
    A.E.bloc = _bloc0
chk("mutation vue rouge : la bande du bloc « Vérifications » redit « Conforme · 80 % »", any("redit le mot ou le taux" in x for x in _r), _r)
_tete0 = A.E.tete_resultats
A.E.tete_resultats = lambda nom, dims, verdict="", survol="", redit=False: _tete0(nom, dims)
try:
    _r = ctl_une_fois_asm()
finally:
    A.E.tete_resultats = _tete0
chk("mutation vue rouge : la tête ne dit plus le mot du verdict", any("la tête ne dit pas le mot" in x for x in _r) and any("saisie refusée" in x for x in _r), _r)
_avis0 = A.C.avis
A.C.avis = lambda objet, raison="", bouton="", grave=False, calcul="": f'<div class="verdict"><div class="gov">{objet}</div></div>'
try:
    _r = ctl_une_fois_asm()
finally:
    A.C.avis = _avis0
chk("mutation vue rouge : sans calcul, la raison revient dans un cadre « verdict »", any("saisie refusée" in x for x in _r) and any("dimension vide" in x for x in _r), _r)

print(f"\nRÉSULTAT : {len(OK)} OK, {len(KO)} échec(s)")
for nom, info in KO:
    print("   -", nom, "|", str(info)[:300])
sys.exit(1 if KO else 0)
