# -*- coding: utf-8 -*-
"""La famille PIED DE POTEAU du module « Assemblages métalliques » du site (api_web/assemblages_pied.py) : platine sur
béton, calcul « platine à la main » et vérification complète. Ce que le site calcule et affiche est ce que calcule et
affiche l'écran Streamlit ; chaque contrôle rougit si l'on retire ce qu'il protège.

  1. La configuration et son cadre Données : chaque champ que l'écran Streamlit montre (entrees.champ_visible) est
     dans le cadre, et seulement lui, dans les deux modes (ETA, tube, profilé et acier personnalisés) ; les tables
     du calcul à la main (boulons, éléments, raidisseurs) et la grille à poser.
  2. Les copies NOMMÉES de l'écran Streamlit, rejouées avec un faux « st » : options courtes, aides, périmètre,
     état de la bascule, boulon ajouté, grille posée, « l'épaisseur de la platine, le calcul à la main »
     (bloc_platine, bloc_etat, detail_main), paramètres retenus, répartition, efforts des tiges, cas « Charger ces
     données », légende du Tableau 3.3, bascule de mode (ecran_saisie.changer_mode).
  3. La parité du calcul (fichier → saisies → moteur), chemin de l'écran Streamlit et chemin du site, au bit près,
     sur des jeux qui couvrent les deux modes : boulons, éléments de chaque type, raidisseurs, rotations, critère,
     appui, point d'application, grilles, tube, ETA, périmètre complet, profilé personnalisé vide.
  4. L'écran Streamlit LUI-MÊME (AppTest, préfixe ppb_) : des jeux des deux modes chargés comme le fait « Ouvrir » ;
     son résultat a l'empreinte de celui du site.
  5. Ce que le site affiche = le moteur : verdict, lignes par pièce, lignes d'information grises, les quatre
     critères de l'épaisseur, E_d / R_d dans chaque fenêtre, détail des formules et ligne η, alertes, dessins (plan,
     coupes, domaine) au caractère près, vues Efforts / Répartition — ni Note, ni Méthode, ni Validation (25/11/2026 :
     la toile ne garde que les vues de résultat ; ce que la vérification ne couvre pas est au pied de chaque fenêtre
     de calcul ; les bancs sont rejoués par les suites du dépôt. Le harnais SUIT).
  6. La saisie : tables (ajouter, retirer jusqu'au dernier, écrire), refus (dimension négative, rotation 45°, type
     inconnu), grille, bascule de mode acceptée ou refusée (raison dite, note intacte), exemples, réinitialisation,
     visserie par défaut de l'attache, configuration changée.
  7. Les sélecteurs (tige, poteau) et l'échappement.
  8. Mutations : abîmer une copie nommée ou le calcul fait rougir.
  9. (CONTRAT_SEPT=1) Le contrat commun (tests/test_api_web_modules.py) rejoué avec une note neuve de CHACUNE des
     configurations du site (les sept du catalogue et le joint par éclisses), et du pied de poteau en vérification
     complète.

    /usr/bin/python3.12 tests/test_api_web_assemblages_pied.py        (streamlit requis pour 2 et 4)
"""
import contextlib
import copy
import html
import importlib
import io
import json
import logging
import math
import os
import random
import re
import subprocess
import sys

RACINE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.chdir(RACINE)
sys.path.insert(0, RACINE)
sys.path.insert(0, os.path.join(RACINE, "tests"))

from acier.bibliotheques import DB, PERSO  # noqa: E402
from api_web import assemblages as A  # noqa: E402
from api_web import assemblages_pied as PI  # noqa: E402
from api_web import commun as C  # noqa: E402
import ecarts_dessin as ED  # noqa: E402
from outils_gardes import lu_ecran as LU  # noqa: E402

OK, KO = [], []
TIRAGES = int(os.environ.get("TIRAGES", "40"))       # jeux tirés au hasard (partie 3)
CAS_ECRAN = int(os.environ.get("CAS_ECRAN", "8"))    # jeux rejoués dans l'écran Streamlit, par mode (partie 4)
PAQ = "acier.assemblages.pied_poteau.platine_beton"
E = PI.E
CFG = A.CONFIGS["platine_beton"]


def chk(nom, cond, info=""):
    (OK if cond else KO).append((nom, info))
    print(("OK   " if cond else "ÉCHEC ") + nom + (f"   [{str(info)[:300]}]" if info and not cond else ""))


def ecran(nom):
    return importlib.import_module(f"{PAQ}.{nom}")


def etat_de(values=None, **el):
    """Une note d'un pied de poteau, lue comme un fichier (les défauts de la configuration)."""
    return A.normaliser({"assemblages": [dict({"type": "platine_beton", "values": values or {}}, **el)], "actif": 0})


def neuf(complet=False):
    e = {"version": 1, "assemblages": [A.nouvel_assemblage("platine_beton")], "actif": 0}
    if complet:
        assert A.modifier(e, ["v", "mode"], E.MODE_COMPLET) is None
    return e


def r_de(e):
    el = A._actif(e)
    return A.calculer(A._cfg(el), el)[0]


def texte(s):
    return html.unescape(re.sub(r"<[^>]+>", "", str(s)))


def plat(s):
    """Un texte d'écran comparable : sans balises, « <br> » = espace, sans espaces de milliers."""
    return re.sub(r"[  ]", "", texte(str(s).replace("<br>", " ")))


# ------------------------------------------------------------------ l'empreinte d'un résultat
def _x(v):
    return repr(v) if isinstance(v, float) else v


def empreinte(R):
    """Tout ce que l'écran montre d'un résultat, flottants en repr (égalité AU BIT) ; le pied y ajoute l'épaisseur
    requise et ses critères, l'effort de chaque tige."""
    if R is None:
        return None
    d = {"eta_max": _x(R.eta_max), "verified": R.verified, "statut": R.statut, "geo_ok": R.get("geo_ok"),
         "dist_ok": R.get("dist_ok"), "gov": R.gov.label if R.gov else None, "mode": R.get("mode"),
         "reserve": R.get("reserve")}
    d["checks"] = [(c.grp, c.key, c.label, bool(c.active), bool(c.ok), _x(c.eta), _x(c.Ed), _x(c.Rd)) for c in R.checks]
    d["alerts"] = [(a.id, bool(a.block)) for a in R.alerts]
    d["dist"] = [(x.lab, _x(x.val), _x(x.min), _x(x.max), bool(x.ok)) for x in (R.get("dist") or [])]
    P = R.get("plaque") or {}
    d["plaque"] = {k: _x(P.get(k)) for k in ("t_req", "t_T", "t_S", "t_c", "t_b", "t_N", "t_M") if k in P}
    d["tiges"] = [(_x(t.get("x")), _x(t.get("y")), _x(t.get("T"))) for t in (R.get("tiges") or [])]
    return d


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
def element_tire(rng):
    t = rng.choice(E.TYPES_ELEM)
    e = E.element_defaut(t)
    e.update(x=rng.choice([0, 0, 0, 20, -40]), y=rng.choice([0, 0, 0, 30, -25]), rot=rng.choice([0, 0, 90]))
    if t == E.TYPE_I:
        e["prof"] = rng.choice(["HEA 200", "HEA 300", "HEB 240", "IPE 300", PERSO])
    e.update(h=rng.choice([140, 200, 260]), b=rng.choice([100, 150, 200]), t=rng.choice([6, 8, 10]), d=rng.choice([60, 120, 160]),
             tw=rng.choice([7, 9]), tf=rng.choice([10, 14]), r=rng.choice([0, 12]))
    return e


def tirage(rng):
    """Un jeu de saisies BRUT (comme un fichier) des deux modes."""
    d = E.defaults()
    complet = rng.random() < 0.4
    d["mode"] = E.MODE_COMPLET if complet else E.MODE_MANUEL
    for k, f in E.CHAMPS.items():
        if k.startswith("id_") or k == "mode":
            continue
        r = rng.random()
        if f["t"] == "s" and r < 0.2:
            d[k] = rng.choice(list(f["o"]))
        elif f["t"] == "n" and isinstance(d.get(k), (int, float)) and r < 0.25 and k not in ("n_ax", "n_ay"):
            x = d[k] * rng.choice([0.6, 0.8, 0.9, 1.1, 1.3, 1.6])
            d[k] = round(x, rng.choice([0, 1])) if abs(x) > 2 else round(x, 2)
            if rng.random() < 0.15:
                d[k] = str(d[k]).replace(".", ",")
    d["mode"] = E.MODE_COMPLET if complet else E.MODE_MANUEL
    for k in ("N_Ed", "Mx_Ed", "My_Ed", "Vx_Ed", "Vy_Ed"):
        if rng.random() < 0.3:
            d[k] = rng.choice([-1, 1]) * rng.choice([0, 20, 60, 150, 400])
    if complet:
        d["n_ax"], d["n_ay"] = rng.choice([1, 2, 2, 3]), rng.choice([1, 2, 2, 3, 4])
        if d["n_ax"] == 1 and d["n_ay"] == 1:
            d["n_ay"] = 2
        if rng.random() < 0.15:
            d["forme"] = E.FORME_RHS
            d.update(h_u=rng.choice([200, 250]), b_u=rng.choice([200, 150]), t_u=rng.choice([8, 10, None]))
        elif rng.random() < 0.15:
            d["prof_c"] = PERSO
            if rng.random() < 0.5:
                d.update(h_u=None, b_u=None, tw_u=None, tf_u=None)       # vides : vérification suspendue
            else:
                p = rng.choice(DB["profils"])
                d.update(h_u=p["h"], b_u=p["b"], tw_u=p["tw"], tf_u=p["tf"], r_u=p["r"])
        else:
            d["prof_c"] = rng.choice(["HEA 200", "HEA 300", "HEB 300", "HEB 400", "IPE 400"])
    else:
        bp, lp = float(str(d["bp_u"]).replace(",", ".")), float(str(d["lp_u"]).replace(",", "."))
        if rng.random() < 0.5:
            nx, ny = rng.choice([2, 3]), rng.choice([2, 3])
            d["tiges"] = [dict(x=float(x), y=float(y)) for (x, y, _i, _j) in PI.GE.positions_tiges(nx, ny, bp * 0.75, lp * 0.75)]
        else:
            d["tiges"] = [dict(x=round(rng.uniform(-bp / 2 + 50, bp / 2 - 50)), y=round(rng.uniform(-lp / 2 + 50, lp / 2 - 50)))
                          for _ in range(rng.choice([2, 3, 4, 6]))]
        d["elems"] = [element_tire(rng) for _ in range(rng.choice([1, 1, 1, 2]))]
        d["raid"] = [dict(E.raidisseur_defaut(), dir=rng.choice(E.DIRS_RAID), x=rng.choice([150, -150, 0]),
                          y=rng.choice([0, 145, -145])) for _ in range(rng.choice([0, 0, 1, 2]))]
        d["xN"], d["yN"] = rng.choice([0, 0, 30]), rng.choice([0, 0, -20])
    return d


def jeux(n, graine=1):
    """Défauts des deux modes, cas de validation (complets et manuels), puis tirages."""
    out = [("défaut (calcul manuel)", E.defaults()), ("défaut (complet)", dict(E.defaults(), mode=E.MODE_COMPLET)),
           ("fichier sans mode (complet)", {"N_Ed": 250})]
    out += [(f"cas {i}", d) for i, _lab, d in PI.exemples()]
    rng = random.Random(f"pied-{graine}")
    return out + [(f"tirage {i}", tirage(rng)) for i in range(n)]


def chemin_streamlit(src):
    """Ce que fait l'écran Streamlit d'un fichier : entrees.charger_json, chaque clé par carte.valeur_widget (les
    listes telles quelles), puis interface.show : carte.dimensions_vides, carte.provisoire, compute."""
    from acier.assemblages import carte as kit
    es = ecran("ecran_saisie")
    brut = E.charger_json(src)
    D = es.description(brut)
    u = {k: es.valeur_widget(k, brut.get(k)) for k in E.CLES}
    vides = kit.dimensions_vides(D, u)
    try:
        R = ecran("interface").compute(kit.provisoire(D, u) if vides else u)
        err = None
    except Exception as e:  # noqa: BLE001
        R, err = None, type(e).__name__
    return u, sorted(vides), R, err


def chemin_site(src, mod=A):
    try:
        e = mod.normaliser({"assemblages": [{"type": "platine_beton", "values": src}], "actif": 0})
    except ValueError as x:
        return None, None, None, f"refus : {x}"
    el = e["assemblages"][0]
    R, vides, err = mod.calculer(mod.CONFIGS["platine_beton"], el)
    return el["values"], sorted(vides), R, (err.split(" :")[0] if err else None)


def comparer_parite(cas, mod=A):
    out = []
    for nom, src in cas:
        u1, v1, R1, e1 = chemin_streamlit(src)
        u2, v2, R2, e2 = chemin_site(src, mod)
        if u2 is None:
            out.append((nom, "le site refuse le fichier", e2))
            continue
        du = [k for k in u1 if k not in E.LISTES and _x(u1[k]) != _x(u2.get(k))]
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


# ------------------------------------------------------------------ le faux « st »
class FauxSt:
    """Un « st » qui enregistre au lieu d'afficher ; les tableaux arrivent par les fonctions remplacées."""

    def __init__(self, etat=None):
        self.tables, self.textes, self.statuts = [], [], []
        self.session_state = etat if etat is not None else {}

    def markdown(self, x="", *a, **k):
        self.textes.append(x)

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
def faux_st(M, etat=None):
    """Le module d'écran ``M`` avec un faux « st » : tableau_html / tableau_md rendent leurs lignes, taux_html rend
    (« η », taux, vérifié), bloc_statut_ligne s'enregistre."""
    fs = FauxSt(etat)
    noms = ("st", "tableau_html", "tableau_md", "taux_html", "bloc_statut_ligne")
    avant = {n: getattr(M, n) for n in noms if hasattr(M, n)}
    M.st = fs
    if "tableau_html" in avant:
        M.tableau_html = lambda h, rows, **k: fs.tables.append(("HTML", [plat(x) for x in h], [list(r) for r in rows])) or ""
    if "tableau_md" in avant:
        M.tableau_md = lambda h, rows, **k: fs.tables.append(("MD", [plat(x) for x in h], [[str(x) for x in r] for r in rows])) or ""
    if "taux_html" in avant:
        M.taux_html = lambda eta, ok, gras=False: ("η", eta, bool(ok))
    if "bloc_statut_ligne" in avant:
        M.bloc_statut_ligne = lambda etat_, titre, comp, elements: fs.statuts.append((etat_, titre, comp, list(elements)))
    try:
        yield fs
    finally:
        for n, v in avant.items():
            setattr(M, n, v)


def cellules(rows):
    """Les cellules d'un tableau de l'écran Streamlit, comparables à celles du site : texte, ou (η, vérifié)."""
    out = []
    for r in rows:
        li = []
        for x in r:
            li.append((x[1], x[2]) if isinstance(x, tuple) and x and x[0] == "η" else plat(x))
        out.append(li)
    return out


def site_kv(lignes):
    return [[a, b] for a, b, _f in lignes]


def dans(texte, textes):
    """L'écran Streamlit dit-il ce texte du site ? (23/12/2026, le harnais SUIT : mêmes mots, mêmes valeurs, chacun dans son écriture —
    « 1 190,51 kN·m/m » ici, « 1190,51 kNm/m » là : ``outils_gardes/lu_ecran.meme``)"""
    return any(isinstance(t, str) and LU.meme(texte, t) for t in textes)


logging.disable(logging.CRITICAL)
ES, ER, EM = ecran("ecran_saisie"), ecran("ecran_resultats"), ecran("manuel.ecran")

# =====================================================================================================================
print("=== 1. La configuration et son cadre Données ===")
chk("le pied de poteau est enregistré, avec sa variante « calcul manuel » (synthèse, dessins) — sans export texte ni "
    "texte de méthode à l'écran, sans prédimensionnement (ses dispositions sont libres)",
    CFG.calculer is PI.CA.compute and PI.MANUEL.S is PI.YMA and CFG.S is PI.YCO
    and A.pour(CFG, r_de(neuf())) is PI.MANUEL and A.pour(CFG, r_de(neuf(True))) is CFG
    and all(not hasattr(c, k) for c in (CFG, PI.MANUEL) for k in ("T", "methode", "natures", "validation"))
    and CFG.predim is None and PI.MANUEL.predim is None)
RX_CHEMIN = re.compile(r'data-chemin="v/([^"/]+)(?:/[^"]*)?"')


def champs_du_cadre(e):
    don_ = A.resultat(e)["donnees"]
    # (établi compact : le repère est le NOM de l'élément, sur sa ligne — data-chemin="nom")
    return set(RX_CHEMIN.findall(don_)) | ({"id_rep"} if don_.count('data-chemin="nom"') == 1 else set())


ecarts_cadre = []
etats_cadre = {"manuel": neuf(), "complet": neuf(True)}
for nom, ch in (("manuel ETA", {"typ_a": E.TYPE_ETA}), ("manuel crosse", {"typ_a": E.TYPE_CROSSE}),
                ("manuel acier perso", {"nu_pl": PERSO}), ("complet ETA", {"mode": E.MODE_COMPLET, "typ_a": E.TYPE_ETA}),
                ("complet RHS", {"mode": E.MODE_COMPLET, "forme": E.FORME_RHS}),
                ("complet profilé perso", {"mode": E.MODE_COMPLET, "prof_c": PERSO, "h_u": 300, "b_u": 300, "tw_u": 9, "tf_u": 14, "r_u": 27}),
                ("complet acier perso", {"mode": E.MODE_COMPLET, "nu_c": PERSO, "fy_u": 300, "fu_u": 430, "bw_u": 0.8})):
    etats_cadre[nom] = etat_de(dict(E.defaults(), **ch))
for nom, e in etats_cadre.items():
    u = A._actif(e)["values"]
    attendu = {k for k in E.CHAMPS if E.champ_visible(u, k)} | ({"tiges", "elems", "raid"} if not E.est_complet(u) else set())
    vu = champs_du_cadre(e)
    if vu != attendu:
        ecarts_cadre.append((nom, sorted(attendu - vu), sorted(vu - attendu)))
chk(f"chaque champ que l'écran Streamlit montre est dans le cadre Données, et seulement lui ({len(etats_cadre)} cas, deux modes)",
    not ecarts_cadre, ecarts_cadre[:3])
dm, dc = A.resultat(neuf())["donnees"], A.resultat(neuf(True))["donnees"]
secs_m = re.findall(r'<span class="tt">([^<]+)</span>', dm)
secs_c = re.findall(r'<span class="tt">([^<]+)</span>', dc)
chk("calcul manuel : huit rubriques pensées (Assemblage, Platine, Boulons, Éléments soudés, Raidisseurs, Béton, Efforts, "
    "Options)", secs_m == ["Assemblage", "Platine", "Boulons", "Éléments soudés", "Raidisseurs", "Béton et massif",
                           "Efforts ELU", "Options"], secs_m)
chk("vérification complète : sept rubriques (Poteau et Tiges d'ancrage à la place des tables)",
    secs_c == ["Assemblage", "Poteau", "Platine", "Tiges d'ancrage", "Béton et massif", "Efforts ELU", "Options"], secs_c)
for nom_, d_, coefs in (("calcul manuel", dm, ("g_M0", "g_M2", "g_c", "a_cc", "C_f")),
                        ("vérification complète", dc, ("g_M0", "g_M2", "g_Mc", "g_c", "a_cc", "C_f"))):
    rub = re.findall(r'<div class="sec( open)?" data-sec="([^"]+)"( data-secondaire="1")?>', d_)
    op = d_.split('data-sec="op"')[1]
    chk(f"{nom_} : « Options », la dernière rubrique et la seule secondaire, porte les coefficients, la note (taux affichés "
        "ou non), le cartouche, les cotes des dessins, les exemples publiés et « Rétablir » — plus de rubriques "
        "« Coefficients » ni « Cartouche et affichage »",
        rub[-1][1] == "op" and [k for _o, k, s_ in rub if s_] == ["op"] and [k for o, k, _s in rub if o] == ["as"]
        and all(f'data-chemin="v/{k}"' in op for k in coefs + ("id_projet", "id_red", "id_date"))
        and all(f'data-chemin="{k}"' in op for k in ("note_taux", "cotation", "exemple", "reinitialiser", "visserie"))
        and C.esc(A.LIBELLE_NOTE_TAUX) in op and 'data-sec="co"' not in d_ and 'data-sec="ca"' not in d_, rub)
chk("en tête : Mode, Critère, Appui en segments (manuel) ; Mode, Périmètre (complet) — options courtes de l'écran",
    all(f'data-chemin="v/{k}" data-sorte="choix"' in dm for k in ("mode", "crit", "appui"))
    and all(f'data-chemin="v/{k}" data-sorte="choix"' in dc for k in ("mode", "perim")) and ">Complet<" in dm
    and ">Bande c<" in dm and ">EC3 + EC2-4<" in dc and "Vérification complète : disponible pour cette disposition." in dm)
chk("la clé « ancr » s'appelle « Boulon » au calcul manuel, « Tige » en vérification complète (LIBELLE_MODE)",
    re.search(r"<span>Boulon</span>.*?data-chemin=\"v/ancr\"", dm, re.S) is not None
    and re.search(r"<span>Tige</span>.*?data-chemin=\"v/ancr\"", dc, re.S) is not None)
chk("la table des boulons : une ligne par boulon (x, y, retirer), « Ajouter un boulon », la grille à poser",
    dm.count('data-chemin="v/tiges/') == 4 * 3 + 1 and 'data-chemin="grille/poser"' in dm
    and all(f'data-chemin="grille/{k}"' in dm for k in ("nx", "ny", "wx", "wy")) and "grille/poser" not in dc)
chk("les éléments : type (noms courts AFF_TYPES), profilé, x, y, rotation ; un tube montre ses dimensions",
    'data-chemin="v/elems/0/prof"' in dm and ">Profilé I/H<" in dm and 'data-chemin="v/elems/0/rot"' in dm
    and 'data-chemin="v/elems/0/h"' not in dm
    and 'data-chemin="v/elems/0/t"' in A.resultat(etat_de(dict(E.defaults(), elems=[E.element_defaut(E.TYPE_RHS)])))["donnees"])
chk("l'aide « ? » d'un champ est celle de la carte Streamlit du mode (AIDES / AIDES_MANUEL)",
    C.esc(PI.AIDES_MA["crit"]) in dm and C.esc(PI.AIDES_CO["perim"]) in dc and C.esc(PI.AIDES_MA["appui"]) in dm)
chk("le menu Configuration nomme l'attache « Platine sur béton » (son nom court redisait sa famille)",
    ">Pied de poteau · Platine sur béton<" in dm)

# =====================================================================================================================
print("\n=== 2. Les copies nommées de l'écran Streamlit ===")
chk("options courtes = ecran_saisie.AFFICHAGE ; types d'élément = manuel/ecran.AFF_TYPES ; dimensions par type",
    PI.AFFICHAGE == ES.AFFICHAGE and PI.AFF_TYPES == EM.AFF_TYPES and PI.DIMS_ELEM == EM.DIMS_PAR_TYPE)
chk("aides = ecran_saisie.AIDES (vérification complète) et AIDES_MANUEL (calcul manuel), entrée par entrée",
    # (23/12/2026, le harnais SUIT : « calculé par l'outil » est un repère interne — le site écrit « calculé »)
    all(ES.AIDES[k].replace(" par l'outil", "") == v for k, v in PI.AIDES_CO.items())
    and all(ES.AIDES_MANUEL[k].replace(" par l'outil", "") == v for k, v in PI.AIDES_MA.items()),
    [k for k, v in PI.AIDES_MA.items() if ES.AIDES_MANUEL.get(k) != v])
# (25/11/2026 : les « natures » des formules n'étaient dites que dans l'onglet Méthode de la toile, retiré avec lui)
chk("périmètre, critères, vocabulaire, légendes du plan = les constantes de l'écran",
    PI.NON_REVERIFIES == ER.NON_REVERIFIES and PI.NON_VERIFIES == EM.NON_VERIFIES
    and PI.CRITERES_NOMS == EM.CRITERES_NOMS and PI.LIBELLE_MODE == ES.LIBELLE_MODE
    and PI.LEGENDE_PLAN_CO == ER.CAPTION_LEGENDE and PI.LEGENDE_PLAN_MA == EM.CAPTION_LEGENDE
    and PI.GRILLE_DEFAUT == {"nx": 2, "ny": 2, "wx": 400.0, "wy": 400.0})

CAS2 = jeux(40, graine=2)
RESULTATS = []                     # (nom, R, u) des jeux calculables sans dimensions vides
for nom, src in CAS2:
    e = etat_de(src)
    el = A._actif(e)
    R, vides, err = A.calculer(CFG, el)
    if R is not None and not vides:
        RESULTATS.append((nom, R, el["values"], e))
MANUELS = [x for x in RESULTATS if PI.CA.est_manuel_R(x[1])]
COMPLETS = [x for x in RESULTATS if not PI.CA.est_manuel_R(x[1])]

# la note de la fenêtre Soudure du calcul manuel, l'état de la bascule
R0, u0 = MANUELS[0][1], MANUELS[0][2]
with faux_st(EM):
    note_gorge = EM._panneaux(R0, u0)["weld"]["note"]
chk("la note de la gorge (calcul manuel) = la fenêtre Soudure de l'écran", note_gorge == PI.NOTE_GORGE_MA, note_gorge)
d_bascule = [nom for nom, R, u, _e in RESULTATS + [("libre", None, dict(E.defaults(), raid=[E.raidisseur_defaut()]), None)]
             if PI.etat_bascule(u) != EM.etat_bascule(u)]
chk(f"l'état de la bascule = manuel/ecran.etat_bascule ({len(RESULTATS) + 1} dispositions)", not d_bascule, d_bascule[:3])

# le boulon ajouté, la grille posée
diff_aj = []
for nom, R, u, _e in MANUELS[:25] + [("vide", None, dict(E.defaults(), tiges=[]), None)]:
    etat = {"ppb_tiges": copy.deepcopy(u["tiges"])}
    with faux_st(EM, etat):
        EM._ajouter_boulon(u)
    if etat["ppb_tiges"][-1] != PI.ajouter_boulon(u):
        diff_aj.append((nom, etat["ppb_tiges"][-1], PI.ajouter_boulon(u)))
chk("« Ajouter un boulon » = manuel/ecran._ajouter_boulon (au bord bas, à droite du dernier)", not diff_aj, diff_aj[:2])
diff_gr = []
for g in ({"nx": 2, "ny": 2, "wx": 400.0, "wy": 400.0}, {"nx": 3, "ny": 2, "wx": 360.0, "wy": 300.0}, {"nx": 1, "ny": 4, "wx": 0.0, "wy": 420.0}):
    etat = {"ppb_ui_gx": g["nx"], "ppb_ui_gy": g["ny"], "ppb_ui_gwx": g["wx"], "ppb_ui_gwy": g["wy"]}
    with faux_st(EM, etat):
        EM._poser_grille()
    if etat["ppb_tiges"] != PI.poser_grille(g):
        diff_gr.append(g)
chk("« Poser la grille » = manuel/ecran._poser_grille", not diff_gr, diff_gr)

# l'épaisseur de la platine, le calcul à la main
diff_pl = []
for nom, R, u, _e in COMPLETS:
    with faux_st(ER) as fs:
        ER.bloc_platine(R)
    d = PI.platine_complet(R)
    if not d["actif"]:
        if not dans(d["note"], fs.textes):
            diff_pl.append((nom, "note"))
        continue
    etat_, titre, comp, elems = fs.statuts[0]
    if not LU.meme((titre, comp), (d["titre"], d["complement"])) or not LU.meme([(a, _x(b), c) for a, b, c in elems], [(a, _x(b), c) for a, b, c in d["criteres"]]):
        diff_pl.append((nom, "état", titre, d["titre"]))
    tabs = [t[2] for t in fs.tables]
    for i, cle in enumerate(("comprime", "tendu")):
        if not LU.meme(cellules(tabs[i]), site_kv(d[cle][1])) or not dans("**" + d[cle][0] + "**", fs.textes):
            diff_pl.append((nom, cle, ecarts(cellules(tabs[i]), site_kv(d[cle][1]))[:2]))
    if not dans(d["navier"], fs.textes):
        diff_pl.append((nom, "Navier"))
chk(f"vérification complète : « l'épaisseur de la platine, le calcul à la main » = ecran_resultats.bloc_platine "
    f"({len(COMPLETS)} résultats)", len(COMPLETS) >= 8 and not diff_pl, diff_pl[:2])
diff_mn = []
for nom, R, u, _e in MANUELS:
    with faux_st(EM) as fs:
        actif = EM.bloc_etat(R)
        if actif:
            EM.detail_main(R)
    d = PI.platine_manuel(R)
    if not d["actif"]:
        if actif or not dans(d["note"], fs.textes):
            diff_mn.append((nom, "note"))
        continue
    etat_, titre, comp, elems = fs.statuts[0]
    if not LU.meme((titre, comp), (d["titre"], d["complement"])) or not LU.meme([(a, _x(b), c) for a, b, c in elems], [(a, _x(b), c) for a, b, c in d["criteres"]]):
        diff_mn.append((nom, "état", titre, d["titre"]))
    D = PI.detail_main(R)
    tabs = list(fs.tables)
    for cle in ("tendus", "sections"):
        titre_t, ent, lignes, cap = D[cle]
        if not dans("**" + titre_t + "**", fs.textes) or not dans(cap, fs.textes):
            diff_mn.append((nom, cle, "titre ou légende"))
        if lignes:
            t = tabs.pop(0)
            if not LU.meme(t[1], ent) or not LU.meme(cellules(t[2]), lignes):
                diff_mn.append((nom, cle, t[1], ent, ecarts(cellules(t[2]), lignes)[:2]))
    for cle in ("console", "trous"):
        titre_t, lignes = D[cle]
        t = tabs.pop(0)
        if not dans("**" + titre_t + "**", fs.textes) or not LU.meme(cellules(t[2]), site_kv(lignes)):
            diff_mn.append((nom, cle, ecarts(cellules(t[2]), site_kv(lignes))[:2]))
    if not dans(D["pied"], fs.textes):
        diff_mn.append((nom, "légende finale"))
chk(f"calcul manuel : l'épaisseur requise et ses quatre critères = manuel/ecran.bloc_etat, le détail comme à la main "
    f"(boulon par boulon, face par face, bande comprimée, trous) = detail_main ({len(MANUELS)} résultats)",
    len(MANUELS) >= 15 and not diff_mn, diff_mn[:2])

# paramètres retenus, répartition, efforts des tiges
diff_par = []
for nom, R, u, _e in RESULTATS:
    M = EM if PI.CA.est_manuel_R(R) else ER
    with faux_st(M) as fs:
        M._parametres_retenus(R)
    site = (PI.parametres_manuel if M is EM else PI.parametres_complet)(R)
    if not LU.meme(fs.tables[0][2], [[str(a), str(b)] for a, b in site]):
        diff_par.append((nom, ecarts(fs.tables[0][2], site)[:2]))
chk(f"« Paramètres retenus » des deux modes = _parametres_retenus de l'écran ({len(RESULTATS)} résultats)",
    not diff_par, diff_par[:2])
diff_rep = []
for nom, R, u, _e in COMPLETS:
    with faux_st(ER) as fs:
        ER.onglet_repartition(R)
    d = PI.repartition(R)
    t_dir, t_tig, t_ran = fs.tables[:3]
    if not (LU.meme(cellules(t_dir[2]), d["directions"][1]) and LU.meme(t_dir[1], d["directions"][0]) and LU.meme(cellules(t_tig[2]), d["tiges"][2])
            and LU.meme(t_tig[1], d["tiges"][1]) and LU.meme(cellules(t_ran[2]), d["rangees"][2]) and LU.meme(t_ran[1], d["rangees"][1])):
        diff_rep.append((nom, ecarts(cellules(t_tig[2]), d["tiges"][2])[:2]))
    if not all(dans(x, fs.textes) for x in (d["intro"], d["niveaux"], d["tiges"][3], "##### " + d["titre_domaine"])):
        diff_rep.append((nom, "textes"))
chk(f"la répartition (domaine par direction, tiges, rangées) = ecran_resultats.onglet_repartition ({len(COMPLETS)} résultats)",
    not diff_rep, diff_rep[:2])
diff_eff = []
for nom, R, u, _e in MANUELS:
    with faux_st(EM) as fs:
        EM.onglet_efforts(R)
    d = PI.efforts_manuel(R)
    t_b, t_r = fs.tables[:2]
    if not (LU.meme(cellules(t_b[2]), d["boulons"][2]) and LU.meme(t_b[1], d["boulons"][1]) and LU.meme(t_r[2], [[a, b] for a, b in d["repartition"][1]])):
        diff_eff.append((nom, ecarts(cellules(t_b[2]), d["boulons"][2])[:2]))
    if not dans(d["intro"], fs.textes) or not dans(d["boulons"][3], fs.textes):
        diff_eff.append((nom, "textes"))
chk(f"les efforts des tiges (calcul manuel) = manuel/ecran.onglet_efforts ({len(MANUELS)} résultats)", not diff_eff, diff_eff[:2])

# légende du Tableau 3.3, cas « Charger ces données », bascule de mode
with faux_st(ER) as fs:
    avant33 = ER.tableau_33_replie
    ER.tableau_33_replie = lambda ok, rendre, **k: rendre()
    try:
        ER._tableau_33(COMPLETS[0][1])
    finally:
        ER.tableau_33_replie = avant33
chk("la légende du Tableau 3.3 (fenêtre Géométrie) = ecran_resultats._tableau_33", PI.LEGENDE_33 in fs.textes, fs.textes[-1:])
charges = {}
for M, cas in ((ER, list(ecran("benchmark").BENCH) + list(ecran("benchmark").VALID)), (EM, list(ecran("manuel.benchmark").CAS))):
    for c in cas:
        pris = []
        with faux_st(M, {}):
            M._charger(c["inp"], pris.append)
        charges[c["id"]] = pris[0]
site_ex = {i: d for i, _lab, d in PI.exemples()}
chk(f"« Charger ces données dans l'outil » : les {len(charges)} cas des deux onglets Benchmark = ceux du site (mode compris)",
    charges.keys() == site_ex.keys() and all(charges[k] == site_ex[k] for k in charges) and len(charges) >= 6,
    [k for k in charges if charges[k] != site_ex.get(k)])
diff_b = []
for nom, src in [("défaut", E.defaults()), ("grille 3×2", dict(E.defaults(), tiges=PI.poser_grille({"nx": 3, "ny": 2, "wx": 360, "wy": 300}))),
                 ("deux éléments", dict(E.defaults(), elems=[E.element_defaut(), E.element_defaut(E.TYPE_PLAT)])),
                 ("tube RHS", dict(E.defaults(), elems=[dict(E.element_defaut(E.TYPE_RHS), h=200, b=150, t=8)])),
                 ("profilé perso", dict(E.defaults(), elems=[dict(E.element_defaut(), prof=PERSO, h=280, b=260, tw=9, tf=15)])),
                 ("complet → manuel", dict(E.defaults(), mode=E.MODE_COMPLET, n_ax=3, n_ay=2, w_x=380, w_y=420, prof_c="HEB 300"))]:
    e = etat_de(src)
    u = copy.deepcopy(A._actif(e)["values"])
    cible = E.MODE_MANUEL if E.est_complet(u) else E.MODE_COMPLET
    etat = {"ppb_" + k: v for k, v in u.items()}
    etat["ppb_ui_mode_prec"], etat["ppb_mode"] = u["mode"], cible
    ecrit = {}
    with faux_st(ES, etat):
        ES.changer_mode(lambda: dict(u), lambda v: ecrit.update({k: ES.valeur_widget(k, v.get(k)) for k in E.CLES}))
    msg = A.modifier(e, ["v", "mode"], cible)
    v_site = A._actif(e)["values"]
    if ecrit:
        if msg or ecarts(empreinte(A.CONFIGS["platine_beton"].calculer(ecrit)), empreinte(r_de(e))) or \
                [k for k in E.CLES if k not in E.LISTES and _x(ecrit[k]) != _x(v_site[k])]:
            diff_b.append((nom, "acceptée", msg))
    else:
        raison = etat.get("_ppb_toast", "")
        if not msg or msg != raison or v_site != u:
            diff_b.append((nom, "refusée", msg, raison))
chk("la bascule de mode = ecran_saisie.changer_mode : reprise de la disposition (manuel ↔ complet), refus avec la même "
    "raison et la note intacte quand la disposition n'est pas régulière", not diff_b, diff_b[:2])

# (25/11/2026 : l'onglet « Validation » de la toile est retiré — les bancs de comparaison (VAL-A, VAL-B, VAL-M1 à VAL-M4,
# la validation croisée) sont rejoués par les suites du dépôt à chaque modification ; le contrôle de la vue n'a plus d'objet)

# =====================================================================================================================
print("\n=== 3. La parité du calcul : fichier → saisies → moteur (écran Streamlit / site) ===")
CAS = jeux(TIRAGES)
diff = comparer_parite(CAS)
etats = {"manuel": 0, "complet": 0, "vérifié": 0, "non vérifié": 0, "à compléter": 0, "erreur": 0, "raidisseurs": 0, "deux éléments": 0}
for _nom, src in CAS:
    _u, v, R, err = chemin_site(src)
    if err:
        etats["erreur"] += 1
    elif v:
        etats["à compléter"] += 1
    elif R is not None:
        etats["manuel" if PI.CA.est_manuel_R(R) else "complet"] += 1
        etats["vérifié" if R.verified else "non vérifié"] += 1
        etats["raidisseurs"] += bool(R.get("raid"))
        etats["deux éléments"] += len(R.get("elems") or []) > 1
chk(f"{len(CAS)} jeux, même empreinte au bit près ({etats})", not diff, diff[:3])
chk("les jeux couvrent les deux modes, vérifié, non vérifié, à compléter, raidisseurs, plusieurs éléments",
    all(etats[k] > 0 for k in ("manuel", "complet", "vérifié", "non vérifié", "à compléter", "raidisseurs", "deux éléments")), etats)

# =====================================================================================================================
print("\n=== 4. L'écran Streamlit lui-même (AppTest, l'application réelle) ===")
try:
    from streamlit.testing.v1 import AppTest
except ImportError:                                               # pragma: no cover
    AppTest = None
    chk("streamlit est installé (python3.12)", False)
if AppTest:
    at = AppTest.from_file(os.path.join(RACINE, "streamlit_app.py"), default_timeout=240)
    at.session_state["page"] = "Assemblages métalliques"
    with contextlib.redirect_stderr(io.StringIO()):
        at.run()
        at.button(key="asm_btn_open_platine_beton").click()
        at.run()
    ouvert = not at.exception and at.session_state["asm_courant"] == "platine_beton"
    chk("l'écran Streamlit du pied de poteau s'ouvre depuis la page projet", ouvert, at.exception)
    if ouvert:
        def sans_vide(nom_src):
            _u, v, R, err = chemin_site(nom_src[1])
            return R is not None and not v and not err
        bons = [c for c in CAS if sans_vide(c)]
        cas = ([c for c in bons if not E.est_complet(E.charger_json(c[1]))][:CAS_ECRAN]
               + [c for c in bons if E.est_complet(E.charger_json(c[1]))][:CAS_ECRAN])
        diffs, vus = [], 0
        for nom, src in cas:
            brut = E.charger_json(src)
            for k in E.CLES:                                      # interface.ecrire_entrees : ce que fait « Ouvrir »
                at.session_state["ppb_" + k] = ES.valeur_widget(k, brut.get(k))
            at.session_state["_ppb_R"] = None
            with contextlib.redirect_stderr(io.StringIO()):
                at.run()
            R_ecran = at.session_state["_ppb_R"]
            vus += R_ecran is not None
            d = ecarts(empreinte(R_ecran), empreinte(chemin_site(src)[2]))
            if d or at.exception:
                diffs.append((nom, d[:3], at.exception))
        chk(f"{vus} jeux (deux modes) chargés dans l'écran Streamlit, son résultat a l'empreinte de celui du site",
            vus == len(cas) and len(cas) >= min(2 * CAS_ECRAN, 10) and not diffs, diffs[:2])

# =====================================================================================================================
print("\n=== 5. Ce que le site affiche = le moteur ===")
# (établi compact, 12/11/2026 : le taux est au bout de la PREMIÈRE ligne ; une ligne d'information y dit « hors verdict » en mots)
# (26/12/2026, réunion de l'étape 5 — la suite SUIT : le nom d'une ligne porte l'indice de ses symboles, « Appui N ≤ f<sub>jd</sub>·A<sub>eff</sub> »
#  (les écritures de l'écran) ; la règle, qui s'arrêtait à la première balise, ne LISAIT plus cette ligne — le nom se lit jusqu'à son </b>)
RX_EL = re.compile(r'<div class="el vc( gov)?" data-calcul="([^"]+)"[^>]*><div class="l1"><b>((?:(?!</b>).)+)</b>.*?'
                   r'<span class="(?:pct|et-mot) (\w)"[^>]*>([^<]+)</span></div><div class="l2">')
VUES_MA = ["plan", "coupe_aa", "coupe_bb", "efforts"]
VUES_CO = ["plan", "coupe_aa", "coupe_bb", "domaine", "repartition"]


def fautes_perimetre(R, r):
    """Ce que la vérification ne couvre pas (les constantes de l'écran Streamlit : NON_VERIFIES au calcul manuel,
    NON_REVERIFIES en vérification complète) : écrit au pied de CHAQUE fenêtre de calcul, sous son titre."""
    manuel = PI.CA.est_manuel_R(R)
    cfg = A.pour(CFG, R)
    titre = "Non vérifiés ici" if manuel else "Non revérifiés ici"
    limites = PI.NON_VERIFIES if manuel else PI.NON_REVERIFIES
    pied = f"<b>{titre}</b> : " + A.math_html(" ; ".join(limites)) + "."
    n = r["volets"].count(pied)
    return [] if n == len(A._groupes(cfg, R)) >= 1 and len(limites) >= 3 else [(titre, n, len(A._groupes(cfg, R)))]


defauts = []
for nom, R, u, e in RESULTATS[:40]:
    cfg = A.pour(CFG, R)
    r = A.resultat(e)
    lignes = RX_EL.findall(r["resultat"])
    groupes = A._groupes(cfg, R)
    noms = [g for g, *_ in groupes]
    trouves = [b for _g, c, b, _n, _t in lignes if c != "platine" or b == "Platine"]
    if [LU.nu(b) for b in trouves if b != "Géométrie"] != noms:
        defauts.append((nom, "lignes", trouves, noms))
    for grp, _n, eta, ok, pire, on, info in groupes:
        ligne = [x for x in lignes if x[2] == grp]
        if info and (not ligne or ligne[0][3] != "c"):
            defauts.append((nom, "information grise", grp))
        # une ligne d'information ne porte JAMAIS de taux (petits chantiers, 10/11/2026 : « 108 % » gris sous
        # « Conforme ») : « hors verdict » et sans jauge ; une ligne qui décide garde son taux
        if info and ligne and (ligne[0][4] != A.SANS_TAUX_INFORMATION or "%" in ligne[0][4]):
            defauts.append((nom, "information sans taux", grp, ligne[0][4]))
        if not info and ligne and "%" not in ligne[0][4] and eta is not None and math.isfinite(eta):
            defauts.append((nom, "taux d'une ligne qui décide", grp, ligne[0][4]))
    # la pastille du verdict : le η max du moteur (celui de l'écran Streamlit), porté au rapport de la pire pince
    # NON conforme quand il est plus grand (07/11/2026 : le moteur qui trouve la géométrie non valide ne calcule plus
    # les résistances qui en dépendent, et son η max écrivait « 0 % » sous « Non conforme »)
    eta_v = R.eta_max
    ko = [x for x in (R.get("dist") or []) if not x.ok]
    if ko and isinstance(eta_v, (int, float)) and math.isfinite(eta_v):
        eta_v = max(eta_v, max(A._taux_distance(x) for x in ko))
    # (26/11/2026, le harnais SUIT : plus de gros taux en tête. 25/12/2026, lot 3 — la suite SUIT encore : le taux de la tête se lit au
    #  SURVOL du mot du verdict, à droite du repère ; la bande du bloc « Vérifications » ne redit ni le mot ni le taux)
    tete_v = re.search(r'<span class="vd \w" title="([^"]*)"><i>', r["resultat"])
    bande_v = re.search(r'<span class="n">Vérifications</span><span class="e">([^<]*)</span>', r["resultat"])
    if (tete_v is None or html.unescape(tete_v.group(1)) != f"{C.pc(A.taux(eta_v))}{C.NBSP}%" or bande_v is None or bande_v.group(1)
            or "chip xl" in r["resultat"] or 'class="verdict"' in r["resultat"] or 'class="verdict gv"' in r["resultat"]):
        defauts.append((nom, "taux de tête"))
    c = R.ck.get("tpq")
    if c is not None and c.active and (N_tp := C.lire_nombre(u.get("tp_u"))):
        crit = [x for x in lignes if x[1] == "platine" and x[2] != "Platine"]
        # (24/12/2026, le harnais SUIT : la vérification complète a un critère de plus quand une tige de coin tire — la
        #  section au nu du poteau ; ses critères viennent de ``synthese.criteres``, la source des deux écrans)
        noms_c = [(k, PI.CRITERES_NOMS[k]) for k in PI.ORDRE_MA] if PI.CA.est_manuel_R(R) else PI.YCO.criteres(R)
        att = [(n[0].upper() + n[1:], f"{C.pc(A.taux(R.plaque['t_' + k] / N_tp))}{C.NBSP}%") for k, n in noms_c]
        if [(texte(x[2]), x[4]) for x in crit] != att or len(att) != 4 + bool(not PI.CA.est_manuel_R(R) and R.ck["pts"].active):
            defauts.append((nom, "critères de l'épaisseur", [(x[2], x[4]) for x in crit], att))
    for c in R.checks:
        if c.active:
            ed, rd, juste = LU.ed_rd(A, cfg, c)          # (la VALEUR du moteur, dans l'écriture de l'écran)
            fen = r["volets"].split(f'id="ck-{A._slug(c.grp)}"')[1].split('class="flyout')[0]
            if not juste or f">{ed}<" not in fen or f">{rd}<" not in fen:
                defauts.append((nom, "fenêtre", c.key, ed, rd))
            _aide, lf = cfg.formules(R, c)
            if not lf or lf[-1]["parts"][0] != "η" or C.lignes_fx(lf) not in fen:
                defauts.append((nom, "détail", c.key))
    # « Vérifié sous réserve » : seulement sous un verdict vérifié (comme le titre « – sous réserve des alertes » de
    # l'écran Streamlit, ecran_resultats.py:48 et manuel/ecran.py:349). Lot B : sous « À vérifier » (R.a_verifier), ni
    # « sous réserve » ni phrase d'information — la raison est dans le verdict, l'avis du moteur dit quoi faire
    a_verif = bool(R.verified and R.get("a_verifier"))
    # (26/11/2026, le harnais SUIT : sous « À vérifier », la raison est un message « À vérifier — … » — un de plus —
    #  depuis que la tête ne porte plus de verdict)
    if r["resultat"].count('class="msg') != (len(R.alerts) + bool(R.get("reserve") and R.verified and not a_verif)
                                             + bool(PI.note_information(R) and not a_verif) + a_verif):
        defauts.append((nom, "alertes", len(R.alerts)))
    S = PI.SMA if PI.CA.est_manuel_R(R) else PI.SCO
    el = A._actif(e)
    opt = S.options_ecran(R, el["cotation"], A._hl(R))
    # (26/11/2026, le harnais SUIT : le dessin se MANIPULE — le kit est rendu avec son interactivité, que
    #  ``dessin_assemblages.manipulable`` traduit ; les FORMES et les textes restent ceux du moteur, au caractère près —
    #  les attributs des groupes sont gardés par tests/test_dessin_assemblages.py)
    opt.interactive, opt.poignees, opt.editables, opt.locked = True, True, el["cotation"] >= 1, None
    # (réunion de l'étape 5, la suite SUIT : un dessin de l'écran est composé pour chaque feuille — tel quel où il se lit, refait autour
    #  de textes de 9 px ailleurs ; ``ecarts_dessin`` dit ce qui le sépare de celui du moteur, feuille par feuille. La suite poutre-poutre
    #  avait suivi, celle-ci non : elle comparait encore le fragment entier au seul dessin du moteur)
    vues = {v["cle"]: v for v in r["vues"]}
    dessins = [("plan", S.plan(R, opt)), ("coupe_aa", S.coupe_aa(R, opt)), ("coupe_bb", S.coupe_bb(R, opt))]
    if not PI.CA.est_manuel_R(R):
        dessins.append(("domaine", S.domaine(R)))
    for k, dess in dessins:
        if separent := ED.ecarts_dessin(vues[k]["svg"], dess.svg(identifiant=f"asm_{k}"), f"asm_{k}"):
            defauts.append((nom, "dessin", k, separent))
    manque = fautes_perimetre(R, r)
    if manque:
        defauts.append((nom, "périmètre", manque))
    if list(vues) != (VUES_MA if PI.CA.est_manuel_R(R) else VUES_CO):
        defauts.append((nom, "vues", list(vues)))
    doc = vues.get("efforts" if PI.CA.est_manuel_R(R) else "repartition")
    if doc is None or not doc["svg"].startswith('<div class="asm-doc">'):
        defauts.append((nom, "vue Efforts / Répartition"))
chk(f"verdict, lignes par pièce (information en gris), quatre critères, E_d / R_d et détail dans chaque fenêtre, alertes, "
    f"dessins au caractère près, périmètre au pied des fenêtres, vues ({min(40, len(RESULTATS))} résultats)", not defauts, defauts[:3])
# le cas mesuré (petits chantiers, 10/11/2026) : périmètre « EC3 seul », béton d'ancrage à 427 % (interaction N / V,
# hef 100 mm, N = −50 kN, Mx = 10 kNm) sous un verdict « vérifié » — c'est le PÉRIMÈTRE (le béton d'ancrage n'entre pas
# dans le verdict, comme dans l'écran Streamlit), pas un défaut du calcul : la ligne le dit et ne montre aucun taux ; la
# phrase d'information garde le chiffre et dit « non satisfait » ; au périmètre « EC3 + EC2-4 », le même calcul est
# NON CONFORME et la ligne porte son taux, en rouge. Lot B (brief v12 § 19.1 point 4) : ce cas est « À VÉRIFIER » ; le
# chiffre passe dans le verdict (« à vérifier : béton d'ancrage à 426,7 %, hors périmètre EC3 » — 454,0 % avant la
# correction de la raideur des tiges, 24/12/2026 : le harnais SUIT), la phrase
# d'information ne le redit plus (le harnais suit).
e = neuf(True)
for k, v in (("hef", 100.0), ("N_Ed", -50.0), ("Mx_Ed", 10.0)):
    assert A.modifier(e, ["v", k], v) is None
R108 = r_de(e)
r108 = A.resultat(e)["resultat"]
anc = [x for x in RX_EL.findall(r108) if x[2] == "Ancrages"]
pire = PI.YCO.pire_information(R108)
e2 = copy.deepcopy(e)
assert A.modifier(e2, ["v", "perim"], E.PERIM_TOUT) is None
R2 = r_de(e2)
anc2 = [x for x in RX_EL.findall(A.resultat(e2)["resultat"]) if x[2] == "Ancrages"]
chk("pied de poteau, périmètre « EC3 seul », béton d'ancrage à 427 % sous « vérifié » : la ligne dit « hors périmètre » "
    "et « hors verdict », sans taux ; un message dit « À vérifier — béton d'ancrage à 426,7 % » (la phrase d'information "
    "ne le redit plus) ; au périmètre « EC3 + EC2-4 », non conforme et la ligne en rouge à 427 %",
    R108.verified and pire is not None and round(pire.eta, 2) == 4.27 and anc and anc[0][3] == "c"
    and anc[0][4] == A.SANS_TAUX_INFORMATION
    and not re.search("42[67]", r108.split('data-calcul="ancrages"')[1].split('class="el')[0])
    and "hors périmètre" in r108.split('data-calcul="ancrages"')[1][:300]
    and "À vérifier — béton d'ancrage à 426,7 %, hors périmètre EC3" in texte(r108)
    and "à 426,7 % — non satisfait" not in texte(r108)
    and not R2.verified and anc2 and anc2[0][3] == "r" and anc2[0][4] == f"427{C.NBSP}%",
    (R108.statut, anc, anc2, round(pire.eta, 3) if pire else None))
rm, rc = A.resultat(neuf()), A.resultat(neuf(True))
# (25/11/2026, le propriétaire : « dans la partie centrale, on devrait juste avoir élévation, plan, droite » — le harnais
#  SUIT : il cherchait les onglets Note, Méthode et Validation ; le pied de poteau garde ses vues de RÉSULTAT)
chk("calcul manuel : vues Plan, Coupe A-A, Coupe B-B, Efforts — ni Note, ni Méthode, ni Validation ; « Non vérifiés ici » "
    "au pied des fenêtres de calcul",
    [(v["cle"], v["court"]) for v in rm["vues"]] == [("plan", "Plan"), ("coupe_aa", "Coupe A-A"), ("coupe_bb", "Coupe B-B"), ("efforts", "Efforts")]
    and not fautes_perimetre(r_de(neuf()), rm) and "asm-txt" not in "".join(v["svg"] for v in rm["vues"]),
    [v["cle"] for v in rm["vues"]])
chk("vérification complète : vues Plan, Coupes, Domaine, Répartition — ni Note, ni Méthode, ni Validation ; « Non revérifiés "
    "ici » au pied des fenêtres de calcul",
    [(v["cle"], v["court"]) for v in rc["vues"]] == [("plan", "Plan"), ("coupe_aa", "Coupe A-A"), ("coupe_bb", "Coupe B-B"),
                                                     ("domaine", "Domaine"), ("repartition", "Répartition")]
    and not fautes_perimetre(r_de(neuf(True)), rc), [v["cle"] for v in rc["vues"]])
chk("le pied de poteau n'a pas de prédimensionnement : ni bloc « Prédimensionnement », ni sélecteur de solutions",
    all("asm-prop" not in r["resultat"] and 'data-pk="solution"' not in r["resultat"] for r in (rm, rc)))
# (26/12/2026, réunion de l'étape 5 — la suite SUIT : la légende s'écrit comme les formules de sa fenêtre, « d<sub>0</sub> » (``A.math_html``, les
#  écritures de l'écran) ; elle se relit donc indices ôtés, mot pour mot celle du module)
chk("fenêtre Platine : le calcul à la main EN TÊTE (état, quatre critères, tables), la fenêtre Géométrie : paramètres "
    "retenus et légende du Tableau 3.3", all("Épaisseur de la platine — le calcul à la main" in r["volets"].split('id="ck-platine"')[1][:4000]
                                              and PI.LEGENDE_33 in html.unescape(re.sub(r"</?sub>", "", r["volets"])) and "d<sub>0</sub> au bord de la platine" in r["volets"]
                                              and "Paramètres retenus" in r["volets"] for r in (rm, rc)))
chk("fenêtres Tiges (efforts de chaque tige ; en complet, les rangées) et Pied (domaine par direction) ; Ancrages : EN 1992-4",
    "Boulons : position, effort, appui" in rm["volets"] and "Rangées : tronçons en T" in rc["volets"]
    and "Domaine résistant (M<sub>x</sub>, M<sub>y</sub>) à N = 300 kN" in rc["volets"].split('id="ck-pied"')[1][:6000]
    and "Interaction N / V du béton · EN 1992-4" in rc["volets"])
chk("hypothèses : les tiges (boulons), le béton, le critère ou le périmètre",
    "Boulons <b>4 × M24 8.8</b>" in rm["volets"] and "Tiges <b>4 × M24 8.8</b>" in rc["volets"] and "Béton C30/37" in rm["volets"]
    and "Critère élastique" in rm["volets"] and "Périmètre EN 1993-1-8, béton d'ancrage en information" in rc["volets"])
e_inf = etat_de(dict(E.defaults(), mode=E.MODE_COMPLET, ancr="M12"))
r_inf = A.resultat(e_inf)
chk("une épaisseur requise infinie (aucune ne suffit : M12) s'affiche « 999 % » rouge au lieu d'arrêter l'écran "
    "(Streamlit : « > 999 % »)", r_de(e_inf).eta_max == float("inf")
    # (25/12/2026, lot 3 — la suite SUIT : « 999 % » se lit sur la ligne qui gouverne, et au survol du mot « Non conforme » de la tête)
    and re.search(rf'<span class="vd r" title="999{C.NBSP}%"><i>.*?</i>Non conforme</span>', r_inf["resultat"], re.S) is not None
    and re.search(rf'<div class="el vc gov"[^>]*><div class="l1"><b>Platine</b>.*?<span class="pct r">999{C.NBSP}%</span>', r_inf["resultat"], re.S) is not None
    and r_inf["statut_html"] == "")

# =====================================================================================================================
print("\n=== 6. La saisie ===")
e = neuf()
u = A._actif(e)["values"]
A.modifier(e, ["v", "tiges", "+"], 1)
chk("« Ajouter un boulon » : au bord bas (à 60 mm), au milieu quand cette ligne est vide", u["tiges"][-1] == {"x": 0.0, "y": -190.0}, u["tiges"][-1])
A.modifier(e, ["v", "tiges", "+"], 1)
chk("… puis à droite du dernier boulon de cette ligne (+ 80 mm)", u["tiges"][-1] == {"x": 80.0, "y": -190.0}, u["tiges"][-1])
A.modifier(e, ["v", "tiges", 5, "-"], 1)
for chemin, v, attendu in ((["v", "tiges", 4, "x"], "-250,5", -250.5), (["v", "elems", 0, "rot"], "90", 90),
                           (["v", "elems", 0, "type"], E.TYPE_CHS, E.TYPE_CHS), (["v", "elems", 0, "d"], "219,1", 219.1)):
    msg = A.modifier(e, chemin, v)
    chk(f"table : « {v} » dans {'/'.join(map(str, chemin[1:]))}", msg is None and u[chemin[1]][chemin[2]][chemin[3]] == attendu, msg)
A.modifier(e, ["v", "raid", "+"], 1)
A.modifier(e, ["v", "raid", 0, "dir"], "-y")
chk("un raidisseur s'ajoute ; « -y » s'écrit « −y » (comme l'écran)", u["raid"] == [dict(E.raidisseur_defaut(), dir="−y", x=150.0, y=0.0, L=80.0, t=10.0, h=150.0)],
    u["raid"])
avant = copy.deepcopy(A._actif(e))
for chemin, v, quoi in ((["v", "elems", 0, "d"], "-10", "dimension négative"), (["v", "raid", 0, "L"], "-5", "raidisseur négatif (Streamlit : 0 en silence)"),
                        (["v", "elems", 0, "rot"], "45", "rotation 45°"), (["v", "elems", 0, "type"], "Cornière", "type inconnu"),
                        (["v", "elems", 0, "prof"], "HEA 999", "profilé inconnu"), (["v", "raid", 0, "dir"], "+z", "sens inconnu"),
                        (["v", "tiges", 0, "x"], "abc", "nombre illisible"), (["v", "tiges", 9, "x"], "1", "ligne inconnue"),
                        (["grille", "nx"], "0", "grille : 0 file"), (["grille", "ny"], "2,5", "grille : 2,5 rangées"),
                        (["grille", "wx"], "-1", "grille : entraxe négatif"), (["v", "N_Ed"], "", "N_Ed vide (Streamlit : 0)"),
                        (["v", "g_M0"], "0", "γ_M0 = 0"), (["v", "tp_u"], "-25", "épaisseur négative")):
    msg = A.modifier(e, chemin, v)
    chk(f"refus : {quoi}", bool(msg) and A._actif(e) == avant, msg)
for i in range(len(u["elems"])):
    A.modifier(e, ["v", "elems", 0, "-"], 1)
chk("le dernier élément se retire (comme le 🗑️ de Streamlit) : le moteur dit « aucun élément »",
    u["elems"] == [] and not r_de(e).verified and "aucun_e" in [a.id for a in r_de(e).alerts]
    and "Aucun élément soudé" in A.resultat(e)["donnees"])
A.modifier(e, ["grille", "nx"], "3")
A.modifier(e, ["grille", "wx"], "360")
A.modifier(e, ["grille", "poser"], 1)
chk("la grille 3 × 2 se pose (remplace les boulons) et reste dans la note", len(u["tiges"]) == 6 and A._actif(e)["grille"]["nx"] == 3
    and A.normaliser(json.loads(json.dumps(e)))["assemblages"][0]["grille"] == A._actif(e)["grille"])
e = neuf()
A.modifier(e, ["v", "elems", "+"], 1)
msg = A.modifier(e, ["v", "mode"], E.MODE_COMPLET)
chk("bascule refusée (deux éléments) : la raison de l'écran est dite, le mode reste manuel",
    msg == "Vérification complète impossible : un seul élément soudé est admis." and A._actif(e)["values"]["mode"] == E.MODE_MANUEL, msg)
e = neuf(True)
A.modifier(e, ["v", "n_ax"], "3")
A.modifier(e, ["v", "prof_c"], "HEB 300")
A.modifier(e, ["v", "mode"], E.MODE_MANUEL)
u = A._actif(e)["values"]
chk("bascule vers le calcul manuel : la grille 3 × 2 devient six boulons, le HEB 300 un élément à l'axe",
    len(u["tiges"]) == 6 and u["elems"][0]["prof"] == "HEB 300" and u["raid"] == [])
chk("grille dans la vérification complète : « Poser » refusé (files et rangées y sont des champs)",
    bool(A.modifier(neuf(True), ["grille", "poser"], 1)))
e = neuf()
A.modifier(e, ["v", "id_rep"], "PP3")
A.modifier(e, ["exemple"], "VAL-A")
chk("« VAL-A » se charge en vérification complète, le repère est gardé", A._actif(e)["values"]["mode"] == E.MODE_COMPLET
    and A._actif(e)["values"]["id_rep"] == "PP3")
A.modifier(e, ["exemple"], "VAL-M2")
chk("« VAL-M2 » se charge au calcul manuel (critère plastique de la fiche)", A._actif(e)["values"]["mode"] == E.MODE_MANUEL
    and A._actif(e)["values"]["crit"] == E.CRIT_EC3 and A._actif(e)["values"]["tiges"][0] == {"x": -100.0, "y": -215.0})
chk("exemple inconnu refusé", bool(A.modifier(e, ["exemple"], "VAL-Z")))
A.modifier(e, ["visserie"], "2 écrous")
A.modifier(e, ["grille", "nx"], "4")
A.modifier(e, ["reinitialiser"], 1)
el = A._actif(e)
chk("« Rétablir les valeurs par défaut » : défauts, visserie et grille par défaut, repère gardé",
    el["values"]["mode"] == E.MODE_MANUEL and el["visserie"] == E.VISSERIE_DEFAUT and el["grille"] == PI.GRILLE_DEFAUT
    and el["values"]["id_rep"] == "PP3")
chk("un pied de poteau neuf porte la visserie de son écran (« 1 rondelle + 1 écrou + 1 contre-écrou »)",
    A.nouvel_assemblage("platine_beton")["visserie"] == E.VISSERIE_DEFAUT != A.VISSERIE_DEFAUT)
e = A.nouvel_etat()
A.modifier(e, ["type"], "platine_beton")
v1 = A._actif(e)["visserie"]
A.modifier(e, ["type"], "plat_ame")
chk("changer de configuration : la visserie PAR DÉFAUT suit celle de l'attache, la grille n'est que celle du pied",
    v1 == E.VISSERIE_DEFAUT and A._actif(e)["visserie"] == A.VISSERIE_DEFAUT and "grille" not in A._actif(e))
e = A.nouvel_etat()
A.modifier(e, ["visserie"], "2 rondelles")
A.modifier(e, ["type"], "platine_beton")
chk("… une visserie saisie est gardée", A._actif(e)["visserie"] == "2 rondelles")
chk("une note abîmée (grille illisible) se relit avec la grille par défaut",
    A.normaliser({"assemblages": [{"type": "platine_beton", "values": {}, "grille": {"nx": "abc", "wx": -3}}]})["assemblages"][0]["grille"]
    == PI.GRILLE_DEFAUT)

# =====================================================================================================================
print("\n=== 7. Les sélecteurs et l'échappement ===")
for complet in (False, True):
    e = neuf(complet)
    h = A.selecteur(e, "ancr")
    u = A._actif(e)["values"]
    rows = re.findall(r'data-choix="([^"]+)".*?<span class="chip (\w)">([^<]+)</span>', h)
    att = []
    for b in DB["boulons"]:
        R = CFG.calculer(dict(u, ancr=b["n"]))
        att.append((b["n"], A.niveau_R(R), f"{C.pc(C.pct(min(R.eta_max, 9.99)))}{C.NBSP}%"))
    chk(f"{'complet' if complet else 'manuel'} : le sélecteur des tiges recalcule chaque diamètre (✓ M24)",
        rows == att and 'class="pk-row cur' in h.split('data-choix="M24"')[0][-80:], rows[:3])
    A.choisir_section(e, "ancr", "M20")
    chk(f"{'complet' if complet else 'manuel'} : choisir M20 l'écrit dans les saisies", A._actif(e)["values"]["ancr"] == "M20")
e = neuf(True)
h = A.selecteur(e, "prof_c", ["HEB"])
A.choisir_section(e, "prof_c", "HEB 260")
chk("le sélecteur du poteau (complet) : HEB triés par hauteur, choisir HEB 260", ">HEB 260<" in h and A._actif(e)["values"]["prof_c"] == "HEB 260")
PIEGE = '<img src=x onerror=alert(1)>'
fuites = []
for complet in (False, True):
    e = neuf(complet)
    for k in ("id_rep", "id_red", "id_projet"):
        A.modifier(e, ["v", k], PIEGE)
    A.modifier(e, ["visserie"], PIEGE)
    r = A.resultat(e)
    fuites += [(complet, k) for k in ("resultat", "volets", "donnees", "elements", "phrase") if "<img" in r[k]]
    fuites += [(complet, v["cle"]) for v in r["vues"] if "<img" in v["svg"]]
chk("un texte saisi n'entre jamais brut dans un fragment (deux modes)", not fuites, fuites)

# =====================================================================================================================
print("\n=== 7 bis. Géométrie non conforme : la tête de la note dit la vraie cause et son taux ===")
# Défaut du 07/11/2026 (trouvé par l'étude « modifier sur le dessin ») : calcul « à la main », une tige déplacée à
# 30 mm du bord pour 1,2·d₀ = 31,2 mm. Le moteur ne calcule plus les résistances qui dépendent de la géométrie ; son
# η max tombait à 0,03 %, et la tête écrivait « 0 % · Non conforme · Trous · pression diamétrale 0,2 kN ≤ 535,8 kN »
# quand la ligne « Géométrie » disait 104 %. Un chiffre en tête qui minimise est un défaut d'affichage NON conservatif.


def tige_au_bord(x):
    e = neuf()
    assert A.modifier(e, ["v", "mode"], E.MODE_MANUEL) is None
    assert A.modifier(e, ["v", "bp_u"], "500") is None
    assert A.modifier(e, ["v", "tiges", "1", "x"], x) is None
    return e


e = tige_au_bord("220")
R = r_de(e)
res = A.resultat(e)
tete = res["resume"]
# (la LIGNE « Géométrie » : le bouton « tout le calcul » du bloc ouvre lui aussi la fenêtre de la géométrie quand elle gouverne)
geo = re.search(r'<div class="el vc[^"]*" data-calcul="geometrie".*?<span class="pct [a-z]+">(\d+)\s*%</span>', res["resultat"], re.S)
chk("tige à 30 mm du bord : le moteur la dit non conforme (pince 30 < 31,2 mm)",
    not R.verified and not R.dist_ok and A._pince_ko(R) is not None and abs(A._pince_ko(R).val - 30.0) < 1e-9, R.statut)
chk("tige à 30 mm du bord : la tête de la note écrit 104 %, rouge, « Non conforme » (et non 0 %)",
    tete["taux"] == 104 and tete["niveau"] == "r" and tete["statut"] == "Non conforme", tete)
chk("tige à 30 mm du bord : le taux de tête égale celui de la ligne « Géométrie » du résultat",
    geo is not None and int(geo.group(1)) == tete["taux"], geo.group(0)[-80:] if geo else res["resultat"][:300])
chk("tige à 30 mm du bord : le gouvernant nommé est la pince, pas une vérification satisfaite",
    tete["gouvernant"].endswith("Géométrie · pince des boulons au bord de la platine") and "Trous" not in tete["gouvernant"],
    tete["gouvernant"])
# (26/11/2026, le harnais SUIT : plus de verdict en tête — la comparaison de la pince se lit sur la ligne « Géométrie »,
#  marquée gouvernante, comme la ligne d'une pièce dit ce qu'elle compare)
v = plat(re.search(r'<div class="el vc gov"[^>]*><div class="l1"><b>Géométrie</b>.*?</div></div>', res["resultat"], re.S).group(0))
chk("tige à 30 mm du bord : la ligne « Géométrie » écrit la comparaison de la pince (30,0 mm < 31,2 mm) et son taux",
    "104%" in v and "Pince des boulons au bord de la platine : 30,0 mm < 31,2 mm" in v and 'class="verdict"' not in res["resultat"], v)
marques = re.findall(r'<div class="el vc gov"[^>]*><div class="l1"><b>([^<]+)</b>', res["resultat"])
chk("tige à 30 mm du bord : la ligne marquée gouvernante est « Géométrie » (pas « Trous » à 0 %)", marques == ["Géométrie"], marques)
# (25/12/2026, lot 3 — la suite SUIT : 104 % ne s'écrit plus dans la bande du bloc ; il se lit sur la ligne « Géométrie », et au survol du mot
#  de la tête)
chk("tige à 30 mm du bord : la tête dit « Non conforme » (104 % au survol) ; la bande du bloc « Vérifications » ne le redit pas",
    re.search(rf'<span class="vd r" title="104{C.NBSP}%"><i>.*?</i>Non conforme</span>', res["resultat"], re.S) is not None
    and '<span class="n">Vérifications</span><span class="e"></span>' in res["resultat"] and res["elements"] == "", plat(res["resultat"])[:300])
chk("tige à 30 mm du bord : pas de « Vérifié sous réserve » sous « Non conforme »",
    "Vérifié sous réserve" not in res["resultat"], texte(res["resultat"])[-300:])
# l'état voisin, conforme, est intact : la règle ne touche qu'une géométrie non conforme
e0 = tige_au_bord("210")
t0 = A.resultat(e0)["resume"]
# (24/12/2026, le harnais SUIT la raideur des tiges : 79 → 69,5 %)
chk("tige à 40 mm du bord (conforme) : la tête garde le taux du moteur (69,5 %) et son gouvernant",
    t0["taux"] == A.taux(A.eta_R(r_de(e0))) == A.taux(0.695) and "Géométrie" not in t0["gouvernant"], t0)
# sans pince en cause, une alerte bloquante seule (boulon dans l'emprise du poteau) : la tête la nomme
e1 = neuf()
assert A.modifier(e1, ["v", "mode"], E.MODE_MANUEL) is None
assert A.modifier(e1, ["v", "tiges", "0", "x"], "0") is None and A.modifier(e1, ["v", "tiges", "0", "y"], "0") is None
R1 = r_de(e1)
t1 = A.resultat(e1)["resume"]
if R1.dist_ok and not R1.geo_ok and A.eta_R(R1) <= 1:
    chk("boulon dans l'emprise du poteau : la tête nomme « Géométrie non valide », pas une vérification satisfaite",
        t1["gouvernant"].endswith("Géométrie non valide") and t1["niveau"] == "r", t1)
else:
    chk("boulon dans l'emprise du poteau : cas d'essai valide (géométrie bloquante, pinces conformes, η ≤ 1)", False,
        (R1.dist_ok, R1.geo_ok, A.eta_R(R1)))

# =====================================================================================================================
print("\n=== 8. Mutations : chaque copie protégée rougit ===")
B = copy.deepcopy


def mute(nom, cible, attr, nouveau, controle):
    avant_ = getattr(cible, attr)
    setattr(cible, attr, nouveau)
    try:
        rouge = not controle()
    finally:
        setattr(cible, attr, avant_)
    chk(f"mutation « {nom} » : le contrôle rougit", rouge)


def ctrl_ajout():
    u = B(MANUELS[0][2])
    etat = {"ppb_tiges": B(u["tiges"])}
    with faux_st(EM, etat):
        EM._ajouter_boulon(u)
    return etat["ppb_tiges"][-1] == PI.ajouter_boulon(u)


mute("boulon ajouté à 50 mm du bord", PI, "ajouter_boulon", lambda u: dict(x=0.0, y=-(500 / 2 - 50.0)), ctrl_ajout)


def ctrl_platine():
    R = MANUELS[0][1]
    with faux_st(EM) as fs:
        EM.bloc_etat(R)
    return fs.statuts[0][1:3] == (PI.platine_manuel(R)["titre"], PI.platine_manuel(R)["complement"])


mute("critère gouvernant mal nommé", PI, "CRITERES_NOMS", dict(PI.CRITERES_NOMS, T="tronçon en T"), ctrl_platine)


def ctrl_param():
    R = COMPLETS[0][1]
    with faux_st(ER) as fs:
        ER._parametres_retenus(R)
    return fs.tables[0][2] == [[str(a), str(b)] for a, b in PI.parametres_complet(R)]


mute("une ligne de paramètre retirée", PI, "parametres_complet", lambda R, f=PI.parametres_complet: f(R)[:-1], ctrl_param)
mute("bascule sans reprise de la disposition", PI.CV, "vers_manuel", lambda u: dict(u, mode=E.MODE_MANUEL),
     lambda: len((lambda e: (A.modifier(e, ["v", "n_ax"], "3"), A.modifier(e, ["v", "mode"], E.MODE_MANUEL), A._actif(e)["values"]["tiges"])[2])(neuf(True))) == 6)


# Lot A (reprise) : passer une pièce du pied en « Personnalisé » ne réduit PAS deux fois sa f_y. La reprise remplit
# f_y avec la valeur de SAISIE équivalente que le moteur nomme (entrees.acier_epaisseur : « fy_saisie »), puis la
# règle du « Personnalisé » (−10 MPa de 16 à 40 mm, −20 au-delà) rend la f_y retenue avant le passage. Mesuré au
# commit de base f3a5f6d : platine 25 mm S355, 345 → 335 (taux 79,25 → 80,375 %).
REPRISES = [("platine 25 mm S355 (calcul à la main)", False, "nu_pl", "p", {}, 345.0, 355.0),
            ("platine 25 mm S355 (vérification complète)", True, "nu_pl", "p", {}, 345.0, 355.0),
            ("platine 70 mm S355 (63 < t ≤ 80 : 325)", False, "nu_pl", "p", {"tp_u": "70"}, 325.0, 345.0),
            ("poteau HEB 300 S355, tf = 19 mm (vérification complète)", True, "nu_c", "c", {"prof_c": "HEB 300"}, 345.0, 355.0)]


def reprises_pied():
    """[(libellé, f_y avant, f_y après le passage en « Personnalisé », f_y reprise dans le champ, attendus)]."""
    out = []
    for lib, complet, k, X, extra, fy, saisie in REPRISES:
        e = neuf(complet)
        for kk, vv in extra.items():
            assert A.modifier(e, ["v", kk], vv) is None
        avant = r_de(e)["fy_" + X]
        assert A.modifier(e, ["v", k], PERSO) is None
        out.append((lib, avant, r_de(e)["fy_" + X], A._actif(e)["values"]["fy_u"], fy, saisie))
    return out


def ctrl_reprise():
    return all(av == ap == fy and rep == sa for _, av, ap, rep, fy, sa in reprises_pied())


for lib, av, ap, rep, fy, sa in reprises_pied():
    chk(f"f_y de la pièce inchangée après passage en Personnalisé — {lib} : {fy:g} avant et après (champ repris : {sa:g})",
        av == ap == fy and rep == sa, (av, ap, rep))
mute("reprise de la f_y retenue (réduite deux fois par la règle du « Personnalisé »)", A, "valeur_reprise",
     lambda m, champ: m.get(champ), ctrl_reprise)


def _sans_saisie(f):
    return lambda *a, **k: {c: v for c, v in f(*a, **k).items() if c != "fy_saisie"}


_MM = [importlib.import_module(f"{PAQ}.moteur"), importlib.import_module(f"{PAQ}.manuel.moteur")]
_ae = [m.acier_epaisseur for m in _MM]
for m in _MM:
    m.acier_epaisseur = _sans_saisie(m.acier_epaisseur)
try:
    rouge = not ctrl_reprise()
finally:
    for m, f in zip(_MM, _ae):
        m.acier_epaisseur = f
chk("mutation « le moteur ne nomme pas la f_y de saisie équivalente » : le contrôle de la reprise rougit", rouge)


class Abime:
    """Le module d'aiguillage, dont le calcul ajoute 10⁻⁷ à N_Ed."""

    def __getattr__(self, nom):
        return getattr(A, nom)

    @staticmethod
    def calculer(cfg, el):
        el = dict(el, values=dict(el["values"], N_Ed=(el["values"].get("N_Ed") or 0) * 1.0000001 + 1e-7))
        return A.calculer(cfg, el)


chk("mutation « N_Ed × 1,0000001 » : le comparateur de parité rougit", bool(comparer_parite(CAS[:6], Abime())))

# =====================================================================================================================
print("\n=== 10. Lot B : « À vérifier » — un contrôle HORS périmètre au-delà de 100 % (brief v12 § 19.1 point 4) ===")
# Le périmètre « EC3 » reste celui par défaut ; mais un béton d'ancrage hors périmètre au-delà de 100 % (et, en calcul
# manuel, les tiges et l'appui fjd) ne laisse plus « Conforme » : bandeau ORANGE « À vérifier », avec la raison courte,
# à l'écran et dans la note. La vérification complète sous Mx = 55 kNm : interaction N / V du béton à 105,1 %.
# (24/12/2026, le harnais SUIT la raideur des tiges, E·As/Lb par tige : la note neuve, à 107,65 % avant, est à 95,9 %)
import pymupdf  # noqa: E402
from acier import rapport_projet as RP  # noqa: E402
from api_web import note_assemblages as NA  # noqa: E402
from acier.assemblages.pied_poteau.platine_beton import moteur as PM_C  # noqa: E402
from acier.assemblages.pied_poteau.platine_beton.manuel import moteur as PM_M  # noqa: E402
from acier.formats import F  # noqa: E402

RAISON_55 = "béton d'ancrage à 105,1 %, hors périmètre EC3"
MANUEL_TIGES = dict(ancr="M12", classe="4.6", Mx_Ed=75, tp_u=30)       # traction des tiges 237,9 %
MANUEL_FJD = dict(beton="C25/30", N_Ed=2000, tp_u=30)                    # pression sous la platine 102,6 % de fjd
# tiges hors de l'échelle de l'écran : l'ancien formateur F(η·100) écrivait « tiges à 1059,4 % » (contre-vérification 2)
MANUEL_TIGES_999 = dict(ancr="M12", classe="4.6", Mx_Ed=210, tp_u=60)


def complet55():
    """La vérification complète neuve sous Mx = 55 kNm : béton d'ancrage au-delà de 100 %, hors périmètre."""
    e = neuf(complet=True)
    assert A.modifier(e, ["v", "Mx_Ed"], 55) is None
    return e


def _manuel(**v):
    e = neuf()
    for k, x in v.items():
        assert A.modifier(e, ["v", k], x) is None, k
    return e


def _vue(e):
    """Le bilan de l'assemblage ouvert, le MOT que l'écran en dit, le texte du résultat. (25/12/2026, lot 3 — la suite SUIT : ce mot se lit
    dans la tête des résultats, à droite du repère ; leur en-tête ne le redit plus pour un assemblage seul.)"""
    el = A._actif(e)
    b = A._bilan(A._cfg(el), el)
    res = A.resultat(e)
    mot = re.search(r'<span class="vd \w"[^>]*><i>.*?</i>([^<]+)</span>', res["resultat"], re.S)
    return b, (mot.group(1) if mot and not res["statut_html"] else ""), plat(res["resultat"])


def controles_a_verifier():
    out = []
    bn, stn, _ = _vue(neuf(complet=True))
    out.append(("note neuve complète : béton d'ancrage à 95,9 % en information, Conforme, aucune raison",
                bn["R"].verified and not bn["R"].a_verifier and "Conforme" in stn and round(bn["R"].ck["cv"].eta, 3) == 0.959,
                (stn, bn["R"].ck["cv"].eta)))
    e = complet55()
    b, st, rs = _vue(e)
    R = b["R"]
    out.append((f"vérification complète, Mx = 55 : le moteur nomme la raison « {RAISON_55} » (l'EC3 reste vérifié)",
                R.verified and R.a_verifier == RAISON_55, R.get("a_verifier")))
    out.append(("… l'écran : niveau « v », statut « À vérifier » en orange, jamais « Conforme »",
                b["niveau"] == "v" and b["statut"] == "À vérifier" and "À vérifier" in st and "Conforme" not in st,
                f"{b['niveau']} / {st}"))
    # la raison UNE fois (le verdict) ; l'avis du moteur dit quoi faire ; ni message « À vérifier : … » qui la redit, ni
    # phrase d'information (« en information, hors verdict ») — contre-vérification du bloc : quatre fois avant
    # (26/11/2026, le harnais SUIT : la raison n'est plus dans un verdict de tête mais dans LE message « À vérifier — … »)
    out.append(("… un message dit la raison courte, une seule fois à l'écran (pas de phrase d'information qui la redit)",
                ("À vérifier — " + RAISON_55) in rs and len(re.findall(r"105,1 ?%", rs)) == 1
                and "en information, hors verdict" not in rs, rs[:600]))
    e2 = complet55()
    assert A.modifier(e2, ["v", "perim"], E.PERIM_TOUT) is None
    b2, _, _ = _vue(e2)
    out.append(("périmètre complet (EC3 + EC2-4) : le béton d'ancrage décide — Non conforme (rouge), pas « À vérifier »",
                b2["niveau"] == "r" and not b2["R"].a_verifier, b2["niveau"]))
    e3 = neuf(complet=True)
    assert A.modifier(e3, ["v", "bc_u"], 1400) is None and A.modifier(e3, ["v", "lc_u"], 1400) is None
    b3, st3, _ = _vue(e3)
    out.append(("massif 1 400 × 1 400 : béton d'ancrage sous 100 % — Conforme (aucune raison)",
                b3["niveau"] in ("p", "f") and not b3["R"].a_verifier and "Conforme" in st3, f"{b3['niveau']} {st3}"))
    bm, _, _ = _vue(neuf())
    out.append(("calcul manuel, note neuve : tiges et appui sous 100 % — Conforme", bm["niveau"] in ("p", "f")
                and not bm["R"].a_verifier, bm["niveau"]))
    bt, stt, rst = _vue(_manuel(**MANUEL_TIGES))
    out.append(("calcul manuel, M12 4.6 sous Mx = 75 kNm : platine vérifiée, tiges à 237,9 % — « À vérifier »",
                bt["R"].verified and bt["niveau"] == "v" and bt["R"].a_verifier
                == "tiges à 237,9 %, hors calcul manuel" and "À vérifier — tiges à 237,9 %, hors calcul manuel" in rst
                and bt["R"].statut == "PLATINE À VÉRIFIER (tiges à 237,9 %, hors calcul manuel)",
                f"{bt['niveau']} {bt['R'].get('a_verifier')}"))
    bf, _, _ = _vue(_manuel(**MANUEL_FJD))
    out.append(("calcul manuel, C25/30 sous N = 2 000 kN : appui fjd à 102,6 % — « À vérifier »",
                bf["R"].verified and bf["niveau"] == "v"
                and bf["R"].a_verifier == "appui fjd à 102,6 %, hors calcul manuel",
                f"{bf['niveau']} {bf['R'].get('a_verifier')}"))
    # un taux hors de l'échelle de l'écran : le formateur de l'écran (pct), jamais « 1550,4 % » ni « 100000000000,0 % »
    e5 = neuf(complet=True)
    for k, x in (("bc_u", 520), ("lc_u", 520), ("hef", 100)):
        assert A.modifier(e5, ["v", k], x) is None, k
    r5 = r_de(e5)
    out.append(("massif 520 × 520, hef = 100 : « béton d'ancrage au-delà de 999 %, hors périmètre EC3 » (pct, l'échelle "
                "de l'écran)", r5.a_verifier == "béton d'ancrage au-delà de 999 %, hors périmètre EC3", r5.get("a_verifier")))
    # … et en calcul manuel (manuel/moteur.a_verifier_manuel) : le même formateur
    b9, _, _ = _vue(_manuel(**MANUEL_TIGES_999))
    out.append(("calcul manuel, M12 4.6 sous Mx = 210 kNm, tp = 60 : « tiges au-delà de 999 %, appui fjd à 181,7 %, hors "
                "calcul manuel » (pct, l'échelle de l'écran)", b9["niveau"] == "v" and b9["R"].a_verifier
                == "tiges au-delà de 999 %, appui fjd à 181,7 %, hors calcul manuel", b9["R"].get("a_verifier")))
    # deux assemblages : le statut de la NOTE est le moins bon — « À vérifier » passe avant « Conforme »
    e4 = {"version": 1, "assemblages": [A.nouvel_assemblage("platine_beton"), copy.deepcopy(e["assemblages"][0])],
          "actif": 0}
    e4 = A.normaliser(e4)
    out.append(("note de deux pieds (manuel conforme + complet à vérifier) : statut de la note « À vérifier »",
                "À vérifier" in plat(A.resultat(e4)["statut_html"]), plat(A.resultat(e4)["statut_html"])))
    # la note PDF : bandeau, conclusion et récapitulatif
    doc = pymupdf.open(stream=NA.document(e, {"nom_projet": "Essai"}), filetype="pdf")
    txt = "".join(p.get_text() for p in doc).replace(" ", "").replace("\n", "")
    # (NA5 4/4, le test SUIT la décision du 13/12/2026 : un seul assemblage n'a pas de page de récapitulatif, son bandeau
    #  suffit — ``recapitulatif.pages`` ; le récapitulatif se lit sur un document de DEUX pieds « à vérifier »)
    from acier.note_a3 import recapitulatif as RC_  # noqa: E402
    e_deux = A.normaliser({"version": 1, "assemblages": [copy.deepcopy(e["assemblages"][0]), copy.deepcopy(e["assemblages"][0])],
                           "actif": 0})
    doc2 = pymupdf.open(stream=NA.document(e_deux, {"nom_projet": "Essai"}), filetype="pdf")
    txt2 = "".join(p.get_text() for p in doc2).replace(" ", "").replace("\n", "")
    out.append(("note PDF : bandeau « À VÉRIFIER » et conclusion avec la raison ; à deux pieds, le récapitulatif dit « À "
                "VÉRIFIER » pour chacun",
                txt.count("ÀVÉRIFIER") >= 2 and RC_.pages(1) == 0 and RC_.pages(2) == 1
                and txt2.count("ÀVÉRIFIER") >= 2 * 2 + 2 and ("PIEDDEPOTEAUÀVÉRIFIER:" + RAISON_55.replace(" ", "")) in txt
                and "PIEDDEPOTEAUVÉRIFIÉ" not in txt, txt[:300]))
    return out


for nom, cond, info in controles_a_verifier():
    chk(nom, cond, info)


def _sans_raison(on):
    """Le moteur complet ne nomme plus la raison (l'ancien bandeau vert « Conforme »)."""
    if on:
        _sans_raison.avant = PM_C.compute

        def c(u=None, *a, **k):
            R = _sans_raison.avant(u, *a, **k)
            R.a_verifier = ""
            R.statut = R.statut.replace("À VÉRIFIER", "VÉRIFIÉ")
            return R
        PM_C.compute = c
    else:
        PM_C.compute = _sans_raison.avant


def _patch(cible, attr, valeur):
    def mut(on):
        if on:
            mut.avant = getattr(cible, attr)
            setattr(cible, attr, valeur)
        else:
            setattr(cible, attr, mut.avant)
    return mut


for nom, mut in [("le moteur complet ne nomme plus la raison (bandeau vert « Conforme »)", _sans_raison),
                 ("l'écran ignore la raison (niveau du taux seul)",
                  _patch(A, "niveau_R", lambda R: "r" if not R.verified else C.niveau(A.eta_R(R)))),
                 ("béton d'ancrage compté dans le verdict au périmètre EC3", _patch(PM_C, "ANCRAGE_BETON", frozenset())),
                 ("calcul manuel : tiges et fjd hors verdict ignorés", _patch(PM_M, "HORS_VERDICT", ())),
                 ("récapitulatif : « Sous réserve » au lieu de « À vérifier »",
                  _patch(RP, "etat_de", lambda R: "err" if R is None else ("att" if R.verified else "ko"))),
                 ("la raison redite par un message « À vérifier : … » (quatre fois à l'écran)",
                  _patch(A, "_messages", lambda cfg, R, f=A._messages: f(cfg, R) + (
                      C.message(f"À vérifier : {C.esc(R.a_verifier)}.") if R.get("a_verifier") else ""))),
                 ("la phrase d'information gardée sous « À vérifier »",
                  _patch(A, "_messages", lambda cfg, R, f=A._messages: f(cfg, R) + (
                      C.message(C.esc(cfg.note_information(R))) if R.get("a_verifier") else ""))),
                 ("pourcentage écrit par F(η·100) (« 1550,4 % »), pas par le formateur de l'écran",
                  _patch(PM_C, "a_pct", lambda e, n=0: "à " + F(e * 100, n) + " %")),
                 ("calcul manuel : pourcentage écrit par F(η·100) (« tiges à 1059,4 % »), pas par le formateur de l'écran",
                  _patch(PM_M, "a_pct", lambda e, n=0: "à " + F(e * 100, n) + " %")),
                 ("calcul manuel : statut « (calcul manuel : … hors périmètre du calcul manuel) »",
                  _patch(PM_M, "a_verifier_manuel", lambda R, f=PM_M.a_verifier_manuel: f(R).replace(
                      "hors calcul manuel", "hors périmètre du calcul manuel")))]:
    mut(True)
    try:
        rouges = [n for n, c, _ in controles_a_verifier() if not c]
    except Exception as ex:  # noqa: BLE001
        rouges = [f"exception {type(ex).__name__} : {ex}"]
    finally:
        mut(False)
    chk(f"mutation « {nom} » : les contrôles « À vérifier » rougissent ({len(rouges)})", bool(rouges), str(rouges))

# L'hypothèse prudente du calcul manuel (appui fjd = pression maximale ET N ≤ fjd·Aeff, manuel/moteur.HORS_VERDICT) : quand
# elle CHANGE le résultat (un seul des deux au-delà de 100 %), la note PDF la dit en UNE ligne « À VÉRIFIER » (règle 7 du
# lot B ; contre-vérification 2 : elle n'était que dans le code et la doc). L'avis « pression > fjd » (fjd_info) y est
# rangé avec ses chiffres : le bandeau ne dit pas trois fois l'appui (contre-vérification de la finition).
# (13/12/2026, relecture NA3 — le harnais SUIT : la note A3 range cette ligne dans sa conclusion, parmi les réserves
# ouvertes, et écrit les contraintes en N/mm²)
LIGNE_HYP_1770 = ("À VÉRIFIER — hypothèse prudente : l'appui fjd compte la pression maximale (107,4 %) et N ≤ fjd·Aeff "
                  "(67,1 %) ; p max = 21,9 N/mm² > fjd = 20,4 N/mm².")
AVIS_FJD = "Pression sous la platine supérieure à fjd"
MANUEL_APPUI_DEUX = dict(beton="C20/25", tp_u=60, N_Ed=4000)            # pression maximale 145,9 %, N ≤ fjd·Aeff 117,6 %


from acier.assemblages.pied_poteau.platine_beton.manuel import note as _NM  # noqa: E402
from acier.js import AttrDict as JS_AD  # noqa: E402


def _note_manuelle(**v):
    doc = pymupdf.open(stream=NA.document(_manuel(**v), {"nom_projet": "Essai"}), filetype="pdf")
    return " ".join(" ".join(p.get_text() for p in doc).split())


def controles_hypothese_appui():
    out = []
    t = _note_manuelle(N_Ed=1770)
    out.append(("calcul manuel, N = 1 770 kN (« Conforme » sans l'hypothèse) : la note dit l'hypothèse prudente en une ligne "
                "« À VÉRIFIER » (pression maximale 107,4 %, N ≤ fjd·Aeff 67,1 %), l'avis « pression > fjd » rangé dedans avec "
                "ses chiffres (l'appui dit deux fois : le verdict, cette ligne)", t.count(LIGNE_HYP_1770) == 1
                and t.count("hypothèse prudente") == 1 and AVIS_FJD not in t and t.count("p max = 21,9 N/mm²") == 1,
                re.findall(r".{0,40}(?:hypothèse prudente|" + AVIS_FJD + r").{0,160}", t)))
    t2 = _note_manuelle(**MANUEL_APPUI_DEUX)
    out.append(("calcul manuel, C20/25, N = 4 000 kN (les deux contrôles d'appui au-delà de 100 % : « À vérifier » de toute "
                "façon) : pas de ligne d'hypothèse, l'avis « pression > fjd » à sa place", "PLATINE À VÉRIFIER" in t2
                and "hypothèse prudente" not in t2 and t2.count(AVIS_FJD) == 1,
                re.findall(r".{0,40}(?:hypothèse prudente|" + AVIS_FJD + r").{0,120}", t2)))
    t3 = _note_manuelle()
    out.append(("calcul manuel, note neuve (appui sous 100 %) : pas de ligne d'hypothèse", "hypothèse prudente" not in t3, ""))
    # (intégration du lot B, point 24) la garde R.verified : une platine NON vérifiée (t_p = 20 mm, 1 770 kN : pression maximale
    # 136 %, N ≤ fjd·Aeff 84 %) — l'hypothèse ne change rien (« non vérifiée » de toute façon) : pas de ligne
    t4 = _note_manuelle(N_Ed=1770, tp_u=20)
    out.append(("calcul manuel, platine NON vérifiée (t_p = 20 mm, un seul contrôle d'appui au-delà de 100 %) : pas de ligne d'hypothèse "
                "— elle ne change pas le verdict", "PLATINE NON VÉRIFIÉE" in t4 and "hypothèse prudente" not in t4,
                re.findall(r".{0,40}hypothèse prudente.{0,80}", t4)))
    return out


for nom, cond, info in controles_hypothese_appui():
    chk(nom, cond, info)
for nom, mut in [("la note tait l'hypothèse prudente", _patch(PM_M, "hypothese_appui", lambda R: "")),
                 ("l'hypothèse dite dès qu'un contrôle d'appui dépasse, même quand elle ne change rien",
                  _patch(PM_M, "hypothese_appui", lambda R, f=PM_M.hypothese_appui: f(R) or (
                      "À VÉRIFIER — hypothèse prudente : l'appui fjd compte les deux contrôles." if R.verified and any(
                          not c.ok for c in R.checks if c.key in ("bet", "ncp") and c.active) else ""))),
                 ("(point 24) la garde « platine vérifiée » retirée (l'hypothèse dite sous une platine non vérifiée)",
                  _patch(PM_M, "hypothese_appui", lambda R, f=PM_M.hypothese_appui: f(JS_AD({**R, "verified": True})))),
                 ("l'avis « pression > fjd » redit sous la ligne de l'hypothèse (l'appui trois fois)",
                  _patch(_NM.Note, "alertes_bandeau", lambda self, R: list(R.alerts))),
                 ("l'avis rangé sans ses chiffres (p max, fjd perdus de la note)",
                  _patch(_NM.Note, "lignes_a_verifier", lambda self, R: [h for h in [PM_M.hypothese_appui(R)] if h]))]:
    mut(True)
    try:
        rouges = [n for n, c, _ in controles_hypothese_appui() if not c]
    finally:
        mut(False)
    chk(f"mutation « {nom} » : le contrôle de l'hypothèse rougit ({len(rouges)})", bool(rouges), str(rouges))

# =====================================================================================================================
if os.environ.get("CONTRAT_SEPT"):
    print("\n=== 9. Le contrat commun, rejoué sur chacune des configurations du site ===")
    code = ("import os, runpy, sys\nRACINE = %r\nsys.path.insert(0, RACINE); os.chdir(RACINE)\ncle, mode = sys.argv[1], sys.argv[2]\n"
            "from api_web import assemblages as A\n"
            # (03/12/2026, le harnais SUIT) une note NEUVE est une note normalisée : elle porte l'option « note_taux »
            # de la note (25/11/2026) — sans elle, la relecture « changeait » l'état de toutes les configurations
            "def neuf():\n    e = A.normaliser({'version': 1, 'assemblages': [A.nouvel_assemblage(cle)], 'actif': 0})\n"
            "    if mode == 'complet':\n        A.modifier(e, ['v', 'mode'], A.CONFIGS[cle].E.MODE_COMPLET)\n    return e\n"
            "A.nouvel_etat = neuf\nsys.argv = ['test_api_web_modules.py', 'assemblages']\n"
            "runpy.run_path(os.path.join(RACINE, 'tests', 'test_api_web_modules.py'), run_name='__main__')\n") % RACINE
    for cle, mode in [(c, "") for c in A.ordre()] + [("platine_beton", "complet")]:
        p = subprocess.run([sys.executable, "-c", code, cle, mode or "-"], capture_output=True, text=True, cwd=RACINE)
        fin = [li for li in p.stdout.splitlines() if li.startswith("RÉSULTAT")]
        chk(f"contrat commun avec une note neuve « {cle}{' (vérification complète)' if mode else ''} » : {fin[-1] if fin else '?'}",
            p.returncode == 0, [li for li in p.stdout.splitlines() if li.startswith("KO")][:2] or p.stderr[-300:])

# (27/12/2026, réunion de l'étape 5 — le juge des dessins a TROUVÉ) la légende du DOMAINE : chaque ligne se centrait sur une largeur
# estimée au nombre de ses lettres (les deux débuts ne s'alignaient pas) et la dernière sortait du dessin par le bas, de la descente
# de ses lettres. Les deux lignes s'ancrent à gauche, au même x, et tiennent dans le dessin — à la largeur PRUDENTE de l'écran.
def legende_domaine(R_):
    """[(ancre, x, tient en largeur, tient en hauteur)] des lignes de la légende du domaine de ``R_``."""
    d = PI.SCO.domaine(R_)
    x0, y0, w, h = d.viewbox
    return [(p["anchor"], round(p["x"], 6), p["x"] + C.largeur_ecran(p["txt"], p["size"]) <= x0 + w, p["y"] + 0.3 * p["size"] <= y0 + h)
            for p in d.corps if p.get("t") == "text" and p["txt"] in PI.SCO.LEGENDE_DOMAINE]


LEG_DOM = [(nom, legende_domaine(R)) for nom, R, _u, _e in COMPLETS]
chk(f"la légende du domaine : deux lignes ancrées à gauche, au même x, dans le dessin en largeur et en hauteur ({len(LEG_DOM)} résultats complets)",
    bool(LEG_DOM) and all(len(ls) == 2 and {a for a, *_ in ls} == {"start"} and len({x for _a, x, *_ in ls}) == 1 and all(l and h for *_, l, h in ls)
                         for _nom, ls in LEG_DOM), [x for x in LEG_DOM if not all(l and h for *_, l, h in x[1])][:2])

print(f"\nRÉSULTAT : {len(OK)} OK, {len(KO)} échec(s)")
for nom, info in KO:
    print("   -", nom, "|", str(info)[:200])
sys.exit(1 if KO else 0)
