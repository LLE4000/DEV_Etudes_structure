# -*- coding: utf-8 -*-
"""Données d'entrée du joint de continuité par éclisses boulonnées.

- ``defaults()``  : les clés et leur valeur par défaut — la poutre, le jeu, les couvre-joints de la semelle
                    supérieure (suffixe ``_s``) et de la semelle inférieure (``_i``), les éclisses d'âme (``_w``), les
                    boulons, le tableau des combinaisons (``combis``), les coefficients, les options ;
- ``NUM``         : les clés normalisées en nombre par le moteur ;
- ``GROUPES``     : les champs (clé, libellé long, type, options, unité, aide, condition d'affichage) ;
- ``combinaison`` : une ligne du tableau des efforts, relue (nom, N, V, M) ;
- ``UNITE``, ``CHAMPS``, ``champ_visible``, ``charger_json`` : comme les autres assemblages.

Vocabulaire (le même sur l'écran, les dessins et la note) :
- COUVRE-JOINT : plat boulonné sur une SEMELLE — « extérieur » (un plat sur la face extérieure, un plan de
  cisaillement), « intérieur » (deux demi-plats sous la semelle, de part et d'autre de l'âme, un plan), ou les deux
  (deux plans) ;
- ÉCLISSE D'ÂME : plat boulonné sur l'âme — toujours deux, une par face (deux plans) ;
- semelle : FILES (lignes de boulons parallèles à la poutre, 2 ou 4, par paires de part et d'autre de l'âme) ×
  RANGÉES de chaque côté du joint ; âme : RANGÉES (horizontales) × COLONNES de chaque côté du joint.

Coefficients partiels : ceux des autres assemblages du site (NBN EN 1993-1-1 ANB:2018, 6.1(1)B : γM0 = 1,00 ;
γM1 = 1,00 — ``acier/assemblages/gamma_m1.py`` ; EN 1993-1-8 : valeurs recommandées), modifiables.
"""
import math

from acier.assemblages import gamma_m1 as GM
from acier.bibliotheques import DB, PERSO, noms

EXT, INT, DEUX = "Extérieur", "Intérieur", "Extérieur + intérieur"
DISPOSITIONS = [EXT, INT, DEUX]
SEMELLES = (("s", "supérieure"), ("i", "inférieure"))
FILES = ["2", "4"]
RANGEES_MAXI, COLONNES_MAXI = 8, 5          # rangées d'un groupe par côté ; colonnes du groupe d'âme par côté
COMBIS_MAXI = 12
VISSERIE_DEFAUT = "2 rondelles + 1 écrou"


def combinaisons_defaut():
    """Deux combinaisons d'un joint neuf : une gravitaire, une de soulèvement (moment et tranchant inversés)."""
    return [{"nom": "ELU 1 · gravitaire", "N": 0.0, "V": 88.0, "M": 22.88},
            {"nom": "ELU 2 · soulèvement", "N": 0.0, "V": -35.0, "M": -12.0}]


def _groupe_semelle(X):
    """Les valeurs par défaut d'un groupe de semelle (couvre-joints et boulons)."""
    return {"dis_" + X: EXT, "tpe_" + X: 15, "bpe_" + X: 280, "tpi_" + X: 10, "bpi_" + X: 100, "nuance_" + X: "S235",
            "nf_" + X: "2", "nr_" + X: 2, "e1_" + X: 40, "e1b_" + X: 40, "p1_" + X: 60, "w_" + X: 120, "p2_" + X: 60}


def defaults():
    """Les entrées et leur valeur par défaut (un HEA 280 éclissé : couvre-joints extérieurs, deux éclisses d'âme)."""
    d = {"id_projet": "", "id_rep": "", "id_red": "", "id_date": "",
         "profil_P": "HEA 280", "hP_u": None, "bP_u": None, "twP_u": None, "tfP_u": None, "rP_u": None, "nuance_P": "S235",
         "g_j": 10, "sym": "Oui"}
    for X, _nom in SEMELLES:
        d.update(_groupe_semelle(X))
    d.update({"tp_w": 8, "hp_w": 190, "nuance_w": "S235", "nr_w": 3, "nc_w": 2, "p1_w": 65, "p2_w": 60, "e2b_w": 40, "e2_w": 40,
              "boulon_u": "M20", "classe_boulon": "8.8", "filet": "Oui", "cat": "A", "mu_s": 0.3, "k_s": 1,
              "combis": combinaisons_defaut(),
              "gamma_M0": 1, "gamma_M1": GM.DEFAUT, "gamma_M2n": 1.25, "gamma_M2": 1.25, "gamma_M3": 1.25, "gamma_M3s": 1.1,
              "expo": "Non", "opt_mx": "Oui", "t_fo": 0, "els": "Non", "k_els": 1.4,
              "fy_u": None, "fu_u": None, "bw_u": None,
              "eta_c": 0.9, "k_e1": 1.8, "k_p1": 2.7, "k_e2": 1.8})
    return d


LISTES = ("combis",)

# Clés passées par N() en tête de compute()
NUM = (["g_j"]
       + [k + "_" + X for X, _n in SEMELLES for k in ("tpe", "bpe", "tpi", "bpi", "nr", "e1", "e1b", "p1", "w", "p2")]
       + ["tp_w", "hp_w", "nr_w", "nc_w", "p1_w", "p2_w", "e2b_w", "e2_w", "mu_s", "k_s",
          "gamma_M0", "gamma_M1", "gamma_M2n", "gamma_M2", "gamma_M3", "gamma_M3s", "t_fo", "k_els", "eta_c", "k_e1", "k_p1", "k_e2"])
# les nombres qui COMPTENT (entiers ≥ 1) et leur plafond
ENTIERS = {"nr_s": RANGEES_MAXI, "nr_i": RANGEES_MAXI, "nr_w": RANGEES_MAXI, "nc_w": COLONNES_MAXI}

PROFILS = [PERSO] + noms(DB["profils"])
ACIERS = noms(DB["aciers"]) + [PERSO]
BOULONS = noms(DB["boulons"])
CLASSES = noms(DB["classes"])
OUI_NON = ["Oui", "Non"]


# --------------------------------------------------------------- conditions d'affichage
def perso_P(u):
    return u.get("profil_P") == PERSO


def asymetrique(u):
    return u.get("sym") == "Non"


def _a_exterieur(X):
    return lambda u: _visible(u, X) and u.get("dis_" + X) in (EXT, DEUX)


def _a_interieur(X):
    return lambda u: _visible(u, X) and u.get("dis_" + X) in (INT, DEUX)


def _quatre_files(X):
    return lambda u: _visible(u, X) and str(u.get("nf_" + X)) == "4"


def _visible(u, X):
    """Le groupe de la semelle ``X`` se saisit-il ? Celui du bas seulement quand il diffère de celui du haut."""
    return X == "s" or asymetrique(u)


def _du_groupe(X):
    return lambda u: _visible(u, X)


def _cat_non_A(u):
    return u.get("cat") != "A"


def _els_ou_B(u):
    return u.get("els") == "Oui" or u.get("cat") == "B"


def _acier_perso(u):
    cles = ["nuance_P", "nuance_s", "nuance_w"] + (["nuance_i"] if asymetrique(u) else [])
    return PERSO in [u.get(k) for k in cles]


def _c(k, l, t="n", o=None, un=None, h=None, si=None):
    """Un champ : clé, libellé, type (n nombre / s choix / x texte), options, unité, aide, condition d'affichage."""
    return dict(k=k, l=l, t=t, o=o, un=un, h=h, si=si)


def _champs_semelle(X, nom):
    si, ext, inte, quatre = _du_groupe(X), _a_exterieur(X), _a_interieur(X), _quatre_files(X)
    return [
        _c("dis_" + X, f"Disposition des couvre-joints de la semelle {nom}", "s", DISPOSITIONS, si=si,
           h="Extérieur : un plat sur la face extérieure (un plan de cisaillement). Intérieur : deux demi-plats sous la "
             "semelle, de part et d'autre de l'âme (un plan). Extérieur + intérieur : deux plans de cisaillement, l'effort "
             "se partage par moitié."),
        _c("tpe_" + X, "Épaisseur du couvre-joint extérieur", un="mm", si=ext),
        _c("bpe_" + X, "Largeur du couvre-joint extérieur", un="mm", si=ext,
           h="Centré sur la poutre. Sa longueur se déduit des boulons : jeu + 2·(about + rangées + pince)."),
        _c("tpi_" + X, "Épaisseur des demi-plats intérieurs", un="mm", si=inte),
        _c("bpi_" + X, "Largeur de chaque demi-plat intérieur", un="mm", si=inte,
           h="Chaque demi-plat affleure le bord de la semelle ; il doit dégager l'âme et son congé : "
             "b_i ≤ (b − t_w)/2 − r."),
        _c("nuance_" + X, f"Nuance des couvre-joints de la semelle {nom}", "s", ACIERS, si=si),
        _c("nf_" + X, "Nombre de files de boulons (parallèles à la poutre)", "s", FILES, si=si,
           h="Par paires de part et d'autre de l'âme : 2 files (une par demi-semelle) ou 4."),
        _c("nr_" + X, "Nombre de rangées de boulons de chaque côté du joint", un="-", si=si),
        _c("e1b_" + X, "Pince e1,b : about de la poutre → première rangée", un="mm", si=si),
        _c("p1_" + X, "Entraxe p1 des rangées (sens de la poutre)", un="mm", si=si),
        _c("e1_" + X, "Pince e1 : dernière rangée → bout du couvre-joint", un="mm", si=si),
        _c("w_" + X, "Entraxe w des deux files voisines de l'âme", un="mm", si=si,
           h="Les pinces transversales e2 s'en déduisent : (b − w)/2 dans la semelle, (b_p − w)/2 dans le couvre-joint "
             "(moins p2 avec quatre files)."),
        _c("p2_" + X, "Entraxe p2 des deux files d'une même demi-semelle", un="mm", si=quatre),
    ]


# ------------------------------------------------------------------ groupes
GROUPES = [
    dict(t="Identification",
         f=[_c("id_projet", "Projet", "x"), _c("id_rep", "Repère de l'assemblage", "x"),
            _c("id_red", "Rédacteur", "x"), _c("id_date", "Date", "x")]),
    dict(t="Poutres (même profilé des deux côtés)",
         f=[_c("profil_P", "Profilé", "s", PROFILS)]
           + [dict(k=f"{d}P_u", l=f"{d} (personnalisé)", t="n", un="mm", si=perso_P) for d in ("h", "b", "tw", "tf", "r")]
           + [_c("nuance_P", "Nuance d'acier", "s", ACIERS),
              _c("g_j", "Jeu g entre les deux abouts", un="mm",
                 h="Les efforts ne passent pas par contact : tout transite par les couvre-joints et les éclisses.")]),
    dict(t="Couvre-joints de semelle",
         f=[_c("sym", "Semelle inférieure identique à la semelle supérieure", "s", OUI_NON,
               h="Décochée : les couvre-joints et les boulons de la semelle inférieure se règlent à part.")]
           + _champs_semelle("s", "supérieure") + _champs_semelle("i", "inférieure")),
    dict(t="Éclisses d'âme (deux, une par face)",
         f=[_c("tp_w", "Épaisseur de chaque éclisse", un="mm"),
            _c("hp_w", "Hauteur des éclisses", un="mm",
               h="Centrées sur la mi-hauteur de la poutre, entre les congés : h_p ≤ h − 2·(t_f + r)."),
            _c("nuance_w", "Nuance des éclisses", "s", ACIERS),
            _c("nr_w", "Nombre de rangées (horizontales)", un="-"),
            _c("nc_w", "Nombre de colonnes de chaque côté du joint", un="-"),
            _c("p1_w", "Entraxe vertical p1", un="mm"),
            _c("p2_w", "Entraxe horizontal p2", un="mm", si=lambda u: (u.get("nc_w") or 0) and float(u.get("nc_w") or 0) > 1),
            _c("e2b_w", "Pince e2,b : about de la poutre → première colonne", un="mm"),
            _c("e2_w", "Pince e2 : dernière colonne → bout de l'éclisse", un="mm")]),
    dict(t="Boulons",
         f=[_c("boulon_u", "Diamètre", "s", BOULONS), _c("classe_boulon", "Classe", "s", CLASSES),
            _c("filet", "Plan de cisaillement dans la partie filetée", "s", OUI_NON),
            _c("cat", "Catégorie d'assemblage en cisaillement", "s", ["A", "B", "C"],
               h="A : pression diamétrale. B : sans glissement à l'ELS. C : sans glissement à l'ELU (boulons précontraints "
                 "8.8 ou 10.9). Trous normaux."),
            _c("mu_s", "Coefficient de frottement μ", un="-", si=_cat_non_A),
            _c("k_s", "Coefficient ks (Tableau 3.6)", un="-", si=_cat_non_A)]),
    dict(t="Coefficients partiels",
         f=[_c("gamma_M0", "γM0", un="-"),
            _c("gamma_M1", "γM1 – flambement d'un couvre-joint comprimé entre boulons", un="-",
               h=GM.AIDE),
            _c("gamma_M2n", "γM2 – sections nettes, rupture de bloc", un="-"),
            _c("gamma_M2", "γM2 – boulons, pression diamétrale", un="-"),
            _c("gamma_M3", "γM3 – glissement ELU", un="-"), _c("gamma_M3s", "γM3,ser – glissement ELS", un="-")]),
    dict(t="Options du modèle",
         f=[_c("opt_mx", "Moment de chaque section pris à sa position : M + V·x", "s", OUI_NON,
               h="Cochée (côté sûr) : la semelle au droit de sa dernière rangée et l'âme au droit de sa dernière colonne "
                 "sont vérifiées avec le moment qui règne LÀ, |M| + |V|·x. Décochée : avec le moment à l'axe du joint."),
            _c("t_fo", "Épaisseur de fourrure sous les couvre-joints", un="mm",
               h="0 = aucune. Au-delà de d/3, la résistance au cisaillement des boulons est réduite par "
                 "βp = 9d/(8d + 3tp) (EN 1993-1-8 §3.6.1(12))."),
            _c("expo", "Assemblage exposé aux intempéries", "s", OUI_NON,
               h="Active les pinces maximales 4t + 40 mm (Tableau 3.3)."),
            _c("els", "Vérifier aussi les contraintes de service (usage du bureau)", "s", OUI_NON,
               h="Charges ELU divisées par le rapport ELU/ELS ; limites f_y/1,5 en traction, flexion et Von Mises, "
                 "f_y/(1,5·√3) en cisaillement, avec la f_y nominale de la nuance."),
            _c("k_els", "Rapport des charges ELU / ELS", un="-", si=_els_ou_B,
               h="1,4 : usage du bureau. 1,0 : hypothèse sécuritaire (charges de service égales aux charges ELU).")]),
    # (pas de β_w : le joint n'a aucune soudure — le champ, affiché, ne changeait ni le dessin ni le résultat. La clé
    # reste dans les valeurs : un acier personnalisé la garde en changeant de configuration)
    dict(t="Acier personnalisé", si=_acier_perso,
         f=[_c("fy_u", "fy", un="MPa"), _c("fu_u", "fu", un="MPa")]),
    dict(t="Règles du prédimensionnement",
         f=[_c("eta_c", "Taux d'utilisation cible", un="-"),
            _c("k_e1", "Pince e1 = k × d0 (minimum normatif 1,2)", un="-"),
            _c("k_p1", "Entraxe p1 = k × d0 (minimum normatif 2,2)", un="-"),
            _c("k_e2", "Pince e2 = k × d0 (minimum normatif 1,2)", un="-")]),
]

UNITE = {}
CHAMPS = {}
for _g in GROUPES:
    for _f in _g["f"]:
        UNITE[_f["k"]] = " " + _f["un"] if _f.get("un") and _f["un"] != "-" else ""
        CHAMPS[_f["k"]] = _f


def groupes_visibles(u):
    """Les groupes et champs affichables pour l'état ``u``."""
    out = []
    for g in GROUPES:
        if g.get("si") and not g["si"](u):
            continue
        champs = [f for f in g["f"] if not f.get("si") or f["si"](u)]
        out.append((g, champs))
    return out


def champ_visible(u, k):
    """Le champ ``k`` est-il affiché dans la configuration ``u`` ?"""
    return any(f["k"] == k for _, fs in groupes_visibles(u) for f in fs)


# ------------------------------------------------------------------ le tableau des combinaisons
def _nombre(x):
    """Un effort relu : un nombre fini, ou None. Une case vide, un texte qui ne se lit pas (« 88 kN »), NaN ou un infini ne
    sont pas un effort NUL (``efforts_manquants``)."""
    s = str(x).strip().replace(",", ".")
    try:
        v = math.nan if "_" in s else float(s)                  # (float lit « 1_5 » comme 15 : une faute de frappe)
    except ValueError:
        return None
    return v if math.isfinite(v) else None


def efforts_manquants(combis):
    """[(rang, nom écrit, « N », « V » ou « M »)] : les efforts vides ou illisibles des combinaisons relues. Leur
    combinaison n'est pas calculée et le joint n'est pas vérifié ; l'écran nomme le champ à corriger."""
    return [(i, nom, k) for i, (c, nom) in enumerate(zip(combis, noms_ecrits(combis))) for k in ("N", "V", "M") if c[k] is None]


def combinaison(c, rang=1):
    """Une ligne du tableau des efforts, relue : son nom (« ELU n » à défaut), N (traction +), V et M (kN, kN·m ; None :
    ``_nombre``)."""
    if not isinstance(c, dict):
        raise ValueError("combinaison illisible")
    nom = str(c.get("nom") or "").strip() or f"ELU {rang}"
    return {"nom": nom[:40], "N": _nombre(c.get("N")), "V": _nombre(c.get("V")), "M": _nombre(c.get("M"))}


def combinaisons(liste):
    """Le tableau des combinaisons relu (au moins une ligne, ``COMBIS_MAXI`` au plus)."""
    if not isinstance(liste, list):
        raise ValueError("tableau des combinaisons illisible")
    if len(liste) > COMBIS_MAXI:
        raise ValueError(f"tableau des combinaisons trop long : {len(liste)} lignes, {COMBIS_MAXI} au plus")
    return [combinaison(c, i + 1) for i, c in enumerate(liste)]


def noms_ecrits(combis):
    """Les noms des combinaisons tels qu'on les ÉCRIT : deux noms égaux — le même mot tapé deux fois, deux noms longs coupés au
    même endroit — portent leur rang (« ELU 3 (n° 2) », « ELU 3 (n° 3) »). Le calcul, lui, range les combinaisons par leur
    RANG, jamais par leur nom."""
    lus = [c["nom"] for c in combis]
    return [nom if lus.count(nom) == 1 else f"{nom} (n° {i + 1})" for i, nom in enumerate(lus)]


def charger_json(objet):
    """Fusion d'un fichier enregistré sur les défauts, clé par clé (les clés inconnues sont ignorées)."""
    d = defaults()
    if not isinstance(objet, dict):
        raise ValueError("Structure JSON inattendue")
    for k in d:
        if k in objet:
            d[k] = objet[k]
    return d
