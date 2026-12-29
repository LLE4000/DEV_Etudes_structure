# -*- coding: utf-8 -*-
"""Le JOINT DE CONTINUITÉ par éclisses boulonnées du module « Assemblages métalliques » : deux poutres du même profilé,
des couvre-joints sur les semelles, deux éclisses sur l'âme. Fichier d'AIDE (sans MODULE) : il décrit la configuration
« eclisses » à la carte commune (api_web/assemblages.py) — ses rubriques, ses libellés courts, son tableau de
combinaisons, ses pièces, ses dessins.

Le moteur est celui du dépôt (acier/assemblages/poutre_poutre/eclisses/). L'assemblage n'existe que sur le site
(``acier/registre.SITE``) : aucun écran Streamlit à imiter, donc aucune copie nommée.

Les rubriques du cadre Données : Assemblage · Poutres · Couvre-joints de semelle (leurs plats ET leurs boulons, par
semelle) · Éclisses d'âme (plats et boulons) · Boulons (diamètre, classe, catégorie : communs aux trois groupes) ·
Efforts ELU (le tableau des combinaisons) · Options. Rien n'est calculé ici (R3) : ce fichier lit ce que le moteur a
nommé et le met en forme.
"""
import re

from acier.assemblages.poutre_poutre.eclisses import (entrees as EEC, exemples as XEC, formules as FEC, moteur as MEC,
                                                      notation as NEC, predim as PEC, schemas as SEC, synthese as YEC,
                                                      texte as TEC, verifs as VEC)
from acier.bibliotheques import DB, PERSO, find
from acier.js import N, js_str

from . import assemblages as A
from . import assemblages_poutre as AP
from . import commun as C

# (lot DH, étape 5) les nombres des textes de l'écran : ceux de ``commun`` — un résultat (``fr``), une saisie (``saisie``) —, le
# signe « − » et les milliers à l'espace fine ; ``acier.formats.F`` et ``nb`` écrivaient « -2,64 MPa », « 22300 mm² »
F, nb = C.fr, C.saisie

CLE = "eclisses"
NON_REVERIFIES = ("résistance et stabilité des poutres elles-mêmes (flexion, déversement, cisaillement de la section brute)",
                  "efforts hors du plan de l'âme (moment d'axe faible, torsion)",
                  "effets du second ordre d'un joint placé hors d'un point de maintien (flambement, déversement)",
                  "raideur du joint dans l'analyse de la structure (glissement des boulons non précontraints)", "fatigue")
DOMAINE = ("Deux poutres du MÊME profilé, dans le même axe ; les abouts ne se touchent pas. Le faîtage d'un portique à "
           "deux versants n'est pas cet assemblage (platine d'about, jarret).")
MODELE = ("Modèle prudent de la note du bureau : les semelles reprennent tout le moment, l'âme reprend en plus sa part "
          "M·I<sub>w</sub>/I, le moment V·e et l'effort tranchant (variante admise par le SCI P398 §4)")
# ce que l'assemblage garde quand on change de configuration : son cartouche, la classe et la catégorie des boulons,
# ses coefficients, le taux cible — jamais un profilé ni un diamètre (toute sa géométrie en dépend), ni les PINCES du
# prédimensionnement (k·d0). Ces règles sont propres à chaque configuration (e1 = 1,8·d0 ici, 1,6·d0 pour les attaches
# d'âme) : gardées, un joint ouvert par le menu Configuration — le chemin de toute note neuve — cherchait ses solutions
# avec les pinces des doubles cornières, et proposait autre chose que le même joint ajouté à la note (03/12/2026)
GARDE = frozenset({"id_projet", "id_rep", "id_red", "id_date", "classe_boulon", "filet", "cat", "mu_s", "k_s", "gamma_M0", "gamma_M1", "gamma_M2",
                   "gamma_M2n", "gamma_M3", "gamma_M3s", "expo", "fy_u", "fu_u", "bw_u", "eta_c"})
CAS_GOUVERNANT = -1            # « efforts dessinés » : la combinaison la plus chargée
# les saisies qu'une RETOUCHE du bloc « À corriger » peut changer : celles qu'une solution change — les plats et leurs
# boulons —, jamais un effort, le profilé, un acier, le jeu ni la disposition des couvre-joints
RETOUCHABLES = frozenset([k + "_" + X for X in "si" for k in ("tpe", "bpe", "tpi", "bpi", "nr", "e1", "e1b", "p1", "w", "p2")]
                         + ["tp_w", "hp_w", "nr_w", "nc_w", "p1_w", "p2_w", "e2b_w", "e2_w"])
# … et leur grille : une épaisseur suit la série des tôles courantes de la recherche (une cote avance de 5 mm)
GRILLES = {k: tuple(PEC.EPAISSEURS) for k in ("tpe_s", "tpi_s", "tpe_i", "tpi_i", "tp_w")}
# (réunion de l'étape 5) les mots français des formules de ce joint — « section nette », « assemblage long », « les deux rives » —
# s'écrivaient comme des symboles (« n » indice « ette », 24/12/2026) et ce module les ajoutait un à un à la liste de la carte : la
# règle commune des symboles est un JEU FERMÉ (``commun.indices``), un mot n'y est plus jamais un symbole — plus de liste ici


# ------------------------------------------------------------------ libellés courts (symbole, libellé)
def _libelles():
    d = {k: AP.LIBELLES[k] for k in ("id_projet", "id_rep", "id_red", "id_date", "profil_P", "nuance_P", "hP_u", "bP_u", "twP_u", "tfP_u",
                                     "rP_u", "boulon_u", "classe_boulon", "filet", "cat", "mu_s", "k_s", "gamma_M0", "gamma_M1", "gamma_M2", "gamma_M2n",
                                     "gamma_M3", "gamma_M3s", "expo", "fy_u", "fu_u", "eta_c", "k_e1", "k_p1", "k_e2")}
    d.update({"g_j": ("g", "jeu entre les abouts"), "sym": ("", "Semelle inférieure identique à la supérieure"),
              "tp_w": ("t<sub>p</sub>", "épaisseur"), "hp_w": ("h<sub>p</sub>", "hauteur"), "nuance_w": ("", "Nuance des éclisses"),
              "nr_w": ("", "rangées"), "nc_w": ("", "colonnes par côté"), "p1_w": ("p<sub>1</sub>", "entraxe vertical"),
              "p2_w": ("p<sub>2</sub>", "entraxe horizontal"), "e2b_w": ("e<sub>2,b</sub>", "about → 1re colonne"),
              "e2_w": ("e<sub>2</sub>", "pince au bout"),
              "opt_mx": ("", "Moment de chaque section à sa position (M + V·x)"), "t_fo": ("t<sub>fo</sub>", "fourrure"),
              "els": ("", "Vérifier les contraintes de service (usage du bureau)"), "k_els": ("", "charges ELU / ELS")})
    for X, _nom in EEC.SEMELLES:
        d.update({"dis_" + X: ("", "Plats"), "tpe_" + X: ("t<sub>p</sub>", "épaisseur ext."), "bpe_" + X: ("b<sub>p</sub>", "largeur ext."),
                  "tpi_" + X: ("t<sub>p,i</sub>", "épaisseur int."), "bpi_" + X: ("b<sub>p,i</sub>", "largeur int."),
                  "nuance_" + X: ("", "Nuance des plats"), "nf_" + X: ("", "files"), "nr_" + X: ("", "rangées par côté"),
                  "e1b_" + X: ("e<sub>1,b</sub>", "about → 1re rangée"), "p1_" + X: ("p<sub>1</sub>", "entraxe des rangées"),
                  "e1_" + X: ("e<sub>1</sub>", "pince au bout"), "w_" + X: ("w", "entraxe des files"),
                  "p2_" + X: ("p<sub>2</sub>", "files d'une demi-semelle")})
    return d


COURT_DIS = {EEC.EXT: "Extérieur", EEC.INT: "Intérieur", EEC.DEUX: "Ext. + int."}
AFFICHAGE = {"dis_s": COURT_DIS, "dis_i": COURT_DIS}
SEGMENTS = frozenset({"dis_s", "dis_i", "nf_s", "nf_i", "cat"})


# ------------------------------------------------------------------ le tableau des combinaisons
def _combinaison_neuve(u):
    """« ELU n », n le premier numéro LIBRE : « ELU 2 · soulèvement » occupe le 2. Le rang de la ligne n'en était pas un —
    ajouter, retirer, ajouter donnait deux « ELU 3 »."""
    pris = {int(m.group(1)) for m in (re.match(r"ELU\s*(\d+)(?!\d)", c["nom"]) for c in u["combis"]) if m}
    return {"nom": f"ELU {next(n for n in range(1, len(pris) + 2) if n not in pris)}", "N": 0.0, "V": 0.0, "M": 0.0}


def _modifier_combis(u, reste, valeur):
    """Une saisie dans le tableau des combinaisons : [« + »] ajoute, [i, « - »] retire (jamais la dernière : il faut
    au moins une combinaison), [i, champ] écrit — le nom en texte, N, V et M en nombres signés."""
    lst = u["combis"]
    if reste == ["+"]:
        if len(lst) >= EEC.COMBIS_MAXI:
            return f"Combinaisons : {EEC.COMBIS_MAXI} au plus"
        lst.append(EEC.combinaison(_combinaison_neuve(u), len(lst) + 1))
        return None
    if len(reste) != 2:
        return "Saisie refusée : chemin de table inconnu"
    i, champ = int(reste[0]), reste[1]
    if not 0 <= i < len(lst):
        return "Saisie refusée : combinaison inconnue"
    if champ == "-":
        if len(lst) == 1:
            return "Il faut au moins une combinaison d'efforts."
        del lst[i]
        return None
    e = dict(lst[i])
    if champ == "nom":
        e["nom"] = "" if valeur is None else str(valeur)
    elif champ in ("N", "V", "M"):
        x = C.lire_nombre(valeur)
        if x is None:
            return f"{champ} : une valeur est attendue" if valeur in (None, "") else f"Nombre illisible : « {valeur} »"
        e[champ] = x
    else:
        return f"Champ inconnu : {champ}"
    lst[i] = EEC.combinaison(e, i + 1)
    return None


LISTES = {"combis": {"normaliser": EEC.combinaisons, "modifier": _modifier_combis}}


def _efforts_refuses(u):
    """Les efforts vides ou illisibles d'une note relue, comme ses autres champs (``assemblages.saisies_refusees``) : le champ est
    nommé, la vérification suspendue jusqu'à sa correction."""
    return [(f"combis/{i}/{k}", f"{nom}, {k} : une valeur est attendue") for i, nom, k in EEC.efforts_manquants(u["combis"])]


def _cas_vu(x):
    """L'indice de la combinaison dont on dessine les efforts ; −1 : la plus chargée."""
    try:
        return max(CAS_GOUVERNANT, int(x))
    except (TypeError, ValueError):
        return CAS_GOUVERNANT


def _choisir_cas(cfg, el, reste, valeur):
    el["cas_vu"] = _cas_vu(valeur)
    return None


def table_combinaisons(u, el) -> str:
    """Les combinaisons d'efforts à l'axe du joint : une carte par combinaison (son nom, N, V, M, retirer), « Ajouter
    une combinaison », puis le choix de celle dont la vue « Efforts » dessine les boulons."""
    cartes = ""
    for i, c in enumerate(u["combis"]):
        ch = ["v", "combis", i]
        retirer = (f'<span class="asm-fin"><button type="button" class="moins" data-chemin="{C._attr_chemin(ch + ["-"])}" data-valeur="1" '
                   f'title="Retirer cette combinaison">{C.icon("x")}</button></span>') if len(u["combis"]) > 1 else ""
        cartes += (f'<div class="secard asm-combi"><div class="sh2"><span class="indice">{i + 1}</span>{C.texte(ch + ["nom"], c["nom"], "nom")}'
                   f'{retirer}</div><div class="trio">'
                   f'<label><span>N (kN)</span>{C.num(ch + ["N"], c["N"], "")}</label>'
                   f'<label><span>V (kN)</span>{C.num(ch + ["V"], c["V"], "")}</label>'
                   f'<label><span>M (kN·m)</span>{C.num(ch + ["M"], c["M"], "")}</label></div></div>')
    out = (C.aide("Efforts à l'AXE du joint. N : traction positive. M positif : la semelle inférieure est tendue. Une "
                  "combinaison gravitaire et une de soulèvement couvrent les deux signes du moment.")
           + f'<div class="secards">{cartes}</div>')
    if len(u["combis"]) < EEC.COMBIS_MAXI:
        out += (f'<button type="button" class="addrow" data-chemin="v/combis/+" data-valeur="1">{C.icon("plus")}'
                'Ajouter une combinaison</button>')
    if len(u["combis"]) > 1:
        vu = _cas_vu(el.get("cas_vu"))
        vu = vu if vu < len(u["combis"]) else CAS_GOUVERNANT
        opts = [(str(CAS_GOUVERNANT), "la plus chargée")] + [(str(i), nom) for i, nom in enumerate(EEC.noms_ecrits(u["combis"]))]
        out += C.ligne("Efforts dessinés", C.choix(["cas_vu"], str(vu), opts), "",
                       "La combinaison dont la vue « Efforts » dessine les boulons.", full=True)
    return out


# ------------------------------------------------------------------ les rubriques
def _plats(u, X) -> str:
    """« ext. 280 × 15 » / « int. 2 × 100 × 10 » : les couvre-joints d'une semelle, en bref (texte)."""
    dis = u.get("dis_" + X)
    p = []
    if dis in (EEC.EXT, EEC.DEUX):
        p.append(f"ext. {C.nb(N(u.get('bpe_' + X)))} × {C.nb(N(u.get('tpe_' + X)))}")
    if dis in (EEC.INT, EEC.DEUX):
        p.append(f"int. 2 × {C.nb(N(u.get('bpi_' + X)))} × {C.nb(N(u.get('tpi_' + X)))}")
    return " + ".join(p)


def _items_semelle(X):
    return ["dis_" + X, ("duo", "tpe_" + X, "bpe_" + X), ("duo", "tpi_" + X, "bpi_" + X), "nuance_" + X,
            ("duo", "nf_" + X, "nr_" + X), ("duo", "e1b_" + X, "p1_" + X), ("duo", "e1_" + X, "w_" + X), "p2_" + X]


def _resume_efforts(u) -> str:
    n = len(u.get("combis") or [])
    return f"{n} combinaison{'s' if n > 1 else ''}"


def _sections(u, R, el):
    cfg = A.CONFIGS[CLE]
    asym = EEC.asymetrique(u)
    semelles = ([("grp", "Semelle supérieure" if asym else "Les deux semelles",
                  "Les plats, puis leurs boulons : files (parallèles à la poutre) × rangées de chaque côté du joint. La "
                  "longueur du couvre-joint se déduit des boulons.")] + _items_semelle("s"))
    if asym:
        semelles += [("grp", "Semelle inférieure")] + _items_semelle("i")
    n_b = js_str(R.n_boulons) + " " if R is not None else ""
    return [
        ("as", "Assemblage", C.esc(cfg.court), ["id_rep", ("aide", C.esc(DOMAINE))], True),
        ("pt", "Poutres", C.esc(f"{AP.profil(u, 'P')} · jeu {C.nb(N(u.get('g_j')))}"),
         [("profil", "Profilé", "profil_P", "nuance_P"), ("duo", "hP_u", "bP_u"), ("duo", "twP_u", "tfP_u"), "rP_u", "g_j"], True),
        ("cj", "Couvre-joints de semelle", C.esc(_plats(u, "s") + (" · haut ≠ bas" if asym else "")), ["sym"] + semelles, True),
        ("ea", "Éclisses d'âme", C.esc(f"2 × {C.nb(N(u.get('hp_w')))} × {C.nb(N(u.get('tp_w')))} · {C.nb(N(u.get('nr_w')))} × "
                                       f"{C.nb(N(u.get('nc_w')))} boulons"),
         [("duo", "hp_w", "tp_w"), "nuance_w", ("grp", "Boulons · rangées × colonnes de chaque côté du joint"), ("duo", "nr_w", "nc_w"),
          ("duo", "p1_w", "p2_w"), ("duo", "e2b_w", "e2_w")], True),
        ("bo", "Boulons", C.esc(f"{n_b}{u.get('boulon_u')} {u.get('classe_boulon')} · cat. {u.get('cat')}"),
         [("duo", "boulon_u", "classe_boulon"), "cat", "filet", ("duo", "mu_s", "k_s")], True),
        ("ef", "Efforts ELU", _resume_efforts(u), [("html", table_combinaisons(u, el))], True),
        A.section_options(cfg, u, el, AP.coefficients("gamma_M0", "gamma_M1", "gamma_M2", "gamma_M2n", "gamma_M3", "gamma_M3s", ("grp", "Modèle"),
                                                      "opt_mx", "t_fo", "expo", "els", "k_els")),
    ]


# ------------------------------------------------------------------ le résultat
def _piece(R, u, grp):
    """(ce que la ligne d'une pièce dit d'elle, le rôle de son sélecteur) — texte du moteur, échappé."""
    w = R.ame
    if grp == VEC.G_BS:
        n = sum(g.nb for g in R.grp.values()) * 2
        return C.esc(f"{n} {R.boulon} {u.get('classe_boulon')}"), "boulon"
    if grp == VEC.G_CJ:
        return C.esc(TEC.plats_semelle(R.grp.s) + ("" if R.sym else " · " + TEC.plats_semelle(R.grp.i))), ""
    if grp in (VEC.G_SE, VEC.G_AM):
        return C.esc(AP.profil(u, "P").replace("personnalisé", "Personnalisé")), "profil_P"
    if grp == VEC.G_BA:
        return C.esc(f"{2 * w.n} {R.boulon} {u.get('classe_boulon')}"), "boulon"
    if grp == VEC.G_EC:
        return C.esc(f"2 × {nb(w.Lp)} × {nb(w.hp)} × {nb(w.tp)} mm"), ""
    return C.esc(f"charges ELU / {nb(N(u.get('k_els')))}"), ""


def _parametres(R):
    """Les paramètres retenus (fenêtre Géométrie) : les longueurs déduites, le partage des efforts, le groupe d'âme."""
    w, cl = R.ame, R.classe
    out = [["Boulons", f"{js_str(R.n_boulons)} {R.boulon} – d0 = {F(R.d_0, 0)} mm"]]
    for X, g in R.grp.items():
        if R.sym and X == "i":
            continue
        nom = "Couvre-joints" if R.sym else "Couvre-joints, semelle " + g.qui
        out.append([nom, TEC.plats_semelle(g) + f" – longueur déduite {nb(g.Lp)} mm"])
        out.append(["Pinces transversales e2 : semelle" + (" / plat extérieur" if g.a_e else "") + (" / demi-plat (bord, âme)" if g.a_i else ""),
                    " / ".join([F(g.e2f, 1)] + ([F(g.e2e, 1)] if g.a_e else []) + ([F(g.e2i_ext, 1) + " ; " + F(g.e2i_int, 1)] if g.a_i else []))
                    + " mm"])
    out += [["Éclisses d'âme", f"2 × {nb(w.hp)} × {nb(w.tp)} mm – longueur déduite {nb(w.Lp)} mm ; pince verticale e1 = {F(w.e1, 1)} mm"],
            ["Part de l'âme : moment Iw/I, effort normal Aw/A", F(100 * R.kM_w, 1) + " % ; " + F(100 * R.kN_w, 1) + " %"],
            ["Excentricité e : axe du joint → centre du groupe d'âme", F(w.e, 1) + " mm"]]
    if R.bras.court:                              # (des plats plus près de l'axe que les semelles ; sinon h − tf)
        out.append(["Bras de levier z des couvre-joints", F(R.bras.z, 1) + " mm"])
    out += [["Inertie polaire du groupe d'âme (un côté)", F(w.J, 0) + " mm²"],
            ["Résistance du joint en flexion Mj,Rd (âme négligée)",
             (F(cl.Mj, 1) + " kNm = " + F(100 * cl.rapport, 0) + " % de Mpl,Rd = " + F(cl.Mpl, 1) + " kNm – joint " + cl.nom)
             if cl.get("defini", True) else cl.non_defini + " – joint " + cl.nom],
            ["… limitée par", cl.pire.limite + " (semelle " + cl.pire.semelle + ")"]]
    return out


def _niveau(eta) -> str:
    return "r" if eta > 1 + 1e-9 else C.niveau(eta)


def _lignes_resultat(R, u):
    """Sous les pièces : une ligne par combinaison (son taux, la vérification qu'elle charge le plus) dès qu'il y en a
    plusieurs, puis le classement du joint (EN 1993-1-8 §5.2.3)."""
    out = ""
    if len(R.cas) > 1:
        for i, c in enumerate(R.cas):
            quoi = (f"N {C.saisie(c.N)} · V {C.saisie(c.V)} · M {C.saisie(c.M)} — {A.math_html(A._minuscule(YEC.COURT.get(c.cle, c.cle)))}")
            out += C.ligne_verif(c.nom, quoi, A.taux(A.eta_vu(c.eta, c.eta <= 1 + 1e-9)), _niveau(c.eta), gov=i == R.cas_gouv)
    cl = R.classe
    if not cl.get("defini", True):
        # (reliquat 14) le cas que le moteur nomme (« Mj,Rd non défini : … »), sans classement ni pourcentage
        out += C.ligne_verif("Résistance du joint", A.math_html(cl.non_defini), None, "c", calcul="geometrie", etat_txt="non classé")
        return out
    out += C.ligne_verif("Résistance du joint", f"M<sub>j,Rd</sub> = {C.fr(cl.Mj, 1)} kN·m · {C.pc(A.taux(cl.rapport))}{C.NBSP}% de "
                         f"M<sub>pl,Rd</sub>", None, "c", calcul="geometrie", etat_txt="pleine" if cl.pleine else "partielle")
    return out


def _table_efforts(R, i) -> str:
    """Les efforts de chaque boulon d'âme sur les éclisses, pour la combinaison ``i`` (signés : x vers la droite, z
    vers le bas) — le tableau de la vue « Efforts »."""
    c = R.cas[i]
    pire = max(c.tab, key=lambda b: b["f"]) if c.tab else None
    lignes = [[("à gauche" if b["cote"] < 0 else "à droite") + f" · {b['i']} / {b['j']}", C.fr(b["x"], 1), C.fr(b["y"], 1),
               C.fr(b["fx"], 2), C.fr(b["fz"], 2), (f"<b>{C.fr(b['f'], 2)}</b>" if b is pire else C.fr(b["f"], 2))] for b in c.tab]
    return ('<div class="ck-g asm-large"><div class="ck-t">Effort de chaque boulon d\'âme sur les éclisses · ' + C.esc(c.nom) + '</div>'
            + A.tableau(["Côté · rangée / colonne", "x (mm)", "y (mm)", "F<sub>x</sub> (kN)", "F<sub>z</sub> (kN)", "F (kN)"], lignes,
                        droite=(1, 2, 3, 4, 5), classe="asm-tab")
            + '<div class="asm-note">Corps libre : les deux éclisses. x vers la droite, z vers le bas ; la colonne 1 est la plus '
              'proche du joint. La somme des efforts et des moments est nulle.</div></div>')


def _blocs(R, grp):
    """Le tableau des efforts par boulon dans la fenêtre des boulons d'âme : la combinaison qui les charge le plus."""
    if grp != VEC.G_BA or not R.cas:
        return ""
    return _table_efforts(R, R.cas_de.get("bv_w", R.cas_gouv))


def _cas_ecrit(R, c) -> str:
    """Le contexte d'une vérification (``c.vals`` : le nom de sa combinaison s'il y en a plusieurs, puis la pièce que le moteur nomme —
    « deux rives sous Nw ») à l'écriture de l'écran : la pièce prend ses indices, « N_w » comme dans les formules de la même fenêtre (réunion
    de l'étape 5 — la garde des écritures a TROUVÉ les deux) ; le nom de la combinaison, TAPÉ, reste ce qui a été tapé."""
    if len(R.cas) <= 1:
        return C.indices(c.vals)
    rang = R.cas_de.get(c.key)
    nom = R.cas[rang].nom if rang is not None else ""
    return nom + C.indices(c.vals[len(nom):]) if nom and c.vals.startswith(nom) else c.vals


def _formules(R, c):
    """Les substitutions d'une vérification ; la combinaison (et la semelle) qui la gouverne en première ligne."""
    aide, lignes = A.lignes_sub(R, c, FEC)
    if c.vals:
        lignes = [{"parts": ["cas le plus chargé"], "res": _cas_ecrit(R, c), "niveau": ""}] + lignes
    return aide, lignes


def _hypotheses(R, u):
    """Les pastilles de plus : l'acier des plats (chaque pièce à SON épaisseur), le modèle."""
    plats = []
    for X, g in R.grp.items():
        if R.sym and X == "i":
            continue
        for c, nom in (("e", "couvre-joint ext."), ("i", "demi-plats int.")):
            if g["a_" + c]:
                plats.append(f"{nom}{'' if R.sym else ' ' + g.qui[:3] + '.'} f<sub>y</sub> = {C.nb(g['fy_' + c])} · f<sub>u</sub> = {C.nb(g['fu_' + c])}")
    plats.append(f"éclisses f<sub>y</sub> = {C.nb(R.ame.fy)} · f<sub>u</sub> = {C.nb(R.ame.fu)}")
    return ["Plats · " + " ; ".join(plats) + " N/mm²", MODELE]


def _entete(u, R):
    """(sous-titre, lignes, bande) de l'en-tête des vues : le profilé et son acier, les boulons, puis les efforts de la
    combinaison la plus chargée dans la bande."""
    cfg = A.CONFIGS[CLE]
    lignes = [f"Poutres {A.piece_txt(u, 'P')}", f"Boulons {u.get('boulon_u')} {u.get('classe_boulon')} · catégorie {u.get('cat')}"]
    combis = u.get("combis") or []
    i = R.cas_gouv if (R is not None and R.get("cas") and R.cas_gouv < len(combis)) else 0
    bande = None
    if combis:
        c = combis[min(i, len(combis) - 1)]
        lu = {k: "—" if c[k] is None else A.effort_saisi(c[k]) for k in ("N", "V", "M")}            # (None : à corriger)
        bande = [("V", "Ed", lu["V"], "kN")] + [(k, "Ed", lu[k], un) for k, un in (("N", "kN"), ("M", "kN·m")) if c[k] != 0]
    return C.esc(cfg.court), lignes, bande


def _vues(R, niveau, hl, el=None):
    """Les vues de la toile : élévation, plan du couvre-joint (deux si les semelles diffèrent), coupe, efforts."""
    opt = SEC.options_ecran(R, niveau, hl)
    opt.editables = niveau >= 1
    vu = _cas_vu((el or {}).get("cas_vu"))
    cas = vu if 0 <= vu < len(R.cas) else None
    nom = R.cas[cas if cas is not None else R.cas_gouv].nom if R.cas else ""
    u = R.u
    vues = [("elevation", "Élévation", "Élévation", SEC.elevation(R, opt), f"{u.profil_P} · jeu de {nb(u.g_j)} mm à l'axe")]
    if R.sym:
        vues.append(("plan", "Vue en plan", "Plan", SEC.plan(R, opt, "s"), "le couvre-joint d'une semelle, vu de dehors"))
    else:
        vues += [("plan", "Vue en plan · semelle supérieure", "Plan sup.", SEC.plan(R, opt, "s"), "vue de dessus"),
                 ("plan_inf", "Vue en plan · semelle inférieure", "Plan inf.", SEC.plan(R, opt, "i"), "vue de dessous")]
    vues += [("coupe", "Coupe", "Coupe", SEC.coupe(R, opt), "dans une rangée de boulons"),
             ("efforts", "Efforts dans les boulons", "Efforts", SEC.efforts(R, SEC.options_rapport(), cas),
              f"{nom} · effort de chaque boulon d'âme sur les éclisses, le plus chargé cerclé")]
    return vues


# ------------------------------------------------------------------ le prédimensionnement
SOUS_TITRE_SOLUTIONS = "un clic recopie boulons, couvre-joints et éclisses · efforts, profilé et aciers gardés"
GARDE_SOLUTIONS = "efforts, profilé et aciers gardés"
AIDE_REGLES = ("Les règles des solutions proposées : le taux à tenir, les pinces et entraxes de détail (k · d0). Tous les "
               "diamètres du catalogue sont essayés, aux cotes multiples de 5 mm (au millimètre si aucun ne convient). Une "
               "solution ne change jamais un effort, le profilé, un acier, le jeu ni la disposition choisie des couvre-joints.")


def _groupe_txt(v, X) -> str:
    return f"{C.nb(N(v.get('nf_' + X)))} × {C.nb(N(v.get('nr_' + X)))}"


def nom_solution(v) -> str:
    """« 20 M20 · semelles 2 × 2 · âme 2 × 1 » : une solution en quelques mots, depuis ses saisies (son nom la
    désigne : un seul par diamètre)."""
    sem = _groupe_txt(v, "s") if not EEC.asymetrique(v) else f"{_groupe_txt(v, 's')} et {_groupe_txt(v, 'i')}"
    return (f"{PEC.boulons(v)} {v.get('boulon_u')} · semelles {sem} · âme {C.nb(N(v.get('nr_w')))} × {C.nb(N(v.get('nc_w')))}")


def detail_solution(v) -> str:
    """La géométrie d'une solution : ses plats, puis les pinces et entraxes des semelles et de l'âme (texte)."""
    plats = _plats(v, "s") + (" · inf. " + _plats(v, "i") if EEC.asymetrique(v) else "")
    return (f"couvre-joints {plats} · éclisses {C.nb(N(v.get('hp_w')))} × {C.nb(N(v.get('tp_w')))} · semelles e1 "
            f"{C.nb(N(v.get('e1_s')))} / p1 {C.nb(N(v.get('p1_s')))} / w {C.nb(N(v.get('w_s')))} · âme p1 {C.nb(N(v.get('p1_w')))}"
            f" / p2 {C.nb(N(v.get('p2_w')))} mm")


def _aucune_solution(cfg, X, court: bool = False) -> str:
    """Ce que l'écran dit quand aucune disposition ne passe (HTML) : le meilleur joint essayé, la vérification qui y reste
    au-delà de 100 %, puis quoi changer — la POUTRE elle-même quand c'est sa semelle ou son âme percée qui ne suffit pas
    (aucun boulon de plus n'y change rien). ``court`` — le bloc « À corriger » du résultat : sans le joint essayé."""
    b = X.blocage
    if b is None and X.get("geometrie") is not None:
        R = X.geometrie
        a = next((x for x in R.alerts if x.block), None)
        titre, det = NEC.ligne_alerte(a, R) if a is not None else ("géométrie non valide", "")
        return (f"<b>Aucune solution : la géométrie n'est pas valide.</b> Quelle que soit la disposition des boulons — "
                f"{A.math_html(titre)}" + (f" ({A.math_html(det)})" if det else "") + ". À corriger d'abord.")
    if b is None or b.gov is None:
        return ("<b>Aucune solution avec ce profilé.</b> Aucun boulon (M12 à M36) ne loge dans la semelle avec ces "
                "couvre-joints : la rondelle porterait sur le congé, ou la pince de rive manque. Changer la disposition des "
                "couvre-joints, ou prendre un profilé à semelle plus large.")
    g = b.gov
    dit = ("<b>Aucune solution avec ce profilé.</b> " + ("" if court else f"Au mieux, avec {C.esc(A.ecrite(nom_solution(b.u)))} : ")
           + f"<b>{C.esc(g.grp)} · {A.math_html(A._minuscule(A._court(cfg, g)))}</b> reste à "
             f"{C.pc(A.taux(min(b.R.eta_max, 9.99)))}{C.NBSP}% ({A._comparaison(cfg, g)}). ")
    if g.grp in (VEC.G_SE, VEC.G_AM) or g.key.startswith(("els_se", "els_am")):
        return dit + ("C'est la POUTRE qui ne suffit pas au droit du joint (ses trous) : déplacer le joint vers une "
                      "section moins sollicitée, ou changer de profilé.")
    return dit + "Revoir les efforts, déplacer le joint ou changer de profilé."


def _piece_en_cause(X):
    """Sans solution : le profilé à changer — le seul du joint — ; None quand c'est la géométrie de base qui est
    refusée, ou quand aucun boulon ne loge (un profilé plus haut de la même famille n'a pas une semelle plus large)."""
    b = X.blocage
    return "profil_P" if (b is not None and b.gov is not None) else None


def _exemples():
    """« Charger » de la rubrique Options : le joint de la note du bureau, puis les exemples publiés du banc."""
    d = EEC.defaults()
    out = [("BUREAU", "Note du bureau · HEA 280, V 88 · M 22,88", dict(d, **XEC.BUREAU))]
    for x in XEC.EXEMPLES:
        out.append((x["id"], f"{x['id']} · {x['titre'][:40]}", dict(d, **x["inp"])))
    return out


def _dimensions():
    """Les valeurs PROVISOIRES des dimensions vides d'un profilé « Personnalisé » : celles du profilé par défaut."""
    p = find(DB["profils"], EEC.defaults()["profil_P"])
    return {"hP_u": p["h"], "bP_u": p["b"], "twP_u": p["tw"], "tfP_u": p["tf"]}


A.enregistrer(A.Config(
    cle=CLE, E=EEC, calculer=MEC.compute, S=YEC, N=NEC, publies=XEC, vues=_vues, vues_avec_etat=True, sections=_sections,
    libelles=_libelles(), affichage=AFFICHAGE, segments=SEGMENTS, formules=_formules, parametres=_parametres, piece=_piece,
    non_reverifies=NON_REVERIFIES, dimensions=_dimensions(), entiers=frozenset(EEC.ENTIERS), listes=LISTES, refus=_efforts_refuses, blocs=_blocs,
    lignes_resultat=_lignes_resultat, hypotheses=_hypotheses, entete=_entete, garde=GARDE,
    etat={"cas_vu": _cas_vu}, actions={"cas_vu": _choisir_cas}, visserie_defaut=EEC.VISSERIE_DEFAUT, exemples=_exemples,
    predim=dict(moteur=PEC, genre="eclisses", nom=nom_solution, detail=detail_solution, chercher=PEC.chercher,
                aucune=_aucune_solution, piece_en_cause=_piece_en_cause, sous_titre=SOUS_TITRE_SOLUTIONS,
                garde=GARDE_SOLUTIONS, aide_regles=AIDE_REGLES),
    retouchables=RETOUCHABLES, grilles=GRILLES,
    titres_profils={"profil_P": "Poutres · profilé"}, noms_aciers={"P": "poutres"},
    normes={VEC.G_CJ: "EN 1993-1-1 · EN 1993-1-8", VEC.G_SE: "EN 1993-1-1 · EN 1993-1-8", VEC.G_EC: "EN 1993-1-1 · EN 1993-1-8",
            VEC.G_AM: "EN 1993-1-1", VEC.G_ELS: "usage du bureau"},
    regle_33="e ≥ 1,2·d<sub>0</sub> ; p<sub>1</sub> ≥ 2,2·d<sub>0</sub> ; p<sub>2</sub> et w ≥ 2,4·d<sub>0</sub>"))
