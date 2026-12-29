# -*- coding: utf-8 -*-
"""Ce que les fichiers d'entrées des assemblages ont en COMMUN.

Chaque ``entrees.py`` garde ce qui lui est propre : ses défauts, ses groupes, ses libellés, ses conditions à lui.
Ce qui était recopié à l'identique d'un fichier à l'autre est ici, une fois (migration, étape 5, 29/12/2026) :

- les listes de choix lues dans les bibliothèques (``PROFILS``, ``ACIERS``, ``BOULONS``, ``CLASSES``, ``OUI_NON``) ;
- les mots des modes de calcul, de la nature de la traction et de l'appui sur un poteau ;
- les conditions d'affichage que plusieurs écrans partagent (``perso_P``, ``mode_predim``, ``traction``…) ;
- ``champ`` (un champ du formulaire) et ``dimensions_perso`` (les cinq cotes d'un profilé personnalisé) ;
- ``lectures`` : ce que tout assemblage tire de ses ``GROUPES`` ;
- ``corniere_inegale`` : la condition d'affichage de l'orientation des doubles cornières.
"""
from acier.bibliotheques import DB, PERSO, noms

MODE_VERIF = "VÉRIFICATION"
MODE_PREDIM = "PRÉDIMENSIONNEMENT"

# Nature de l'effort normal de traction : ELU fondamental (fy/γM0, γM2), ou force de chaînage « tying » en situation
# accidentelle (MSB P5 §2.3 : fu/γMu, vérifiée SEULE, sans VEd).
NAT_ELU = "ELU fondamental"
NAT_TYING = "Tying (accidentel)"

# Cas d'appui d'une attache poutre–poteau — LA clé centrale de la famille (POUTRE_POTEAU.md §1.2) : sur l'AILE du poteau
# (cas a : un plat ou des cornières vivent dans le plan de l'âme du poteau ; une platine d'about porte sur la face
# extérieure d'une aile, deux files symétriques par rapport à l'âme) ou dans son ÂME (cas b : l'attache est
# perpendiculaire à l'âme ; une platine porte sur l'âme, entre les ailes).
APPUI_AILE = "Aile du poteau"
APPUI_AME = "Âme du poteau"

PROFILS = [PERSO] + noms(DB["profils"])
ACIERS = noms(DB["aciers"]) + [PERSO]
BOULONS = noms(DB["boulons"])
CLASSES = noms(DB["classes"])
OUI_NON = ["Oui", "Non"]


# --------------------------------------------------------------- conditions
def perso_P(u):
    return u.get("profil_P") == PERSO


def perso_S(u):
    return u.get("profil_S") == PERSO


def cat_non_A(u):
    return u.get("cat") != "A"


def cat_B(u):
    return u.get("cat") == "B"


def mode_predim(u):
    return u.get("mode_calc") != MODE_VERIF


def sur_ame(u):
    """Cas (b) : l'attache est dans l'ÂME du poteau."""
    return u.get("appui") == APPUI_AME


def tying(u):
    return u.get("nat_N") == NAT_TYING


def traction(u):
    """NEd > 0 : la nature de la traction (ELU / tying) n'a de sens qu'alors —
    le moteur fait NEd = max(0, N_Ed), une compression n'a pas de nature."""
    try:
        return float(str(u.get("N_Ed")).strip().replace(",", ".")) > 0
    except (TypeError, ValueError):
        return False


def tying_N(u):
    """γMu ne sert qu'au tying effectif : nature Tying ET NEd > 0."""
    return tying(u) and traction(u)


# ------------------------------------------------------------------- champs
def champ(k, l, t="n", o=None, un=None, h=None, si=None):
    """Un champ : clé, libellé, type (n nombre / s choix / x texte), options,
    unité, aide, condition d'affichage."""
    return dict(k=k, l=l, t=t, o=o, un=un, h=h, si=si)


def dimensions_perso(X, cond):
    """Les cinq dimensions d'un profilé personnalisé (``X`` : la lettre de la pièce)."""
    return [dict(k=f"{d}{X}_u", l=f"{d} (personnalisé)", t="n", un="mm", si=cond)
            for d in ("h", "b", "tw", "tf", "r")]


def lectures(groupes, defauts):
    """Ce que tout assemblage tire de ses ``groupes`` et de ses ``defauts()`` — dans l'ordre :

    - ``UNITE`` : l'unité de chaque clé, précédée d'une espace (vide pour un nombre sans unité) ;
    - ``CHAMPS`` : le champ de chaque clé ;
    - ``groupes_visibles(u)`` : les groupes et les champs affichables pour l'état ``u`` ;
    - ``champ_visible(u, k)`` : le champ ``k`` est-il affiché dans la configuration ``u`` ? ;
    - ``charger_json(objet)`` : un fichier enregistré, fusionné sur les défauts clé par clé — une clé inconnue est
      ignorée, une clé absente garde son défaut (un fichier sans ``appui`` reçoit donc l'appui par défaut).
    """
    unites, par_cle = {}, {}
    for g in groupes:
        for f in g["f"]:
            unites[f["k"]] = " " + f["un"] if f.get("un") and f["un"] != "-" else ""
            par_cle[f["k"]] = f

    def groupes_visibles(u):
        out = []
        for g in groupes:
            if g.get("si") and not g["si"](u):
                continue
            champs = [f for f in g["f"] if not f.get("si") or f["si"](u)]
            out.append((g, champs))
        return out

    def champ_visible(u, k):
        return any(f["k"] == k for _, fs in groupes_visibles(u) for f in fs)

    def charger_json(objet):
        d = defauts()
        if not isinstance(objet, dict):
            raise ValueError("Structure JSON inattendue")
        for k in d:
            if k in objet:
                d[k] = objet[k]
        return d

    return unites, par_cle, groupes_visibles, champ_visible, charger_json


def corniere_inegale(u):
    """Doubles cornières, sur une poutre porteuse comme sur un poteau : l'orientation (la grande aile côté support ou côté
    poutre portée) n'a de sens que pour une cornière à ailes inégales — celles de ``DB.cornieres`` où a1 ≠ a2 — ou
    Personnalisé (charte du 31/10/2026) ; la valeur reste en session et dans le fichier. En prédimensionnement la
    cornière est celle de la proposition, à ailes égales (le moteur prend bA = bB = pd.leg et ignore l'orientation) :
    le champ n'est pas rendu. (Écrite dans les deux ``entrees.py`` jusqu'au 29/12/2026.)"""
    if mode_predim(u):
        return False
    if u.get("corn_u") == PERSO:
        return True
    c = next((x for x in DB["cornieres"] if x["n"] == u.get("corn_u")), None)
    return c is not None and c["a1"] != c["a2"]
