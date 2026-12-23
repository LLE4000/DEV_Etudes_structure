# -*- coding: utf-8 -*-
"""Les TIGES DYWIDAG de coffrage de la Bibliothèque Acier (rubrique « Résistance des barres », docs/site/BIBLIOTHEQUES.md
§ 2.3, révision du 01/12/2026) : la gamme du fabricant, référence par référence, et ce qui s'en recalcule.

LA SOURCE (gardée HORS du dépôt ; seules les valeurs utiles sont écrites ici, avec leur page) : DYWIDAG, brochure
« DYWIDAG Form Ties » (anglais, 20 pages ; PDF créé le 27/05/2026, téléchargement daté du 26/05/2026 sur
concrete.dywidag.com ; dernière page « © Copyright 2023 DYWIDAG »). Les CHARGES sont celles du fabricant, transcrites une
fois — aucune n'est un calcul de l'Eurocode :
- « Working Load » → la CHARGE ADMISSIBLE FABRICANT (traction axiale), à comparer à un effort de SERVICE, dans les
  conditions d'emploi de la brochure (accessoires de la même série, efforts transversaux repris par des cônes) ;
- « Max Load » → la CHARGE MAXIMALE publiée, une charge de RUPTURE (elle vaut A · f_tk pour la DYWIDAG Threadbar : voir
  ``recalcul``) ;
- aucune résistance de calcul à l'ELU n'est publiée : aucune n'est déduite (aucune conversion ELS ↔ ELU).

Ce qui se RECALCULE (la documentation le permet pour la DYWIDAG Threadbar, nuance « St 900/1100 », « f_tk = 1 100 N/mm² »,
p. 3) : A = π · Ø²/4 sur le diamètre nominal, A · f_tk comparé à la charge maximale publiée (15 : 194,4 kN contre 190, −2,3 %
— la section réelle n'est pas publiée : « À confirmer » ; 20 et 26,5 : à 0,2 % près), et A · 900 MPa (la limite
d'élasticité de la désignation) — un calcul, jamais une valeur du fabricant. Le rapport charge maximale / charge de
service (2,11 à 2,16 pour la Threadbar) est un CONSTAT, pas une règle. MUKUSOL : la nuance n'est pas publiée — rien ne se
recalcule.

Le CISAILLEMENT : le fabricant demande d'éviter les efforts tranchants et les poussées latérales sur les tiges (p. 12) et
fait reprendre les efforts transversaux par des cônes (p. 15 : « ni les tiges ni le béton ne peuvent reprendre des
efforts tranchants particuliers ») — aucune capacité au cisaillement de la tige (révision du 02/12/2026 : une valeur de
cisaillement n'est donnée que pour un cas documenté pour CETTE barre et CE montage ; la brochure n'en documente aucun —
le cône d'escalade et sa « Shear Load » sont des accessoires, hors de la fiche de la barre).

Le FILETAGE : « à pas gros », laminé à chaud, « continu sur les deux faces », qui « ne fait pas tout le tour de la barre »
(p. 3) — deux rangées de nervures de filet sur deux faces opposées, deux bandes lisses entre elles. Le PAS et le profil
du filet ne sont PAS publiés (ni dans la brochure, ni sur la page du produit) : le dessin est un schéma de principe.
Bibliothèque standard seule.
"""
import math
from typing import Dict, List, Optional

from acier import ecriture as ECR

DOCUMENT = "DYWIDAG, brochure « DYWIDAG Form Ties » (anglais, PDF du 27/05/2026, téléchargement du 26/05/2026)"
SITE = "concrete.dywidag.com"
# les documents publics (vérifiés le 02/12/2026 : ils répondent) — la brochure et la page du produit
DOCUMENT_URL = "https://concrete.dywidag.com/en/files/dywidag-formties-brochure"
PRODUIT_URL = "https://concrete.dywidag.com/en/products/dywidag-formties/threadbars/dywidag-threadbar"
EDITION = "© 2023 ; PDF du 27/05/2026"
# les libellés D'ORIGINE des deux charges (p. 3)
LIBELLE_ADMISSIBLE = "Working Load"
LIBELLE_MAX = "Max Load"
# Ce que la fiche cite : (organisme, document, édition, ce qui y est lu, lien)
DOCUMENTS = (
    {"organisme": "DYWIDAG", "document": "brochure « DYWIDAG Form Ties » (anglais, 20 pages)", "edition": EDITION,
     "lieu": "p. 3 : gamme, « Working Load » et « Max Load » ; p. 7 à 10 : écrous et manchons ; p. 12 et 15 : efforts transversaux ; "
             "p. 5 : arrachement", "url": DOCUMENT_URL},
    {"organisme": "DYWIDAG", "document": "page du produit « DYWIDAG Threadbar »", "edition": "consultée le 01/12/2026",
     "lieu": "la gamme et le filetage (le pas n'y est pas publié)", "url": PRODUIT_URL},
)
# les deux gammes de la brochure (p. 3)
GAMMES = {
    "FA": {"nom": "DYWIDAG Threadbar", "type": "type FA, laminée à chaud",
           "soudure": "insensible aux projections de soudure ; soudabilité limitée (agrément allemand) — le soudage n'est pas recommandé"},
    "MUKUSOL": {"nom": "MUKUSOL Threadbar", "type": "laminée à froid",
                "soudure": "soudable — procédés et méthodes : consulter DYWIDAG"},
}
F_TK = 1100.0        # N/mm² — « f_tk = 1,100 N/mm² » (p. 3), la DYWIDAG Threadbar
F_YK_DESIGNATION = 900.0   # N/mm² — le premier nombre de la nuance « St 900/1100 » (p. 3) : la limite d'élasticité de la désignation

# la gamme, référence par référence (p. 3) : (référence, gamme, Ø nominal, Ø sur filets, nuance publiée, charge maximale
# kN, charge de service kN, masse kg/m, remarque)
BARRES = (
    ("15 FA 0105", "FA", 15.0, 17.0, "St 900/1100", 190.0, 90.0, 1.44, ""),
    ("20 FA 0105", "FA", 20.0, 23.0, "St 900/1100", 345.0, 160.0, 2.51, ""),
    ("26 FA 0105", "FA", 26.5, 31.0, "St 900/1100", 606.0, 283.0, 4.46, ""),
    ("12 FS 0000", "MUKUSOL", 12.0, 14.0, None, 60.0, 30.0, 1.04, ""),
    ("15 FS 0000", "MUKUSOL", 15.0, 17.0, None, 170.0, 80.0, 1.50, ""),
    ("15 VA 0000", "MUKUSOL", 15.0, 17.0, None, 140.0, 70.0, 1.58, "inox, nuance « VA »"),
    ("20 FS 0000", "MUKUSOL", 20.0, 23.0, None, 275.0, 140.0, 2.60, ""),
    ("26 ES 0000", "MUKUSOL", 26.5, 30.0, None, 500.0, 240.0, 4.56, ""),
)
PAGE_GAMME = 3
GALVANISEE = "toutes aussi galvanisées : référence suivie de « /V » (p. 3)"
REFERENCES = tuple(b[0] for b in BARRES)
REFERENCE_DEFAUT = "15 FA 0105"

# les ACCESSOIRES (écrous, manchons), « sauf mention » (p. 7 à 10) : la série de la référence → charge de service (kN)
ACCESSOIRES = {"12 F": 30.0, "15 F": 90.0, "20 F": 160.0, "26 E": 250.0}
PAGES_ACCESSOIRES = "p. 7 à 10"
# les accessoires dont la charge de service est mentionnée à part (p. 9 et 10)
EXCEPTIONS_ACCESSOIRES = (("26 E 2002/60", "écrou hexagonal", 200.0, 9), ("15 F 2002/90", "manchon hexagonal", 80.0, 10),
                          ("26 E 3005/120", "manchon hexagonal", 200.0, 10))
# la série d'accessoires d'une barre : le diamètre de la référence et la lettre de série (« 15 FA » → « 15 F », « 26 ES »
# → « 26 E ») ; la 15 VA (inox) n'a pas de série « sauf mention » dans la brochure
SERIE_ACCESSOIRES = {"15 FA 0105": "15 F", "20 FA 0105": "20 F", "26 FA 0105": "26 E", "12 FS 0000": "12 F",
                     "15 FS 0000": "15 F", "20 FS 0000": "20 F", "26 ES 0000": "26 E", "15 VA 0000": None}

# le CISAILLEMENT : ce que dit le fabricant (p. 12, p. 15) — aucune capacité de la tige
CISAILLEMENT_P12 = ("« Shear forces and lateral pressure caused by steel brackets should be avoided when using anchor bars or products "
                    "derived from threadbars. Cones must be used for deflecting lateral forces. » (p. 12)")
CISAILLEMENT_P15 = ("« Since neither Threadbars nor concrete can absorb special shear forces/lateral forces […], these forces must be "
                    "deviated via Climbing Cones. » (p. 15)")
# l'arrachement dans le béton (p. 5) : « les valeurs réelles dépendent de nombreux facteurs : essais d'arrachement sur
# chantier recommandés »
ARRACHEMENT = "arrachement dans le béton : les valeurs dépendent de nombreux facteurs — essais d'arrachement sur chantier (p. 5)"
PAS_NON_PUBLIE = "pas et profil du filet non publiés (brochure et page du produit) — À confirmer"


def barre(reference: str) -> Dict:
    """La barre ``reference`` (« 15 FA 0105 ») : tout ce que la brochure en dit. ValueError si elle n'y est pas."""
    for ref, gamme, dn, df, nuance, fmax, fser, masse, rem in BARRES:
        if ref == reference:
            g = GAMMES[gamme]
            return {"reference": ref, "gamme": gamme, "nom": g["nom"], "type": g["type"], "soudure": g["soudure"],
                    "d_nom": dn, "d_filet": df, "nuance": nuance, "F_max": fmax, "F_service": fser, "masse": masse,
                    "remarque": rem, "page": PAGE_GAMME, "galvanisee": f"{ref}/V"}
    raise ValueError(f"référence DYWIDAG inconnue : {ECR.repete(reference)} ({', '.join(REFERENCES)})")


def recalcul(reference: str) -> Dict:
    """Ce qui se recalcule de la barre ``reference`` : la section nominale A = π · Ø²/4, et — si la nuance est publiée —
    A · f_tk (la charge de rupture recalculée) et son écart à la charge maximale publiée, A · f_yk de la désignation ;
    le rapport charge maximale / charge de service (un constat). ``nuance_publiee`` False : rien d'autre."""
    b = barre(reference)
    A = math.pi * b["d_nom"] ** 2 / 4.0
    out = {"A": A, "rapport": b["F_max"] / b["F_service"], "nuance_publiee": b["nuance"] is not None,
           "F_tk": None, "ecart": None, "F_yk": None}
    if b["nuance"] is not None:
        out["F_tk"] = A * F_TK / 1000.0
        out["ecart"] = b["F_max"] / out["F_tk"] - 1.0
        out["F_yk"] = A * F_YK_DESIGNATION / 1000.0
    return out


def accessoires(reference: str) -> Dict:
    """La charge de service « sauf mention » des écrous et manchons de la série de la barre (p. 7 à 10), et laquelle de
    la barre ou de l'accessoire est la plus faible (``gouverne``) ; ``serie`` None : aucune série dans la brochure
    (« À confirmer »)."""
    b = barre(reference)
    serie = SERIE_ACCESSOIRES[reference]
    if serie is None:
        return {"serie": None, "F_service": None, "gouverne": None, "exceptions": []}
    f = ACCESSOIRES[serie]
    exc = [e for e in EXCEPTIONS_ACCESSOIRES if e[0].startswith(serie + " ")]
    return {"serie": serie, "F_service": f, "gouverne": "accessoire" if f < b["F_service"] else ("barre" if b["F_service"] < f else "egal"),
            "exceptions": exc}


def gamme() -> List[Dict]:
    """Toute la gamme, dans l'ordre de la brochure."""
    return [barre(b[0]) for b in BARRES]
