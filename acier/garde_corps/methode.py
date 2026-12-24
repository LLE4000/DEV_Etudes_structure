# -*- coding: utf-8 -*-
"""Les textes de méthode du garde-corps, courts, écrits une fois : le volet « Méthode et sources » de l'écran
et la page 2 de la note les lisent ici. Les hypothèses chiffrées (charges, limites, sections)
sont imprimées par la note elle-même, en tête : ici, seulement les règles."""
from typing import Dict, List

from acier import ecriture as EC
from acier import materiaux as MA

from .membres import COEF_CONTINUE, FLECHE_X_DEFAUT, GAMMA_ADM, GAMMA_Q

# (lot DH, étape 4, P9 — K6.2, décision du bureau du 19/12/2026, Q4 a) LA LIMITE DE FLÈCHE dit la longueur de CHAQUE élément :
# H pour un montant (une console de hauteur H), L pour la main courante, les lisses et les barreaux (leur portée) — un
# « L/100 » global était faux pour le montant, un « H/100 » global le serait pour la lisse. Ce texte est celui du DÉFAUT
# (x = FLECHE_X_DEFAUT, écrit comme saisi par ``acier.ecriture`` — les chiffres de api_web/fleche.limite) : la note y écrit
# la valeur SAISIE (``sections(…, fleche=…)``, composée par api_web/fleche.limite)
FLECHE_DEFAUT = f"H/{EC.saisie(FLECHE_X_DEFAUT)} (montants), L/{EC.saisie(FLECHE_X_DEFAUT)} (lisses, barreaux) — ou une valeur en mm"

# l'exemple chiffré du texte (``exemple_els``) : la nuance du garde-corps à sa première bande d'épaisseur (S235 : 16 mm,
# tableau 3.3 ANB) — chaque pièce, elle, prend la f_y de SON épaisseur


def reference_fy(nuance: str = "S235") -> str:
    """Les tableaux de l'ANB où se lit la f_y de ``nuance`` — laminés, puis tubes finis à chaud et formés à froid :
    « tableau 3.3 ANB ; 3.8 et 3.10 ANB pour les tubes » pour le S235, le S275 et le S355 (EN 10025-2, EN 10210-1,
    EN 10219-1), « tableau 3.4 ANB ; 3.9 et 3.11 ANB pour les tubes » pour le S355 N/NL et le S460 N/NL (EN 10025-3).
    Lue dans la table unique (``MA.ligne``), jamais recopiée : la référence suit la nuance du garde-corps."""
    lam, chaud, froid = (MA.ligne(nuance, p)["tableau"] for p in ("lamine", "creux_chaud", "creux_froid"))
    return f"tableau {lam} ; {chaud.replace(' ANB', '')} et {froid} pour les tubes"


def _fr(x: float) -> str:
    """Un nombre à une décimale, virgule française (156,7)."""
    return f"{x:.1f}".replace(".", ",")


def _g(x: float) -> str:
    """Un coefficient écrit tel quel, virgule française (1,5) — lot B, brief v12 § 19.2 (« γ_Q = 1.5 »)."""
    return f"{x:g}".replace(".", ",")


def exemple_els(nuance: str = "S235") -> str:
    """L'exemple chiffré de la vérification à l'ELS pour ``nuance``, à sa première bande d'épaisseur (lot B, brief v12
    § 19.2 : il suivait toujours le S235) : « 156,7 N/mm² pour le S235 jusqu'à 16 mm), τ_adm = σ_adm/√3 (90,5 » ;
    S460 N/NL : 306,7 et 177,1. Lu dans la table unique (``MA.fy``, ``MA.bornes``), jamais recopié."""
    t = MA.bornes(nuance)[0][0]
    sig = MA.fy(nuance, t) / GAMMA_ADM
    return (f"{_fr(sig)} N/mm² pour le {nuance} jusqu'à {t:g} mm), τ_adm = σ_adm/√3 ({_fr(sig / 3 ** 0.5)}")


SECTIONS: List[Dict] = [
    {"titre": "Modèle",
     "paragraphes": [
         "Montant principal : console encastrée en pied, chargée en tête par P = q_h × s_trib (s_trib : demi-somme des entraxes "
         "voisins ; un montant d'angle reçoit une demi-travée de chaque tronçon dans deux directions, section et fixation "
         "vérifiées dans les deux orientations). M = P·H, V = P, f = P·H³/(3EI). La charge ponctuelle Q, si elle est prise, agit "
         "au droit du montant, avec P ou à part ; sous une main courante continue, un appui intérieur reçoit la réaction de la poutre "
         "continue (k_R·q_h·L ; travées inégales : k_R·q_h·s_trib) ; sous la pression q_r (cas 4), les réactions du remplissage à leur hauteur (main courante et lisse "
         "basse, ou chaque lisse) : M = Σ R·y, f = Σ R·y²·(3H − y)/(6EI).",
         "Main courante : poutre de portée l'entraxe le plus grand, sur deux appuis (M = qL²/8, f = 5qL⁴/(384EI)) ou continue, chargée "
         f"sur les travées les plus défavorables (M = {' / '.join(EC.saisie(COEF_CONTINUE[n][0], dec=4) for n in (2, 3, 4))} qL² pour 2 / 3 / ≥ 4 "
         "travées égales d'un tronçon ; inégales : sur deux appuis ; sur montants : flèche de deux appuis). "
         "La charge horizontale fléchit l'axe faible (h vertical), la verticale l'axe fort ; elle reprend aussi sa part de q_r (cas 4).",
         "Barreaux : poutre sur deux appuis entre la lisse basse et la main courante (portée déduite de H, h_bas et des sections) ; "
         "lisses intermédiaires : poutre entre montants, posée h vertical comme la main courante (la charge horizontale fléchit l'axe faible). Charge ponctuelle Q_r à mi-portée (cas 3) ou pression q_r × entraxe (cas 4). "
         "Un barreau plat posé de champ est vérifié au déversement (EN 1993-1-1 §6.3.2.2, courbe d, appuis à fourche) : η_LT = σ/(χ_LT·σ_adm).",
         "Main courante murale : la main courante est l'élément principal, poutre sur les consoles (portée l'entraxe le plus grand) ; chaque "
         "console est une console de longueur e scellée dans le mur, sous R_v = q_v × s_trib (flexion, cas 2) et R_h = q_h × s_trib (traction "
         "axiale qui tire la console hors du mur, cas 1) ; sa platine et ses chevilles sont vérifiées sous l'enveloppe des deux cas ; une "
         "console d'angle, dans ses deux orientations.",
         "Sans montant (les deux bouts ancrés dans un mur et une seule travée) : la main courante porte de mur à mur sur toute la longueur, "
         "ses réactions à chaque mur (H du q_h, V du q_v) sont données à justifier avec l'ancrage.",
         "Cas de charge : les quatre charges agissent séparément (cas 1 à 4) ; l'option « cumul » fait agir q_h et q_v ensemble (la fixation "
         "garde aussi q_h seule : q_v, qui comprime la platine, soulage les ancrages). Q_r ne charge que le remplissage.",
     ]},
    {"titre": "Vérification à l'ELS",
     "paragraphes": [
         f"Charges de service sans coefficient ; contraintes admissibles dérivées de la nuance et de l'épaisseur de chaque pièce "
         f"({reference_fy()}) : σ_adm = f_y/{GAMMA_ADM:g} ({exemple_els()} N/mm²). σ = M/W_el + N/A ≤ σ_adm, "
         f"τ = V/A_v ≤ τ_adm, contrainte équivalente σ_eq = √(σ² + 3τ²) ≤ σ_adm, flèche ≤ {FLECHE_DEFAUT}. "
         "A_v du catalogue (EN 1993-1-1 §6.2.6), aire entière pour un plat ou un rond. Soudure : vérification à l'ELS (k = 100 kg/(mm·cm)) ; "
         "chevilles et boulons : résistance de calcul / γ_F = 1,5.".replace("f_y/1.5", "f_y/1,5"),
     ]},
    {"titre": "Eurocode (ELU)",
     "paragraphes": [
         f"Charges × γ_Q = {_g(GAMMA_Q)} ; σ_Ed ≤ f_y/γ_M0 (élastique, W_el), τ_Ed ≤ f_y/(√3·γ_M0), flèche sous charges de service. "
         "Soudure : EN 1993-1-8 §4.5.3.2 (directionnelle, γ_M2 = 1,25) ; boulons : Tab. 3.4 ; chevilles : valeurs de calcul de l'ETA, "
         "interaction (β_N)^1,5 + (β_V)^1,5 ≤ 1 (EN 1992-4 §7.2.3).",
     ]},
    {"titre": "Ancrage",
     "paragraphes": [
         "Deux rangées de n ancrages à ±e_x/2 : z = e_x/2 + h_p/2, Z = (M − N·h_p/2)/z (sous traction N_t : enveloppe avec "
         "M/e_x + N_t/2), F_v = V/(2n), F_t = Z/n_t plus, sous N_t, le levier F_Q (cheville : 100 kN/mm) ; sous M, "
         "il est jugé à part ; n_t : les ancrages au droit du montant, sinon les plus proches (trois : parts selon k_0 et k_1). "
         "Platine en console du nu du montant à la rangée tendue : "
         "m = e_x/2 − h_p/2 − 0,8·a·√2, b_eff = min(l_p ; Σ min(2πm ; 4m + 1,25e)), σ_p = 6·Z·m/(b_eff·t_p²) ; ses ailes, si "
         "l'ancrage est plus loin du nu latéral : torsion sous M/2, flexion sous N_t/2, σ_ailes = √((3·N_t·m_y)² + 3·M²)/(b_p·t_p²). "
         "Soudure : C6 (tube), C3 (plat) ou C8 (section libre, plat d'angle). "
         "Le pire montant (ou console) gouverne ; pinces ≥ 1,2·d₀ (EN 1993-1-8 Tab. 3.3), trous hors du cordon.",
     ]},
    {"titre": "Ancrage latéral",
     "paragraphes": [
         "Platine verticale en applique sur le nez de dalle, le montant (une console de H + d_h) soudé le long d'elle par deux "
         "cordons longitudinaux (cas C8). Au centre de la platine, y_P = H + d_h + b_p/2 et M = P·y_P + N_v·(t_p + h/2) : P arrache "
         "la platine, N_v = q_v·s_trib la cisaille, dans l'axe du montant. Deux rangées horizontales de n ancrages à ±e_x/2, la haute "
         "tendue : z = e_x, Z = M/z + P/2, F_t = Z/2 (les deux colonnes voisines du montant) plus le levier F_Q, F_v = V/(2n) ; un montant d'angle ajoute "
         "la torsion M_z·r/Σr² à F_v et P₂·(t_p + h/2)/(2·e_y) à F_t. Platine en console du nu du montant à la colonne d'ancrages : "
         "m = e_y/2 − b/2 − 0,8·a·√2, b_eff = min(b_p ; 2·min(2πm ; 4m + 1,25e)), σ_p = 6·(2·F_t)·m/(b_eff·t_p²), sans F_Q ; épaisseur requise.",
     ]},
    {"titre": "Hors périmètre",
     "paragraphes": [
         "Béton sous la platine et ruines du béton d'ancrage (à vérifier par ailleurs : pied de poteau), scellement, plat existant sous une soudure "
         "et ses ancrages, lisse basse (non calculée), panneaux (fournisseur), "
         "chocs, fatigue, flambement et déversement du montant, aluminium et inoxydable, garde-corps de véhicules (EN 1991-1-1 annexe B), "
         "exigences géométriques (hauteur, ouvertures) et vent sur un remplissage plein.",
     ]},
]


def sections(mode: str, fixation: str = "platine", sans_montant: bool = False, nuance: str = "S235", fleche: str = "") -> List[Dict]:
    """Les sections de méthode d'un cas : la vérification choisie (ELS ou Eurocode), et l'ancrage qui
    correspond à la fixation — « Ancrage » (platine sur la dalle, montant soudé sur un plat, consoles au
    mur), « Ancrage latéral » (platine en nez de dalle), aucun sans montant ou pour un montant scellé.
    La référence des f_y de la vérification à l'ELS est celle de ``nuance`` (``reference_fy``) ; ``fleche`` (lot DH, étape 4,
    P9 — K6.2) : la limite de flèche SAISIE, écrite par la note (sans : celle du défaut, ``FLECHE_DEFAUT``)."""
    els = mode == "els"
    out = []
    for s in SECTIONS:
        t = s["titre"]
        if (t.startswith("Eurocode") and els) or (t.startswith("Vérification à l'ELS") and not els):
            continue
        if t == "Ancrage" and (sans_montant or fixation not in ("platine", "soudee")):
            continue
        if t == "Ancrage latéral" and (sans_montant or fixation != "laterale"):
            continue
        if t.startswith("Vérification à l'ELS"):
            # la référence ET l'exemple chiffré suivent la nuance du garde-corps (lot B : S460 N/NL → 306,7 N/mm²)
            s = dict(s, paragraphes=[p.replace(reference_fy(), reference_fy(nuance)).replace(exemple_els(), exemple_els(nuance))
                                     .replace(FLECHE_DEFAUT, fleche or FLECHE_DEFAUT) for p in s["paragraphes"]])
        out.append(s)
    return out

REFERENCES = [
    "EN 1991-1-1 §2.2, §6.4, Tab. 6.12 ; NBN EN 1991-1-1 ANB",
    "NBN B 03-004 : garde-corps de bâtiments (q_k,h, Q_k,h1, Q_k,h2)",
    "EN 1993-1-1 §6.2, §6.2.6 ; EN 1993-1-8 Tab. 3.4, §4.5.3, §6.2.4, §6.2.6.5, Tab. 6.6 ; EN 1992-4 §7.2.2, §7.2.3",
    "Pratique du bureau : σ_adm = f_y/1,5, τ_adm = σ_adm/√3, σ_eq ≤ σ_adm en service ; k = 100 kg/(mm·cm) ; tables des poutres continues",
]
