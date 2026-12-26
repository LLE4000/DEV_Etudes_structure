# -*- coding: utf-8 -*-
"""Textes de MÉTHODE du module « Charges sur plancher » — source unique de
l'onglet Méthode de l'écran et de la page 2 de la note (R2). Chaque
section dit ce que le moteur fait, avec la décision du bureau qu'elle
applique (P-n de l'étude) et la référence normative. Aucun nombre n'y
est pris de mémoire : les valeurs citées sont celles du code (défauts de
``parametres.Parametres``) ou des formules transcrites.
"""
import re
from typing import Dict, List, Tuple

from acier import formats as FMT
from bois.poutre import donnees as BD

from . import ecriture as EC
from . import resistances as RS
from .parametres import DEFAUT, Parametres

_DECIMALE = re.compile(r"(= ?-?\d+)\.(\d+)")
_POURCENT = re.compile(r"(\d)%")


def a_la_francaise(s) -> str:
    """Un texte du moteur écrit à la française : « y = 3.74 m » → « y = 3,74 m », « 70% » → « 70 % » (les références
    « E1.P2 » ne sont pas touchées). La SOURCE UNIQUE de l'écran du site, de sa vue « Détail » et de la note PDF
    (audit du 28/11/2026, F12 et PL-E14 : la note gardait « y = 3.74 m », « γQ = 1.5 », « 100% »)."""
    return _POURCENT.sub("\\1\u00a0%", _DECIMALE.sub(r"\1,\2", str(s)))


def nom_ligne(v: Dict) -> str:
    """L'objet d'une vérification, écrit à la française, et son critère quand le moteur le nomme (``repartiteurs_bois`` :
    « F1 · Poutre bois · écrasement ») — les mêmes mots à l'écran et dans la note."""
    return a_la_francaise(v["objet"]) + (f" · {v['critere']}" if v.get("critere") else "")


# ce qui s'écrit à la place du taux d'une ligne qui n'en a pas, selon son statut : les mêmes mots à l'écran et dans la note
SANS_TAUX = {"nok": "répartiteur exigé", "non_verifie": "non vérifié", "info": "information"}


def phrase_torsion(v: Dict) -> str:
    """La ligne « torsion » d'un hourdis posé, avec les nombres qui la refont (``verification._torsion_posee``)."""
    ou = f"appui {v['cote']}" if "x" not in v else f"{'après' if v['apres'] else 'avant'} la charge en x = {FMT.F(v['x'], 2)} m"
    return (f"torsion de {v['objet']}, {ou} : T_Ed = {FMT.F(v['T_Ed'], 2)} kN·m, soit V_ET = {FMT.F(v['V_ET'], 2)} kN ajoutés à V_Ed = "
            f"{FMT.F(v['E'] - v['V_ET'], 2)} kN")


def libelles_efforts(typ: str, nature: str) -> Tuple[str, str, str, str]:
    """Les noms des efforts et des résistances selon ce qui est comparé (audit du 28/11/2026, F12) : un hourdis à
    résistances de CALCUL compare M_Ed, V_Ed à M_Rd, V_Rd ; un hourdis en valeurs admissibles et une dalle (méthode de
    l'application, service) comparent M, V à M_adm, V_adm."""
    if typ == "hourdis" and nature == "Rd":
        return "M_Ed", "M_Rd", "V_Ed", "V_Rd"
    return "M", "M_adm", "V", "V_adm"


def _combinaisons(p: Parametres) -> str:
    """La règle des combinaisons, avec les γG et γQ de ``p``."""
    # (lot DH, K4.2 : γG et γQ écrits à la virgule au moment où la phrase se compose — « 1.35 » s'imprimait tel quel
    #  en page 2 de la note ; la phrase est retouchée UNE fois, et sa référence interne en sort, sans changer le
    #  sens : la décision du bureau qui fixe ces deux valeurs est écrite dans docs/plancher/CHARGES_PLANCHER.md)
    return ("Quand la résistance est une valeur de CALCUL (M_Rd, V_Rd d'un catalogue, EN 1992-1-1 pour les effets "
            f"locaux, EN 1993 pour une filière ou un plateau) : M_Ed = γ_G·M_G + γ_Q·M_Q ≤ M_Rd, avec γ_G = {FMT.nb(p.gamma_G)} "
            f"et γ_Q = {FMT.nb(p.gamma_Q)}. Quand elle est une valeur "
            "ADMISSIBLE de service (catalogue en service, méthode aux contraintes admissibles α_b, μ, τ_adm,I "
            "pour les dalles) : coefficients 1 sur G et Q.")


SECTIONS: List[Dict] = [
    {"titre": "Charges et combinaisons",
     "paragraphes": [
         "Les charges sont saisies en valeurs de service : charge par appui d'un engin, relue sur le tableau de "
         "stabilité du constructeur pour l'opération prévue, avec son coefficient dynamique φ par appui "
         "(EN 1991-1-1 §6.3.2.3 pour les roues) ; charge d'un étançon ; charge linéaire d'une file d'étais ; "
         "charge surfacique d'un stock ; charges déjà présentes sur le plancher (EN 1991-1-6 §4.11).",
         "Les efforts sollicitants comptent les poids propres. G = poids propres de l'élément, de la couche de "
         "compression et des répartiteurs (la masse de leur fiche, sur les éléments qu'ils touchent) ; Q = charges "
         "présentes et charges concentrées multipliées par φ.",
         _combinaisons(DEFAUT),
     ]},
    {"titre": "Répartiteurs : plateaux et filières",
     "paragraphes": [
         "Plateau : la charge se diffuse sur l'aire efficace (a + 2c)·(b + 2c), avec la bande plastique "
         "c\u00a0=\u00a0t·√(f/(3·p_Ed)) de chaque côté de la semelle (EN 1993-1-8 §6.2.5), p_Ed = γ_Q·P / aire, itérée "
         "jusqu'à cohérence et plafonnée par le bord du plateau, et pour un bois massif (C24, azobé) par son épaisseur, "
         "c ≤ t dans les deux sens (il ne porte presque pas en travers du fil) ; une plaque déclarée rigide par son fournisseur "
         "compte entière, sa pression de service est comparée à la valeur publiée ; sans cette valeur, elle n'est pas "
         "vérifiée.",
         "Filière en travers des éléments : poutre d'Euler libre sur un ressort par élément croisé, de raideur "
         "k\u00a0=\u00a03·E·I·L/(a²·(L − a)²) à l'abscisse de la charge (flèche d'un élément sur deux appuis sous une charge "
         "ponctuelle) ; les réactions des ressorts sont les charges des éléments, posées sous la charge même quand elle est à côté "
         "de l'axe du profilé (sur la partie de sa semelle symétrique autour d'elle) ; la filière est vérifiée en "
         "flexion à l'ELU, γ_Q·M_max ≤ W_el·f_y/γ_M0 ; un ressort qui tire (élément soulevé) est signalé, le "
         "modèle linéaire n'étant plus exact. Filière dans le sens porteur : elle ne répartit pas la flexion du "
         "plancher, chaque charge garde son abscisse ; elle n'étale que l'effet local, sur a + 2c, c étant la "
         "console que porte le profilé (p·c²/2 ≤ W_el·f_y/γ_M0, p = γ_Q·P/(a + 2c)).",
         f"En bois (C24, azobé), à l'ELU aussi : écrasement sous la semelle, γ_Q·P/(b·l_ef) ≤ k_c,90·f_c,90,d, avec l_ef = a + "
         f"{EC.dimension((2, BD.MAJORATION_APPUI), 'mm')} au plus et k_c,90 = {FMT.nb(BD.K_C90_CONTINU[BD.MASSIF])} pour un résineux, 1 pour l'azobé "
         f"(EN 1995-1-1 §6.1.5) ; cisaillement d'une filière, {FMT.nb(BD.COEF_TAU_RECTANGLE)}·γ_Q·V/({FMT.nb(BD.K_CR)}·b·h) ≤ f_v,d, V lu à h du "
         "bord de la semelle (§6.1.7). f_c,90,k et f_v,k de l'EN 338, réduits comme f l'est de f_m,k. Un autre bois (« Autre », OSB) n'a pas "
         "ces résistances : écrasement, cisaillement d'une filière et étalement d'un plateau en travers du fil non vérifiés, le cas est « à "
         "vérifier ».",
     ]},
    {"titre": "Hourdis",
     "paragraphes": [
         "Chaque élément reçoit la part de l'empreinte qui le recouvre (règle du levier). La flexion se partage "
         "avec les voisins selon la figure C.1 de l'EN 1168 seulement si le bureau a transcrit les parts et si "
         "les joints sont clavetés ou le plancher chapé ; sinon l'élément chargé porte tout. Ces parts ne "
         "s'appliquent qu'aux charges posées sans filière en travers : une filière a déjà partagé la charge.",
         f"Effort tranchant : {FMT.F(DEFAUT.part_tranchant_element * 100, 0)}\u00a0% de la réaction d'appui de chaque charge "
         "concentrée reste sur l'élément chargé, sans partage par les joints ; une part plus petite, si le "
         "bureau la retient, ne quitte l'élément chargé que vers des voisins qui reçoivent une part de l'annexe C — "
         "sans eux, la réaction reste entière. L'annexe C répartit la "
         "flexion à mi-portée, où les joints ont toute la portée pour transmettre ; près de l'appui, le joint "
         "n'a que quelques dizaines de centimètres et l'annexe ne dit rien de l'effort tranchant : garder tout "
         "sur l'élément chargé est prudent.",
         "M est cherché aux abscisses des charges et là où l'effort tranchant s'annule — son maximum "
         "tombe entre la charge et la mi-portée ; V aux deux appuis. La V_Rd du catalogue vaut en zone non "
         "fissurée (EN 1992-1-1 §6.2.2, EN 1168 §4.3.3.2.2) : sous une charge concentrée où M_Ed dépasse M_cr "
         f"(sans M_cr : {FMT.nb(RS.PART_M_FISSURE)}·M_Rd) et V_Ed {FMT.nb(RS.PART_V_FISSURE)}·V_Rd, le tranchant est "
         "« non vérifié », à demander au fabricant. Hourdis posés (joints non remplis) : une charge hors de l'axe de "
         "l'élément le tord, et V_ET = T_Ed·Σb_w/(2·b_w·(b − b_w)) s'ajoute à V_Ed (EN 1168 §4.3.3.2.2 ; b_w : l'âme "
         "extrême, Σb_w : la somme des âmes, b : la largeur, à l'axe neutre), aux appuis comme en zone fissurée ; sans ces "
         "cotes, la torsion est « non vérifiée ». Clavetés ou chapés, les joints la reprennent : elle n'est pas calculée. Les résistances sont celles "
         "du catalogue, dans leur nature (calcul ou service) ; les valeurs « avec couche de compression » "
         "ne sont admises que si la chape est collaborante et a atteint la classe et l'épaisseur exigées par le "
         "fabricant — M et V séparément, une valeur non publiée restant nue —, sinon la chape ne compte "
         "que comme poids. La pression sur la membrure supérieure, diffusée à "
         "45° dans la chape (Σ P sur l'aire commune quand des aires se recouvrent), est comparée à la pression locale "
         "admissible du fabricant ; sans cette donnée, un "
         "répartiteur efficace est exigé : une filière, une tôle qui travaille entière, un bois massif qui étale de toute son "
         "épaisseur. L'effort transmis par un joint longitudinal est vérifié quand "
         "sa résistance est transcrite de l'EN 1168. Le moment de fissuration, s'il est renseigné, donne "
         "une ligne d'information en service.",
     ]},
    {"titre": "Dalle coulée en place et prédalle",
     "paragraphes": [
         "Largeurs efficaces du Heft 240 : t_y = b + 2·h_1 + h ≤ 0,8·l ; en tranchant b_v = t_y + 0,5·a ; en "
         # (une égalité entre deux symboles se tient d'un trait : espaces insécables — « b_m = » ne finit pas une ligne)
         "flexion b_m\u00a0=\u00a0t_y tant que le coefficient k n'est pas transcrit (très conservatif sous charge "
         "concentrée), b_m\u00a0=\u00a0t_y + k·x·(1 − x/l) ensuite ; sans armature transversale ≥ 20 % de la principale "
         "(EN 1992-1-1 §9.3.1.1), pas de largeur au-delà de t_y. Les charges voisines se superposent en "
         "créneaux et le maximum est pris sur la largeur.",
         "Résistances par mètre : les formules du béton armé aux contraintes admissibles, inversées, "
         "M_adm\u00a0=\u00a0min(α_b·μ·b·d² ; A_s·f_yd·0,9·d), f_yd = f_yk/γ_s, et V_adm\u00a0=\u00a0τ_adm,I·0,75·b·h, sur la classe de béton saisie ou sur "
         "la classe arrondie vers le bas que f_ck(t) autorise ; flexion et tranchant par mètre en charges de "
         "service, coefficients 1. Effets locaux à l'ELU avec γ_Q sur la charge : pression localisée "
         "EN 1992-1-1 §6.7 (6.63), poinçonnement §6.4 sur le contour u_1 à 2d avec v_Rd,c (6.47) et v_min ; des semelles à "
         "moins de 4d l'une de l'autre se jugent aussi ensemble, Σ P sur le contour de leur enveloppe (§6.4.2(1)), une file "
         "d'étais et une filière sur leur emprise.",
         "Prédalle : largeur efficace plafonnée à la prédalle quand les joints ne sont pas armés ou qu'une charge "
         "est à cheval sur un joint ; étais en place = portée réduite avec avertissement, le report sur "
         "l'étage inférieur n'étant pas modélisé ; avant durcissement de la chape, pas de calcul : voir les tables "
         "d'étaiement du fabricant.",
     ]},
    {"titre": "Ce que le calcul ne couvre pas",
     "paragraphes": [
         "Deux appuis seulement, sans continuité ni porte-à-faux ; filières à 0° ou 90° ; éléments supposés "
         "indépendants sous une filière (conservatif pour le plus chargé) ; tranchant et déversement d'une filière "
         "en acier ; pas de chaîne d'étaiement entre "
         "étages ; poinçonnement au sens de l'EN 1992-1-1 réservé aux dalles et prédalles — pour un hourdis, "
         "la membrure se juge sur la donnée du fabricant. Un résultat « non vérifié » n'est jamais masqué : la "
         "ligne dit quel paramètre manque.",
     ]},
]

def sections(p: Parametres) -> List[Dict]:
    """Les sections de la méthode d'UN cas : les mêmes que ``SECTIONS``, la règle des combinaisons écrite avec SES γG et γQ (second
    audit, 24/12/2026, CROI-12 : la note d'un cas à 1,2 et 1,3 les écrivait en hypothèse, puis « avec γG = 1,35 et γQ = 1,5 »)."""
    regle = _combinaisons(DEFAUT)
    return [dict(s, paragraphes=[_combinaisons(p) if t == regle else t for t in s["paragraphes"]]) for s in SECTIONS]


A_TRANSCRIRE = [
    "le coefficient k de la largeur efficace en flexion (Heft 240) ;",
    "les parts de la figure C.1 de l'EN 1168 pour chaque type de hourdis ;",
    "la résistance du joint longitudinal (EN 1168) ;",
    "α_cc et le coefficient de v_Rd,max de l'ANB belge ;",
    "pour les hourdis, ce que le catalogue Ergon 2018 ne publie pas (V_Rd,c avec couche collaborante, M_cr, "
    "pression locale admissible) et les catalogues des autres fabricants.",
]

REFERENCES = [
    "EN 1168 (annexe C, joints)", "Heft 240 du DAfStb (largeurs efficaces)", "EN 1993-1-8 §6.2.5 (bande plastique)",
    "EN 1992-1-1 §6.4, §6.7, §9.3.1.1", "EN 1991-1-6 §4.11", "EN 1991-1-1 §6.3.2.3",
    "béton armé aux contraintes admissibles (α_b, μ, τ_adm,I)",
]


def phrase_a_transcrire() -> str:
    return "Reste à transcrire avant un usage en production : " + " ".join(A_TRANSCRIRE)
