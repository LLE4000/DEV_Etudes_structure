# -*- coding: utf-8 -*-
"""La note de calcul A3 PAYSAGE du choix de profilé — la PAGE d'une barre (une responsabilité : composer la page d'une
barre au gabarit A3 des notes acier, ``acier/note_a3``).

Le choix de profilé est un CLIENT du gabarit partagé (décisions du propriétaire du 10/12/2026 et du 12/12/2026, pour
toutes les notes du module acier). Depuis le résultat du moteur tel que l'écran le montre (``profil.vue`` : la méthode
imprimée) et le DÉVELOPPEMENT qu'écrit son côté moteur (``acier/barre/developpement.py``), ce module compose la
``Page`` du gabarit ; il CHOISIT, COMPOSE et FORMATE — il ne calcule rien :

- le BANDEAU : l'état de la barre (les mots de l'écran : ``profil_resultat.mot_niveau``), η max par la règle de l'écran
  du site (une décimale ; aucun sans les taux), la vérification dimensionnante (``dimensionnante`` : celle qui porte ce
  taux), les méthodes imprimées ;
- la colonne grise : la barre chargée et la section cotée de l'écran (``note_profil_vues``), les DONNÉES en tableau
  (02/01/2027 : deux lignes du bandeau avant), puis les hypothèses courtes — celles que le moteur écrit, sans ce que les
  limites, les chapitres ou le bandeau disent déjà ;
- les chapitres, dans l'ordre où on les lit (02/01/2027) : les charges, une ligne par cas ; ce qu'elles donnent (le
  moment, l'effort tranchant, la flèche de service : ``chapitre_max``) — ou les efforts imposés ; les limites
  (``developpement.limites``) ; la vérification qui DÉCIDE, en grand, puis le tableau de toutes ; le détail de chaque
  méthode imprimée (groupes « Méthode ELS », « Eurocode 3 »), puis de l'âme (EN 1993-1-5), ses lieux et leur décision en
  tête ; deux vérifications au même calcul n'ont qu'un chapitre (``composer.reunir`` : « Appuis A et B ») ; celle que le
  moteur montre pour information (bloquée, non couverte, hors domaine) porte le mot de l'écran à la place de OK / NON OK ;
- la ligne de la flèche (14/12/2026 : ``fleche``) : le nom de la combinaison d'un tenant (``tenant``), comme l'abscisse
  (« x = 3,00 m »), son « L/… » et sa base (15/12/2026 : « L/383, L = 2 × 2,00 m ») ; la CONCLUSION : le verdict et TOUTES
  les réserves ouvertes — chaque alerte du moteur, chaque paramètre à confirmer, la méthode non imprimée quand elle est
  plus défavorable (``acier/note_a3/conclusion.py``) ;
- le pied : les références, les notations.

Sans les taux (``infos["sans_taux"]``) : aucun pourcentage (``sans_taux.masquer``)."""
import re
from types import SimpleNamespace
from typing import Dict, List, Optional

from acier.barre import ame as AM
from acier.barre import ec3_ame as EA
from acier.barre import combinaisons as CO_
from acier.barre import dispositions as DI
from acier.barre import developpement as DV
from acier.barre import developpement_efforts as DE
from acier.barre import developpement_grandeurs as DG
from acier.barre import moteur as MO
from acier.barre import parametres as PA
from acier.barre import resultat as RE
from acier.barre import statique as ST
from acier import ecriture as EC
from acier.formats import F
from acier.note_a3 import cartouche as CAR
from acier.note_a3 import composer as CO
from acier.note_a3 import developpement as D
from acier.note_a3 import sans_taux as SX
from acier.note_a3.conclusion import Conclusion, dessin as dessin_conclusion
from acier.note_a3.developpement import Texte, fmt
from acier.note_a3.page import Bloc, Groupe, Ligne, Page, Tableau
from acier.note_a3.taux import pct_vu
from acier.profiles.designation import ecrite

from . import commun as C
from . import note_profil_vues as VU
from . import profil as P
from . import profil_mots as M
from . import profil_resultat as R

TITRE = "Barre en acier"
COULEURS = {"r": "ko", "v": "att", "n": "att", "f": "att", "p": "ok"}
COURT = {"historique": M.METHODES_COURT["historique"], "ec3": M.METHODES_COURT["ec3"], DV.AME: "Âme"}
CLE_CHARGES, TITRE_CHARGES, REF_CHARGES = "charges", "Charges", "valeurs caractéristiques"
CLE_EFFORTS, TITRE_EFFORTS, REF_EFFORTS = "efforts", "Efforts imposés", "N > 0 : compression"
CLE_LIEUX, TITRE_LIEUX, REF_LIEUX = "lieux", "Lieux sous force concentrée", "décision par lieu"
TITRE_AVANT_APRES = "Sans et avec le raidisseur proposé"
REFERENCES = ("Références : NBN B 51-001 et NBN B 51-002 (méthode ELS, classeurs du bureau) · NBN EN 1993-1-1 ANB:2018 · "
              "NBN EN 1993-1-5 (âme et raidisseurs) · NBN EN 1990 ANB:2021 (combinaisons, classe CC2) · EN 10365 (profilés).")
NOTATIONS = ("Notations : x : abscisse depuis le bout gauche de la barre ; Ed, Rd : sollicitation et résistance ; Σ : somme d'une "
             "interaction, comparée à sa limite ; un indice s'écrit en ligne (fy, γM0, Nb,z,Rd, λ̄LT) ; (§ n) : la valeur reprise du "
             "chapitre n ; doc p. n : la page de la documentation des classeurs.")


def notation(t: str) -> str:
    return DV.notation(t)


# ------------------------------------------------------------------ l'état de la barre
def niveau(rv: Dict, sans: bool = False) -> str:
    """Le niveau de la barre (``profil._niveau``, la règle de l'écran et de la note). SANS les taux, la bande « f » (95 à
    100 %, « Conforme, attention ») se dit et se colore « Conforme » : la bande EST un taux (Traitement de l'étape 4,
    22/12/2026 — la garde des notes sans les taux a lu « CONFORME, ATTENTION » dans les notes des réserves R9)."""
    niv = P._niveau(rv)
    return "p" if sans and niv == "f" else niv


def mot_etat(rv: Dict, sans: bool = False) -> str:
    return R.mot_niveau(niveau(rv, sans))


def dimensionnante(rv: Dict):
    """(la clé de la méthode, la vérification) qui porte le taux de la barre (``profil_resultat.pire``) ; (None, None). (02/01/2027)
    La note nomme celle dont elle écrit le taux : elle écrivait « 85,2 % — flexion composée » d'une flexion composée à 84,1 %. Le
    contrôle hérité du classeur reste derrière une autre vérification (``tete``, la ligne que l'écran marque) au même taux écrit."""
    k, x = R.pire(rv)
    if x is None:
        return None, None
    t = R.tete(k, x)
    return k, (t if t is not None and k != M.AME and t["taux"] is not None and pct_vu(t["taux"], False) == pct_vu(x["taux_max"], False)
               else R.gouvernante(x))


def taux_barre(rv: Dict) -> Optional[str]:
    """η max de la barre, écrit par la règle de l'écran du site (une décimale) ; None sans taux."""
    k, v = dimensionnante(rv)
    t = R.taux_barre(rv)
    if t is None:
        return None
    return pct_vu(t, (v or {}).get("statut") == RE.OK)


def nom_dimensionnant(rv: Dict) -> str:
    """« Méthode ELS · déversement · G + Q »."""
    k, v = dimensionnante(rv)
    return "" if v is None else " · ".join(t for t in (M.nom_methode(k, v), M.minuscule(titre(v)), v.get("combinaison") or "") if t)


def tenant(combinaison: str) -> str:
    """(14/12/2026) Le nom d'une combinaison que le moteur nomme, écrit d'un tenant : ses espaces deviennent insécables
    (``commun.NBSP``), il ne se coupe plus en fin de ligne (la console comprimée K1 finissait son récapitulatif sur
    « … · flexion composée · G + », « Q » seul dessous). Présentation seulement : le nom du moteur ne change pas, ni sa
    largeur ; le kit ne le replie à ses espaces que s'il est à lui seul plus large que sa ligne."""
    return combinaison.replace(" ", C.NBSP)


# ------------------------------------------------------------------ le bandeau
def _modele(el: Dict) -> str:
    """« Deux appuis, L = 6,00 m » ; « Continue, L1 = 5,00 · L2 = 4,00 m » ; les portées et les débords SAISIS, par
    l'écriture des longueurs du module (``profil_mots.m`` : « L = 6,125 m, débord droite 0,125 m », jamais « 6,13 » ni
    « 0,13 »)."""
    ts = el["travees"]
    portees = f"L = {M.m(ts[0])} m" if len(ts) == 1 else " · ".join(f"L{i + 1} = {M.m(L)}" for i, L in enumerate(ts)) + " m"
    deb = list(el.get("debords") or ()) + [0.0, 0.0]
    debords = [f"débord {cote} {M.m(x)} m" for cote, x in zip(("gauche", "droite"), deb[:2]) if x]
    return ", ".join([M.NOM_MODELE[el["modele"]] + " " + portees] + debords)


def _maintiens(el: Dict) -> str:
    genres: Dict[str, List[str]] = {}
    for mt in el.get("maintiens") or []:
        genres.setdefault(mt["genre"], []).append(M.m(mt["x"]))
    return " ; ".join(f"{M.NOM_GENRE[g].lower()} à x = {' · '.join(xs)} m" for g, xs in genres.items()) or "aucun entre les appuis"


def _longueurs(r: Dict) -> str:
    """« Ly = 1 × 6,00 m (portée) · Lz = 1 × 3,00 m (tronçon) » : les longueurs de flambement et leur origine."""
    Ls = r["longueurs"]
    orig = {"portee": "portée", "troncon": "tronçon le plus long", "console": "console, 2,1 × L", "debord": "barre et débord",
            "saisie": "saisie"}
    return " · ".join(f"L{a} = {C.saisie(Ls[a]['u'], 0, 3)} × {M.m(Ls[a]['L'])} m ({orig.get(Ls[a].get('origine'), 'saisie')})"
                      for a in ("y", "z"))


def donnees(R_: DV.Resultat) -> List[tuple]:
    """Les données de la barre, en tableau sous le dessin (02/01/2027 ; avant, deux lignes serrées dans le bandeau) : le profilé, son
    acier, le modèle, les appuis, les maintiens, le niveau des charges et les longueurs de flambement (efforts imposés : les
    longueurs seules), puis les grandeurs de la section que les formules reprennent, chacune telle qu'elles l'écrivent."""
    el, rv = R_.el, R_.r
    out = [("Profilé", f"{ecrite(rv['profil'])}, {F(rv['masse'], 1)} kg/m"), ("Acier", el["nuance"])]
    if el["mode"] == "chargee":
        ap = el.get("appuis") or {}
        saisis = [f"{s_} = {C.saisie(ap[s_], 0, 3)} mm" for s_ in ("ss", "c") if ap.get("mode") != "ame" and ap.get(s_) is not None]
        out += [("Barre", _modele(el)), ("Appuis", ", ".join(["par l'âme" if ap.get("mode") == "ame" else "barre posée"] + saisis)),
                ("Maintiens", _maintiens(el)), ("Charges", f"sur la {M.NOM_NIVEAU.get(el.get('niveau'), 'semelle haute')}")]
    out.append(("Flambement", _longueurs(rv)))
    s = MO.section_de(el)
    lus = {t["valeur"] for c in R_.checks for f in c.blocs for t in f["termes"]}
    section = ((sym, s[k] / 10 ** p, u) for k, sym, p, u in GRANDEURS if s.get(k) and s[k] / 10 ** p in lus)
    return out + [("Section", " · ".join(f"{sym} = {fmt(v)} {u}" for sym, v, u in section))]


# (la clé du catalogue, son symbole, la puissance de dix de son unité dans les formules, cette unité)
GRANDEURS = (("A", "A", 0, "mm²"), ("z_g", "zg", 0, "mm"), ("Iy", "Iy", 4, "cm⁴"), ("Iz", "Iz", 4, "cm⁴"), ("iy", "iy", 0, "mm"), ("iy", "iy", 1, "cm"),
             ("iz", "iz", 0, "mm"), ("iz", "iz", 1, "cm"), ("Wel_y", "Wel,y", 3, "cm³"), ("Wel_z", "Wel,z", 3, "cm³"), ("Wpl_y", "Wpl,y", 3, "cm³"),
             ("Wpl_z", "Wpl,z", 3, "cm³"), ("Avz", "Av,z", 0, "mm²"), ("Avy", "Av,y", 0, "mm²"), ("It", "It", 4, "cm⁴"), ("Iw", "Iω", 6, "cm⁶"))


def bandeau(el: Dict, rv: Dict, doc: Dict, sans: bool):
    """Le bandeau de la page 1 (le contrat de ``page.Page.bandeau`` : ``(d) → y``)."""
    methodes = " · ".join(M.METHODES[k] if k == "historique" else f"{M.METHODES[k]} ({rv['methodes'][k]['norme']})"
                          for k in rv["methodes"])
    return CAR.bandeau(doc, f"{TITRE} — {el.get('nom') or P.NOM_DEFAUT} · {ecrite(rv['profil'])}", mot_etat(rv, sans).upper(),
                       COULEURS.get(niveau(rv, sans), "att"), "" if sans else taux_barre(rv), nom_dimensionnant(rv), methodes)


# ------------------------------------------------------------------ les hypothèses
# les hypothèses du moteur que la note dit AILLEURS : le poids propre (le chapitre des charges), γ et fy (les limites ;
# leur source reste : « fy selon l'épaisseur »), σadm (les limites) ; (NA4 7/7) les γ des combinaisons (chaque
# vérification nomme la sienne, « 1,35·G + 1,5·Q »), l'appui posé et ce qui en est saisi (le bandeau ; ce qui manque :
# le chapitre bloqué et la conclusion)
DITES_AILLEURS = (MO.MOT_POIDS_PROPRE, MO.MOT_POIDS_PROPRE_IMPOSES, DI.MOT_BLOC)       # (« Q d'un bloc » : une fois, ``tri``)
APPUI_SAISI = "Barre posée sur ses appuis : longueur d'appui "
A_VERIFIER = "(À VÉRIFIER)"


def _ailleurs(h: str) -> bool:
    return (h in DITES_AILLEURS or h.startswith(("σ_adm = f_y", "Efforts de calcul (ELU) ; γ_M0", "Acier ", "γ_G,sup = ",
                                                 APPUI_SAISI)))


# (NA4 7/7) un point du MODULE, du côté sûr, que le moteur marque « À VÉRIFIER » (``combinaisons``, le texte de l'EN 1990
# non relu) : une hypothèse écrite comme telle, pas une réserve du cas
SOURCES_MOTEUR, SOURCES_NOTE = ("γ_G,sup ou γ_G,inf par source permanente (À VÉRIFIER)",
                                "γ_G,sup ou γ_G,inf par cas permanent, chacun une source (côté sûr)")
# les mots du code et les renvois internes que la note n'imprime pas (NA4 7/7) : « (lot 8) », « (décision n° 12) »,
# « ; décision n° 11 », « — sans objet » (une condition satisfaite s'écrit sans ce mot). Le moins d'un nombre « − » est
# posé À LA SOURCE (acier/barre/resultat.fr, par acier.ecriture.signe ; lot DH, étape 4, P11) : la note ne le repose plus
_LOT = re.compile(r"\s*\(lot \d+\)")
_DECISION = re.compile(r"\s*\(décision n° \d+\)|\s*;\s*décision n° \d+")
_SANS_OBJET = re.compile(r"\s*[—–-]\s*sans objet")
# un article cité sans sa norme (« (§ 8) ») se lirait comme un renvoi à un chapitre de la note : sa norme devant
_ARTICLE = re.compile(r"(?<![\d)] )§ ?(?=\d)")
NORMES = {"ec3": "EN 1993-1-1", DV.AME: "EN 1993-1-5"}


def propre(h: str, norme: str = "") -> str:
    """Une hypothèse ou un message du moteur tel que la note l'imprime : sans mot du code ni renvoi interne, un article
    précédé de sa norme (``norme``) ; le moins « − », le moteur l'écrit (``acier/barre/resultat.fr``)."""
    h = _SANS_OBJET.sub("", _DECISION.sub("", _LOT.sub("", h)))
    if norme:
        h = _ARTICLE.sub(norme + " § ", h)
    return h


def _prefixe(nom: str, h: str) -> str:
    """Une hypothèse précédée du nom de sa méthode (« ELS — … ») ; une hypothèse qui commence par ce nom le garde une
    fois (« Âme : hw/tw = … »)."""
    return h if h.startswith(nom + " ") or h.startswith(nom + ":") else f"{nom} — {h}"


def _elancement(el: Dict, h: str) -> str:
    """L'hypothèse ``h`` de l'âme (« hw/tw = 38,5 ≤ 72·ε/η = 58,6 »), ses deux rapports calculés (``ec3_ame.elancement``) ; sur une ligne."""
    h = h.replace("pas de voilement par cisaillement à vérifier", "pas de voilement par cisaillement")
    s, P_ = MO.section_de(el), PA.jeu(el["parametres"])
    fy, fyw, _source = AM._fy(el, s)
    e = EA.elancement(s, fy, P_, fy_ame=fyw)
    for nom, calcul, v in (("h_w/t_w", f"{fmt(e['hw'])}/{fmt(e['tw'])}", "rapport"),
                           ("72·ε/η", f"72·√(235/{fmt(fyw)})/{fmt(e['eta'])}", "limite")) if e else ():
        h = h.replace(f"{nom} = {RE.fr(e[v], 1)}", f"{nom} = {calcul} = {RE.fr(e[v], 1)}")
    return h


def _blocage_dit(rv: Dict) -> bool:
    """Un lieu de l'âme est bloqué faute d'une donnée : ses chapitres et la conclusion disent ce qui manque et la borne."""
    return any(L.get("manque") for L in rv["ame"].get("lieux") or ())


# (13/12/2026) les hypothèses INDISPENSABLES seulement (le propriétaire : « Trop long, juste les hypothèses
# indispensables » ; 8 lignes au plus) : une hypothèse reste si, sans elle, un vérificateur pourrait se tromper sur le
# résultat ou sur ce que la note couvre — une PRÉMISSE du cas que ni le bandeau ni un chapitre ne disent (les appuis en
# fourche, une semelle tenue, une donnée non saisie prise du côté défavorable, un déversement empêché, un moment
# critique donné), la SOURCE d'un coefficient qu'un chapitre imprime sans elle (la classe ou la courbe de déversement,
# les courbes de flambement quand un flambement est vérifié), CE QUE LA NOTE NE COUVRE PAS (la torsion, l'âme sous force
# concentrée, « Non vérifiés »). Le reste s'en va — l'écran le garde : ce que les limites, les chapitres, le bandeau ou
# les références disent (les combinaisons et leurs γ, fy et sa source, la classe de section que trahissent Wpl ou Wel,
# la méthode de l'interaction, la source de Mcr, le type d'ouvrage), la mécanique du module (« 3,9 = … », kc, C1, It
# et Iw, une condition satisfaite de l'âme) ; la flèche est avec les efforts (02/01/2027 : ``chapitre_max``).
# Le début de chaque hypothèse du moteur gardée :
GARDEES = {
    "historique": ("Déversement (classeurs", "Déversement : variante", "Déversement (doc p. 18", "Déversement empêché",
                   "Tube rond ou carré", "Bords des semelles non saisis", "Fabrication du tube non saisie", "L_cr,",
                   "Tolérance de 5 % retirée"),
    "ec3": ("Déversement : tronçon", "Déversement empêché", "Moment critique donné", "Variante du couple", "M_y,Ed < 0",
            "PRS bisymétrique déclaré", "Âme de classe 3", "Charges appliquées", "Appui", "L_cr,", "Flambement par torsion",
            "Effort tranchant élevé : limite"),
    DV.AME: ("Efforts imposés : les appuis", "Encastrement : un assemblage", "Appuis par l'âme", "Semelle chargée tenue",
             "Voilement par cisaillement : sans raidisseur", "Le déversement suppose des appuis en fourche",
             "Âme : h_w/t_w"),
}
# (NA5 4/4, relecture) la DISPENSE du voilement par cisaillement reste (« Âme : hw/tw = 39,2 ≤ 72·ε/η = 72,0 — pas de voilement par
# cisaillement à vérifier ») ; la CLASSE de la section a son chapitre (02/01/2027 : ``chapitre_classe``) ; « Charges appliquées sur la
# semelle haute » ne redit plus les données (« sur la semelle haute »)
CHARGES_AU_BANDEAU = "Charges appliquées "
PLUSIEURS_HAUTEURS = "Charges appliquées à plusieurs hauteurs"


def sans_bandeau(el: Dict, h: str) -> str:
    """L'hypothèse ``h`` de l'Eurocode 3 sans ce que le bandeau dit déjà : « Charges appliquées sur la semelle haute ;
    appuis en fourche (…) » → « Appuis en fourche (…) » (une barre chargée, à une seule hauteur)."""
    if el["mode"] == "chargee" and h.startswith(CHARGES_AU_BANDEAU) and not h.startswith(PLUSIEURS_HAUTEURS) and " ; " in h:
        reste = h.split(" ; ", 1)[1]
        return reste[:1].upper() + reste[1:]
    return h
COURBES = "Courbes de flambement"            # la source des α d'un flambement : gardée quand la méthode en vérifie un
FOURCHE = "appuis en fourche"                # dit une fois : par l'Eurocode 3, sinon par l'âme


# une hypothèse gardée dont la fin est le calcul d'un chapitre : elle garde sa prémisse, le détail reste au chapitre
# (comme les assemblages : ``note_a3_mots``) — l'âme de classe 3 d'un PRS (décision n° 11 : « classe 2 efficace »), dont
# le chapitre de la flexion calcule les bandes (« b = 20·εw·tw ») et le trou
DETAIL_AU_CHAPITRE = ("Âme de classe 3",)


def sans_detail(h: str) -> str:
    """L'hypothèse ``h`` (gardée) sans le détail que son chapitre calcule (``DETAIL_AU_CHAPITRE``)."""
    if h.startswith(DETAIL_AU_CHAPITRE) and " : " in h:
        return h[:h.index(" : ")] + "."
    return h


def indispensable(k: str, h: str, x: Optional[Dict] = None) -> bool:
    """L'hypothèse ``h`` du moteur (méthode ou âme ``k``, son résultat ``x``) est-elle imprimée ? (``GARDEES``)"""
    if h.startswith(COURBES):
        return any("lambement" in (v.get("titre") or "") for v in (x or {}).get("verifications") or ())
    return h.startswith(GARDEES.get(k, ()))


def non_verifies(el: Dict) -> str:
    """« Non vérifiés : … » : les limites du module que cette barre pourrait laisser croire couvertes (``profil_mots`` : la
    phrase de l'écran)."""
    return M.non_verifies(el, P.S.forme(el))


def tri(el: Dict, rv: Dict) -> tuple:
    """(les hypothèses, les points « À VÉRIFIER » du cas) : la torsion, puis les hypothèses INDISPENSABLES de chaque
    méthode imprimée et de l'âme (``GARDEES``, 13/12/2026), chacune précédée de son nom et ses articles de leur norme ;
    ce que la note ne vérifie pas (``non_verifies``). NA4 7/7 : aucun mot du code (``propre``) ; un point « À VÉRIFIER »
    du cas est une RÉSERVE — la conclusion le nomme (``reserves``), les hypothèses ne le portent pas (la borne d'un lieu
    bloqué : ses chapitres et la conclusion) ; les points « À VÉRIFIER » viennent de TOUTES les hypothèses du moteur,
    imprimées ou non."""
    out: List[tuple] = []                                    # (l'hypothèse écrite, imprimée ?)
    if el["mode"] == "chargee":
        out += [(SOURCES_NOTE + h[len(SOURCES_MOTEUR):] if h.startswith(SOURCES_MOTEUR) else h, False)
                for h in CO_.hypotheses(el["combinaisons"], ST.cas_complets(el, MO.section_de(el)), PA.jeu(el["parametres"]))
                if not _ailleurs(h)]
        if any(DI.MOT_BLOC in x["hypotheses"] for x in rv["methodes"].values()):
            out.append((DI.MOT_BLOC, True))
    out.append((propre(M.HYPOTHESE_TORSION), True))
    for k, x in rv["methodes"].items():
        propres = [h for h in x["hypotheses"] if not _ailleurs(h)]
        if k == "historique" and (el.get("historique") or {}).get("tolerance_retiree"):
            propres.append("Tolérance de 5 % retirée (13.2 point 5).")
        out += [(_prefixe(COURT[k], propre(sans_bandeau(el, sans_detail(h)), NORMES.get(k, ""))), indispensable(k, h, x)) for h in propres]
    a = rv["ame"]
    t = a.get("torsion")                             # (24/12/2026) la torsion de l'Eurocode 3 (la méthode ELS seule) : ses hypothèses
    for h in ([rv["torsion_tenue"]] if rv.get("torsion_tenue") else []) + (t["hypotheses"] if t else []):
        out.append((_prefixe(COURT["ec3"], propre(h, NORMES["ec3"])), True))
    if a["lieux"] or len(a["verifications"]) > (1 if t else 0):
        borne = _blocage_dit(rv)
        fourche = any(FOURCHE in h.lower() for h, garde in out if garde)
        out += [(_prefixe(COURT[DV.AME], propre(_elancement(el, h), NORMES[DV.AME])), indispensable(DV.AME, h) and not (fourche and FOURCHE in h.lower()))
                for h in a["hypotheses"] if not _ailleurs(h) and not (borne and h == AM.BORNE_HYPOTHESE)]
    out.append((non_verifies(el), True))
    hyp, a_verifier = [], []
    for h, garde in out:
        if A_VERIFIER in h:
            a_verifier.append(notation(h))
        elif garde:
            hyp.append(notation(h))
    return hyp, a_verifier


def hypotheses(el: Dict, rv: Dict) -> List[str]:
    """Les hypothèses imprimées (``tri``)."""
    return tri(el, rv)[0]


# ------------------------------------------------------------------ les chapitres de données
def _charge(ch: Dict) -> str:
    """Une charge, en clair : « 5 kN/m de 0,00 à 6,00 m », « 10 kN à 3,00 m, ss = 100 mm » — la valeur, ss et les
    bornes telles que l'état les GARDE (la règle de saisie ; les bornes glissent avec un débord : « de 0,505 à 6,505 m »)."""
    v = C.saisie(abs(ch["v"]), 0, 3)
    haut = " (vers le haut)" if ch["v"] < 0 else ""
    t = ch["type"]
    if t == "q":
        return f"{v} kN/m de {M.m(ch['a'])} à {M.m(ch['b'])} m{haut}"
    if t == "tri":
        sens = "croissante" if ch.get("sens", "croissante") == "croissante" else "décroissante"
        return f"triangulaire {sens} {v} kN/m de {M.m(ch['a'])} à {M.m(ch['b'])} m{haut}"
    if t == "P":
        appui = f", ss = {C.saisie(ch['ss'], 0, 3)} mm" if ch.get("ss") else ""
        return f"{v} kN à {M.m(ch['a'])} m{appui}{haut}"
    return f"couple {v} kN·m à {M.m(ch['a'])} m"


def chapitre_charges(el: Dict, rv: Dict) -> Bloc:
    """Les charges : une ligne par cas de charge (sa nature, ses charges caractéristiques, son effort normal), le poids
    propre en tête quand il est compté."""
    lignes = []
    if el.get("poids_propre"):
        pos = el.get("position") or "horizontale"
        ou = {"horizontale": "en flexion", "verticale": "dans N"}.get(pos, f"barre inclinée de {C.saisie(el.get('angle') or 0, 1, 3)}° : flexion et N")
        lignes.append(["Poids propre", "permanente", f"{F(ST.POIDS_VOLUMIQUE, 1)} kN/m³ × A = {F(rv['poids_propre'], 3)} kN/m, "
                                                      f"au centre de gravité, {ou}", ""])
    for c in el["cas"]:
        ch = " ; ".join(_charge(x) for x in c["charges"]) or "aucune charge"
        lignes.append([c["nom"], M.minuscule(M.NATURE_COURTE[c["nature"]]), ch, C.saisie(c["N"], 1, 3) if c.get("N") else ""])
    if any(ligne[3] for ligne in lignes):
        tab = Tableau(["Cas", "Nature", "Charges", "N (kN)"], lignes, droite=(3,), largeurs=[0.13, 0.2, 0.55, 0.12])
    else:
        tab = Tableau(["Cas", "Nature", "Charges"], [ligne[:3] for ligne in lignes], largeurs=[0.14, 0.2, 0.66])
    return Bloc(cle=CLE_CHARGES, titre=TITRE_CHARGES, ref=REF_CHARGES, eta=None, ok=None, lignes=[tab])


def chapitre_efforts(el: Dict, rv: Dict) -> Bloc:
    """Les efforts imposés : service (méthode ELS) et calcul (Eurocode 3, l'âme), et, quand le poids propre y est ajouté, l'effort
    vérifié ; les diagrammes du moment."""
    jeux = [j for k, j in (("historique", "service"), ("ec3", "elu")) if k in rv["methodes"]]
    if rv["ame"]["verifications"] and "elu" not in jeux:
        jeux.append("elu")
    noms = {"service": "service (ELS)", "elu": "calcul (ELU)"}
    lignes = []
    for cle, s_, unite, _aide in M.EFFORTS:
        vals = [el["efforts"][j][cle] for j in jeux]
        if any(vals):
            lignes.append([f"{notation(s_)} ({unite})"] + [C.saisie(v, 1, 3) for v in vals])
        verifies = [rv["avec_poids_propre"][j][cle] for j in jeux] if rv["avec_poids_propre"] else vals
        if verifies != vals:                                         # (« dans P », « en flexion » : ce que lisent les formules)
            lignes.append([f"{notation(s_)} avec le poids propre ({unite})"] + [fmt(v) for v in verifies])
    formes = dict(M.DIAGRAMMES)
    diag = (f"diagramme du moment : {formes[el['diagramme']['y']['forme']].lower()} (axe fort), "
            f"{formes[el['diagramme']['z']['forme']].lower()} (axe faible)")
    tab = Tableau(["Effort"] + [noms[j] for j in jeux], lignes or [["aucun effort"] + [""] * len(jeux)],
                  droite=tuple(range(1, len(jeux) + 1)))
    return Bloc(cle=CLE_EFFORTS, titre=TITRE_EFFORTS, ref=REF_EFFORTS, eta=None, ok=None,
                lignes=[tab] + CO.lignes(SimpleNamespace(lignes=[Texte(diag.capitalize() + ".")]), False))


CLE_MAX, TITRE_MAX, REF_MAX = "sollicitations", "Efforts et flèche", "ceux que les vérifications reprennent"
CLE_CLASSE = "classe"


def chapitre_max(R_: DV.Resultat) -> Optional[Bloc]:
    """(02/01/2027) Ce que les charges donnent, calcul compris : chaque réaction, moment, effort tranchant, force et effort normal qu'une
    vérification reprend, puis la flèche de service (``acier/barre/developpement_efforts.py``) ; None en efforts imposés."""
    lims, legende = DE.limites(R_, (R_.r.get("statique") or {}).get("fleche"))
    if not lims:
        return None
    return Bloc(cle=CLE_MAX, titre=TITRE_MAX if fleche(R_.r) else "Efforts", ref=REF_MAX, eta=None, ok=None, ou=legende,
                lignes=[CO.limites(lims, formules=False, tete="Effort", colonnes=(0.28, 60))])


ETATS = {"compression": "comprimée", "flexion": "fléchie", "flexion_composee": "fléchie et comprimée", "tendue": "tendue"}


def chapitre_classe(R_: DV.Resultat) -> Optional[Bloc]:
    """(02/01/2027) La classe de la section, calcul compris : ε (α et ψ d'une âme fléchie et comprimée), puis c/t de chaque paroi et sa
    limite (``developpement_grandeurs.classement``) ; None sans l'Eurocode 3."""
    parois = DG.classement(R_)
    if not parois:
        return None
    G = R_.r["methodes"]["ec3"]["grandeurs"]
    dits = (("NEd", "NEd", 1e3, "kN"), ("My,Ed", "MyEd", 1e6, "kNm"), ("Mz,Ed", "MzEd", 1e6, "kNm"))
    sous = ", ".join(f"{n} = {fmt(G[k] / q)} {u}" for n, k, q, u in dits if G.get(k))
    avant = {f["symbole"]: DV.sub(f) for p in parois for f in p[2]}
    rangs = []
    for nom, etat, _avant, ct, lim, classe in parois:
        _g, m, res = D.colonnes(DV.sub(ct))
        limite = "—"
        if lim is not None:
            g, n, v = D.colonnes(DV.sub(lim))
            limite = ("≤ " if lim["tient"] else "> ") + " ".join(t for t in (g.partition(" = ")[2], n, v) if t)
        rangs.append([f"{CO.majuscule(nom)}, {ETATS[etat]}", f"{m[2:]} {res}", limite, str(classe)])
    return Bloc(cle=CLE_CLASSE, titre="Classe de la section", ref="EN 1993-1-1, tableau 5.2", eta=None, ok=None, ou=f"Sous {sous}" if sous else "",
                lignes=CO.lignes(SimpleNamespace(lignes=list(avant.values())), False)
                + [Tableau(["Paroi", "c/t", "Limite", "Classe"], rangs, droite=(3,), largeurs=[0.27, 0.25, 0.38, 0.1])])


def informations(R_: DV.Resultat, sans: bool) -> List[Groupe]:
    """Le contrôle élastique que la conclusion cite, calcul compris ; sans les taux, elle le tait."""
    x = None if sans else DG.elastique(R_)
    return CO.informations([Bloc(cle="elastique", titre="Contrôle élastique", ref="EN 1993-1-1 § 6.2.1(5)", eta=None, ok=None,
                                 ou=CO.majuscule(x[0]), lignes=CO.lignes(SimpleNamespace(lignes=[DV.sub(f) for f in x[1]]), False))] if x else [])


def chapitres(R_: DV.Resultat, sans: bool) -> List[Bloc]:
    """Dans l'ordre où on les lit (02/01/2027 : la note commençait par « Limites ») : les charges, ce qu'elles donnent (ou les efforts
    imposés), les limites de l'acier, puis la classe de la section."""
    el, rv = R_.el, R_.r
    return [b for b in (chapitre_charges(el, rv) if el["mode"] == "chargee" else chapitre_efforts(el, rv), chapitre_max(R_),
                        CO.chapitre_limites(DV.limites(R_)), chapitre_classe(R_)) if b]


# ------------------------------------------------------------------ les vérifications
def titre_groupe(k: str, rv: Dict) -> str:
    if k == "historique":
        return M.METHODES[k]
    if k == "ec3":
        return f"{M.METHODES[k]} ({rv['methodes'][k]['norme']})"
    if rv["ame"].get("torsion"):                     # (24/12/2026) la torsion s'y joint (``profil._avec_torsion``) : deux parties de l'Eurocode 3
        return f"{M.TITRE_COMPLEMENTS} ({M.METHODES['ec3']})"
    return M.TITRE_AME_SEUL if list(rv["methodes"]) == ["historique"] else f"{M.TITRE_AME} ({rv['ame']['norme']})"


# (NA4 7/7) un titre de l'écran qui finit par son ARTICLE (« … à la jonction (6.2.1(5)) ») que sa référence donne déjà : la
# référence est sur la ligne du titre, l'article n'y est pas écrit deux fois. Un numéro d'ÉQUATION (« (6.61) », « (6.62) »)
# reste : il distingue deux vérifications
_TITRE_ARTICLE = re.compile(r"\s*\((\d+(?:\.\d+)+\(\d+\))\)$")


def titre(v: Dict) -> str:
    """Le titre d'une vérification dans la note : celui de l'écran, sans l'article que sa référence donne."""
    m = _TITRE_ARTICLE.search(v["titre"])
    return v["titre"][:m.start()] if m and m.group(1) in (v.get("reference") or "") else v["titre"]


def _mot(v: Dict) -> str:
    """Le mot de l'écran d'une vérification montrée pour information (« bloqué », « non couvert », « hors domaine »)."""
    return M.MOT_STATUT[v["statut"]].lower()


def bloc(R_: DV.Resultat, c: DV.Verification, sans: bool, gouverne: bool) -> Bloc:
    """Le chapitre d'une vérification : son titre et sa référence (ceux de l'écran), son taux par la règle de l'écran,
    son développement ; une vérification bloquée, non couverte ou hors domaine : son taux en gris, le mot de l'écran."""
    v = c.v
    juge = v["statut"] in (RE.OK, RE.NOK)
    if not c.active:
        dev = SimpleNamespace(lignes=[Texte(notation(t)) for t in (v.get("messages") or ())] or [Texte(notation(v.get("critere") or ""))])
        return Bloc(cle=c.key, titre=titre(v), ref=v["reference"], eta=None, ok=False, ou=SX.masquer(CO.majuscule(DV.ou(R_, c)), sans),
                    lignes=CO.lignes(dev, sans), verdict=False, mot=_mot(v))
    dev = DV.developpement(R_, c)
    b = CO.bloc(dev, c.key, titre(v), v["reference"], c.eta, c.ok, sans, gouverne=gouverne, en_verdict=juge,
                mot="" if juge else _mot(v))
    fig = VU.figure_contraintes(R_.r, c.methode, v)
    if fig is not None:                              # (13/12/2026) sous les formules, avant les remarques et le verdict
        der = max((i for i, L in enumerate(b.lignes) if isinstance(L, Ligne) and not L.pleine), default=len(b.lignes) - 1)
        b.lignes.insert(der + 1, fig)
    b.lignes = [L for L in (remarque(L) if isinstance(L, Ligne) and L.pleine else L for L in b.lignes) if L is not None]
    if sans:                                         # un écart relatif dit dans un message (« (+16 %) ») : sans les taux, retiré
        for L in b.lignes:
            if isinstance(L, Ligne) and L.pleine:
                L.gauche = sans_pourcentage(L.gauche)
    return b


# (02/01/2027, l'avis du même jour : « des remarques écrites pour nous, pas pour le lecteur ») ce que l'écran dit au bureau et que la
# note n'imprime plus : une correction des classeurs, l'autre variante d'un coefficient et le seuil « pour information » ; d'un contact
# non établi, la prémisse reste (« ss = 0 dans (6.10) »), la résistance qu'il donnerait s'en va
POUR_LE_BUREAU = ("Correction du classeur : ", "η1 plastique (", "η1 élastique (", "η1 élastique seul (", "Seuil de résistance locale ")
_AVEC_CONTACT = re.compile(r" \(verdict\) ; (?:avec|sans) contact, FRd = [^;]*?, pour information")


def remarque(L: Ligne) -> Optional[Ligne]:
    """La remarque ``L`` d'un chapitre telle que la note l'imprime ; None : l'écran seul la dit (``POUR_LE_BUREAU``)."""
    if L.gauche.startswith(POUR_LE_BUREAU):
        return None
    L.gauche = CO.majuscule(_AVEC_CONTACT.sub("", L.gauche))
    return L


# sans les taux, les pourcentages que ``sans_taux.masquer`` (des taux) ne retire pas des textes du moteur : un écart
# relatif signé entre parenthèses (« Solveur : 28 294,7 kN·m (+16 %) »), un taux dit dans un message (« η1 plastique
# (classe 1, variante) : 0,361, taux 55,6 % »), une tolérance (« Tolérance de 5 % retirée »)
_PCT_SIGNE = re.compile(r"\s*\([+−-]\s*\d+(?:,\d+)?\s*%\)")
_PCT_TAUX = re.compile(r",?\s*taux\s+[−-]?\d+(?:,\d+)?\s*%")
_PCT_DE = re.compile(r"\s+de\s+\d+(?:,\d+)?\s*%")
# … une incise (« semelle haute sans maintien — 37 % si elle est tenue ; ajouter un maintien ») : l'incise part ; un
# pourcentage qui resterait encore, le nombre et son signe
_PCT_INCISE = re.compile(r"\s+[—–]\s+[−-]?\d+(?:,\d+)?\s*%[^;.]*")
_PCT = re.compile(r"\s*[−-]?\d+(?:,\d+)?\s*%")


def sans_pourcentage(t: str) -> str:
    return _PCT.sub("", _PCT_INCISE.sub("", _PCT_DE.sub("", _PCT_TAUX.sub("", _PCT_SIGNE.sub("", t)))))


def _f(x) -> str:
    return EC.milliers(F(x, 1)) if x is not None else "—"


def chapitre_lieux(a: Dict, sans: bool) -> Optional[Bloc]:
    """Les lieux sous force concentrée de l'âme (un appui, une charge ponctuelle) : la force (écrite comme dans les
    chapitres, quatre chiffres significatifs : NA4 7/7), la décision du moteur (sans raidisseur, la paire de plats, ou ce
    qui manque) et le taux du lieu."""
    if not a["lieux"]:
        return None
    lignes = [[L["nom"], (fmt(L["F_Ed"]) if L.get("F_Ed") is not None else "—") + " kN", notation(M.decision_lieu(L))]
              + ([] if sans else [pct_vu(L["taux"], L.get("statut") == RE.OK) if L.get("taux") is not None else "—"])
              for L in a["lieux"]]
    ent = ["Lieu", "FEd", "Décision"] + ([] if sans else ["taux"])
    larg = [0.2, 0.14, 0.52, 0.14] if not sans else [0.22, 0.16, 0.62]
    return Bloc(cle=CLE_LIEUX, titre=TITRE_LIEUX, ref=REF_LIEUX, eta=None, ok=None,
                lignes=[Tableau(ent, lignes, droite=(1,) + ((3,) if not sans else ()), largeurs=larg)])


def avant_apres(L: Dict, sans: bool) -> Optional[Tableau]:
    """Le tableau AVANT / APRÈS d'un lieu qui reçoit un raidisseur (les chiffres du moteur : ``L["sans"]``,
    ``L["avec"]``) ; sans les taux, OK / NON OK."""
    sa, av = L.get("sans") or {}, L.get("avec")
    if not av:
        return None

    def t(x):
        if x is None:
            return "—"
        return SX.verdict(x <= 1.0) if sans else pct_vu(x, x <= 1.0)
    inter = sa.get("interaction") if sa.get("interaction") is not None else sa.get("critere")
    lignes = [["σz,Ed sans, σ avec (N/mm²)", _f(sa.get("sigma_z")), _f(av.get("sigma"))],
              ["Âme sous la force : η2", t(sa.get("eta2")), "—"],
              ["Interaction (7.2) ou critère 6.2.1(5)", t(inter), "—"],
              ["Raidisseur : flambement hors plan", "—", t(av.get("taux_flambement"))],
              ["Raidisseur : écrasement au contact", "—", t(av.get("taux_contact"))]]
    return Tableau(["", "sans raidisseur", "avec raidisseur"], lignes, droite=(1, 2), largeurs=[0.5, 0.25, 0.25])


def groupes(R_: DV.Resultat, sans: bool) -> List[Groupe]:
    """Les vérifications de chaque méthode imprimée, puis celles de l'âme (ses lieux en tête, le tableau avant / après
    dans la première vérification d'un lieu qui reçoit un raidisseur)."""
    rv = R_.r
    kd, vd = dimensionnante(rv)
    out = []
    premieres = {L["verifications"][0]: L for L in rv["ame"]["lieux"] if L.get("avec") and L.get("verifications")}
    for k in list(rv["methodes"]) + [DV.AME]:
        blocs = []
        for c in R_.checks:
            if c.methode != k:
                continue
            b = bloc(R_, c, sans, gouverne=vd is not None and k == kd and c.key == vd["id"])
            L = premieres.get(c.key)
            tab = avant_apres(L, sans) if L else None
            if tab is not None:
                b.lignes += CO.lignes(SimpleNamespace(lignes=[Texte(TITRE_AVANT_APRES + " :")]), sans) + [tab]
            blocs.append(b)
        lieux = chapitre_lieux(rv["ame"], sans) if k == DV.AME else None
        if lieux:                                    # en tête de l'âme — après la torsion que la méthode ELS seule y joint
            blocs.insert(1 if rv["ame"].get("torsion") else 0, lieux)
        if blocs:
            out.append(Groupe(titre_groupe(k, rv), blocs))
    return out


# ------------------------------------------------------------------ la flèche et la conclusion
# (14/12/2026) la FLÈCHE de service, sans limite ni verdict (réponse du propriétaire : « Oui, au récapitulatif ») — depuis le
# 02/01/2027, une ligne du tableau « Efforts et flèche » de la première page, où elle se voit : la flèche que le moteur NOMME (``statique["fleche"]`` :
# valeur, L/…, combinaison, x, et la zone — décisions des 14/12 et 15/12/2026 : chaque zone à sa longueur, console et
# débord à 2 × leur longueur, le plus petit L/…) ; ni limite ni verdict, la même sans les taux ; rien sans flèche du
# moteur (efforts imposés, flèche nulle). « L/… » et sa base sont le texte de l'ÉCRAN (``profil_mots.rapport_fleche``) ;
# la valeur aussi (``profil_mots.fleche_mm``, la source unique depuis l'étape 5 du lot DH — avant, une décimale recopiée
# ici) ; l'abscisse, ``profil_mots.m``.
def fleche(rv: Dict) -> Optional[str]:
    """« 10,0 mm (L/599) sous G + Q, x = 3,00 m » ; « 10,5 mm (L/383, L = 2 × 2,00 m) sous G + Q, x = 8,00 m » ; None sans flèche du
    moteur."""
    fl = (rv.get("statique") or {}).get("fleche")
    if not (fl and fl.get("valeur")):
        return None
    # (15/12/2026) « L/… » et sa base d'un tenant chacun (``profil_mots.rapport_fleche`` : leurs espaces insécables, les
    # mêmes octets qu'à l'écran) : ni l'un ni l'autre ne se coupe en fin de ligne ; la ligne peut se replier après leur virgule
    rapport = f" ({M.rapport_fleche(fl, rv['barre']['travees'])})" if fl.get("rapport") else ""
    # (relecture NA7, 15/12/2026) l'abscisse d'un tenant, comme le nom de la combinaison : « x = 3,00 m » ne se coupe plus
    # en « x = » / « 3,00 m » ni en « x » / « = 3,00 m » ; la ligne ne peut plus se replier qu'après la virgule
    x = f", x{C.NBSP}={C.NBSP}{M.m(fl['x'])}{C.NBSP}m" if fl.get("x") is not None else ""
    return f"{M.fleche_mm(fl)}{C.NBSP}mm{rapport} sous {tenant(fl['combinaison'])}{x}"


# (lot DH, étape 3, K2.5 — décision du bureau du 16/12/2026) une alerte du moteur qui DIT un rapport (le moteur la nomme :
# ``rapport``, ses grandeurs), dans la note SANS les taux : une information se tait ; une réserve reste, composée ici sans
# ses valeurs, depuis le code et les grandeurs que le moteur nomme (aucune expression régulière ne gratte son message).
# (lot DH, étape 4, R9 — décision du bureau du 18/12/2026) la réserve garde la RELATION de chaque variante, sans valeur :
# « (6.61) ≤ 1 ; (6.62) > 1 » — une variante qui fait passer 1 est une information de verdict, la taire ferait croire que
# confirmer γM0 ne change rien. La relation est celle du MOTEUR (``resultat.tient`` sur t61, t62), jamais relue sur une
# valeur arrondie (1,00031 s'écrit « 1,000 » à trois décimales : sa relation reste « > 1 »).
def _relation(t: float) -> str:
    return "≤" if RE.tient(t) else ">"


RESERVES_SANS_VALEURS = {
    "npl_gamma_M0": lambda r: f"n_pl avec {r['gamma']} : (6.61) {_relation(r['t61'])} 1 ; (6.62) {_relation(r['t62'])} 1 — à confirmer.",
}


def reserve_sans_valeurs(a: Dict) -> Optional[str]:
    """La réserve d'une alerte qui dit un rapport, dans la note sans les taux : None pour une information (tue) ; sinon
    sa phrase sans les valeurs (``RESERVES_SANS_VALEURS``) — une alerte que la table ne connaît pas lève (jamais une
    valeur écrite par défaut)."""
    if a.get("niveau") == "info":
        return None
    f = RESERVES_SANS_VALEURS.get(a["code"])
    if f is None:
        raise ValueError(f"l'alerte « {a['code']} » dit un rapport : sa réserve sans les valeurs n'est pas écrite")
    return f(a["rapport"])


def reserves(el: Dict, r: Dict, rv: Dict, sans: bool) -> List[tuple]:
    """Les réserves ouvertes, nommées : chaque alerte du moteur (les méthodes imprimées, l'âme), chaque paramètre à
    confirmer, la méthode non imprimée quand elle est plus défavorable (rouge : un refus ou une donnée bloquante). Sans les
    taux, une alerte qui dit un rapport : ``reserve_sans_valeurs``."""
    out = []
    vus = set()

    def ajouter(t, rouge):
        t = SX.masquer(notation(propre(t)), sans)
        t = sans_pourcentage(t) if sans else t
        if t not in vus:
            vus.add(t)
            out.append((t, rouge))
    for k, x in list(rv["methodes"].items()) + [(DV.AME, rv["ame"])]:
        for a in x.get("alertes") or ():
            # (02/01/2027) une variante dont la note n'écrit pas le calcul : sa relation seule, avec les taux aussi
            t = reserve_sans_valeurs(a) if "rapport" in a and (sans or a["code"] in RESERVES_SANS_VALEURS) else a["message"]
            if t is not None:
                ajouter(t, a.get("niveau") in ("bloquant", "erreur", "nok", "rouge"))
        for p in x.get("a_confirmer") or ():
            ajouter(f"{p['nom']} : {R.valeur_param(p['valeur'])}, à confirmer ({p['source']}).", False)
    for a in (rv["ame"].get("torsion") or {}).get("reserves") or ():
        ajouter(a["message"], a["niveau"] == "bloquant")
    for t in tri(el, rv)[1]:                         # (NA4 7/7) un point « À VÉRIFIER » des hypothèses : une réserve
        ajouter(t, False)
    autre = autre_methode(r, rv, sans)
    if autre:
        ajouter(autre, True)
    return out


def autre_methode(r: Dict, rv: Dict, sans: bool = False) -> Optional[str]:
    """La méthode que la note N'IMPRIME PAS, quand elle est plus défavorable que celles imprimées (son statut est pire, ou
    le même avec un taux plus fort) : « Eurocode 3, non imprimé : non conforme, 110,4 % »."""
    caches = [k for k in r["methodes"] if k not in rv["methodes"]]
    if not caches or not rv["methodes"]:
        return None
    k = caches[0]
    x = r["methodes"][k]
    t = (rv["ame"].get("torsion") or {}).get("verification")          # (la torsion de l'Eurocode 3 que la note ELS imprime : déjà dite)
    imprimes = [(y["statut"], y.get("taux_max")) for y in rv["methodes"].values()] + ([(t["statut"], t["taux"])] if t else [])
    vus = RE.pire_statut([s for s, _ in imprimes])
    t_vus = max((x_ for _, x_ in imprimes if x_ is not None), default=None)
    pire = RE.pire_statut([vus, x["statut"]]) == x["statut"] and x["statut"] != vus
    plus_fort = x["statut"] == vus and x.get("taux_max") is not None and (t_vus is None or x["taux_max"] > t_vus)
    if not (pire or plus_fort):
        return None
    t = x.get("taux_max")
    taux = "" if (t is None or sans) else ", " + pct_vu(t, x["statut"] == RE.OK)
    nom = f"Méthode {M.ELS}, non imprimée" if k == "historique" else f"{M.METHODES[k]}, non imprimé"
    return f"{nom} : {M.MOT_STATUT[x['statut']].lower()}{taux}."


def conclusion(el: Dict, r: Dict, rv: Dict, sans: bool):
    """La conclusion : le verdict (l'état de la barre et les méthodes qui le fondent), puis chaque réserve ouverte."""
    niv = niveau(rv)
    normes = " et ".join(M.METHODES[k] if k == "historique" else f"{M.METHODES[k]} ({rv['methodes'][k]['norme']})"
                         for k in rv["methodes"])
    torsion = bool(rv["ame"].get("torsion"))
    if torsion:
        normes += f", flambement par torsion selon {r['methodes']['ec3']['norme']}"      # (l'autre torsion n'est pas couverte)
    if len(rv["ame"]["verifications"]) > torsion:
        normes += ", âme selon NBN EN 1993-1-5"
    phrase = {"r": "BARRE NON CONFORME", "v": "BARRE À VÉRIFIER", "n": "BARRE SANS EFFORT À VÉRIFIER"}.get(niv, "BARRE CONFORME")
    verdict = f"{phrase} — {ecrite(rv['profil'])} {el['nuance']} : {normes}."
    res = reserves(el, r, rv, sans)
    etat = {"r": "ko", "v": "att", "n": "att"}.get(niv) or ("att" if res else "ok")
    return dessin_conclusion(Conclusion(verdict, etat, res))


def resultat_note(el: Dict, r: Dict, impression: str) -> DV.Resultat:
    """Le ``Resultat`` d'une barre pour la note : la vue de la méthode imprimée (``profil.vue``), les formules de chaque
    vérification choisies comme l'écran les écrit (``profil_resultat.formules_de``, sans la ligne du taux)."""
    rv = P.vue(r, impression)
    _k, decide = dimensionnante(rv)
    return DV.resultat(el, rv, r, lambda x, v: [f for f, _s in R.formules_de(x, v, taux=False)], premiere=decide and decide["id"])


def page(el: Dict, r: Dict, impression: str, doc_meta: Dict) -> Page:
    """La ``Page`` A3 d'une barre (``r`` : le résultat entier du moteur, ``profil.calculer``)."""
    sans = SX.sans_taux(doc_meta)
    R_ = resultat_note(el, r, impression)
    rv = R_.r
    gr = CO.reunir(groupes(R_, sans)) + informations(R_, sans)
    ch = chapitres(R_, sans)
    CO.numeroter(ch, gr, synthese=True)
    CO.renvoyer(ch, gr)
    # (14/12/2026 : la flèche de service « au récapitulatif ») sans limite, donc sans verdict ; son chapitre la calcule
    fl = fleche(rv)
    fin = ((f"Flèche : {fl}", None, next((b.numero for b in ch if b.cle == CLE_MAX), None)),) if fl else ()
    return Page(
        titre=f"{TITRE} — {el.get('nom') or P.NOM_DEFAUT} · {ecrite(rv['profil'])}", bandeau=bandeau(el, rv, doc_meta, sans),
        conclusion=conclusion(el, r, rv, sans), vues=VU.vues(el, rv), dessinateur=VU.dessinateur(),
        hypotheses=[sans_pourcentage(SX.masquer(h, True)) if sans else h for h in hypotheses(el, rv)], chapitres=ch, groupes=gr,
        recap=CO.recap(gr, sans, synthese=True), recap_fin=fin, pied=[REFERENCES, NOTATIONS], doc=doc_meta,
        synthese=True, donnees=donnees(R_))
