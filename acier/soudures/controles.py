# -*- coding: utf-8 -*-
"""Les CONTRÔLES d'un cas de soudure et son STATUT (constat 4 du cahier, 03/12/2026).

Avant, le statut ne lisait que le plus grand taux : un tube soudé par UN tronçon de 40 mm affichait « Conforme 4 % »
à côté d'un message « espacement 238 mm […] DÉPASSÉ », et la note encadrait « à revoir » en vert. Désormais chaque
vérification est un CONTRÔLE nommé, rangé dans sa famille, et le statut se lit sur l'ensemble :

  contrôle = {"famille", "texte", "etat", "ref"} (+ « cle », stable, et « taux » pour une résistance)
  famille  : « resistance »  la gorge des cordons (EN 1993-1-8 §4.5.3, ou la règle ELS du bureau) ;
             « constructif » les dispositions (§4.3.2.2, §4.5.1(2), §4.5.2(2), §4.12) ;
             « donnees »     une donnée manque, ou se contredit ;
             « piece »       une pièce que le module vérifie lui-même (la section soudée à pleine pénétration, §4.7.1).
  etat     : « ok » ; « depasse » (une règle APPLICABLE est violée) ; « a_verifier » (une règle dont l'applicabilité
             dépend du détail : « détail à vérifier ») ; « manquant » (une donnée manque pour conclure).

  statut   : « impossible »   le calcul n'a pas abouti (refus nommé : aucun cordon utile, moment sans inertie…) ;
             « a_corriger »   une donnée se contredit (famille « donnees », état « depasse ») : verdict INTERROMPU ;
             « non_conforme » une règle applicable est violée (un taux > 100 %, une gorge < 3 mm…) ;
             « a_verifier »   une réserve reste ouverte : JAMAIS de conclusion verte avec une réserve ;
             « conforme »     tout est vérifié.

Le statut se décide sur les valeurs BRUTES (le taux du moteur, jamais son écriture arrondie). La bande 95–100 % est une
couleur (``affichage.bande``) : « ATTENTION » n'est plus un statut. Le composant vérifié est dit par ``portee`` : une
phrase, pas une réserve (le tube, la platine, les ancrages et leur support sont hors de ce calcul).
"""
import math
from typing import Dict, Iterable, List, Optional

from acier.garde_corps import membres as ME

from . import libres as LB
from . import trace as TR
from .affichage import ecart, nombre, saisie, taux_texte
from .cordon import A_MIN, L_MIN_ABS

# familles
RESISTANCE, CONSTRUCTIF, DONNEES, PIECE = "resistance", "constructif", "donnees", "piece"
FAMILLES = (RESISTANCE, CONSTRUCTIF, DONNEES, PIECE)
# états d'un contrôle
OK, DEPASSE, A_VERIFIER_DETAIL, MANQUANT = "ok", "depasse", "a_verifier", "manquant"
ETATS = (OK, DEPASSE, A_VERIFIER_DETAIL, MANQUANT)
# statuts d'un cas
CONFORME, NON_CONFORME, A_VERIFIER, A_CORRIGER, IMPOSSIBLE = "conforme", "non_conforme", "a_verifier", "a_corriger", "impossible"
STATUTS = (CONFORME, NON_CONFORME, A_VERIFIER, A_CORRIGER, IMPOSSIBLE)
LIBELLES = {CONFORME: "Conforme", NON_CONFORME: "Non conforme", A_VERIFIER: "À vérifier", A_CORRIGER: "À corriger",
            IMPOSSIBLE: "Calcul impossible"}
# l'ordre de gravité (le statut d'une note de plusieurs cas : le plus grave)
GRAVITE = (IMPOSSIBLE, A_CORRIGER, NON_CONFORME, A_VERIFIER, CONFORME)

# La borne de BONNE PRATIQUE de la gorge d'un cordon d'angle : a ≤ 0,7·t_min (t_min : la plus mince des deux pièces que
# le cordon assemble). Ce n'est PAS une clause de l'EN 1993-1-8 : elle sert à ne jamais PROPOSER une gorge irréalisable
# sur les épaisseurs saisies (le sélecteur de gorge), et elle est nommée comme telle partout où elle s'écrit.
K_GORGE_MAX = 0.7
BORNE_GORGE = "borne de bonne pratique a ≤ 0,7·t_min, pas une clause de l'EC3"


def controle(famille: str, cle: str, texte: str, etat: str, ref: str = "", court: str = "", **extra) -> Dict:
    """Un contrôle (``famille`` et ``etat`` pris dans leurs listes ; ``cle`` stable, pour l'écran et les tests ;
    ``court`` : sa forme brève, celle d'une réserve dans la conclusion de la note — le texte entier à défaut)."""
    assert famille in FAMILLES and etat in ETATS, (famille, etat)
    return {"famille": famille, "cle": cle, "texte": texte, "etat": etat, "ref": ref, "court": court or texte, **extra}


def statut(controles: Iterable[Dict], calcule: bool) -> str:
    """Le statut d'un cas, lu sur ses contrôles (règle écrite en tête du fichier) ; ``calcule`` : le calcul a abouti."""
    cs = list(controles)
    if not calcule:
        return IMPOSSIBLE
    if any(c["famille"] == DONNEES and c["etat"] == DEPASSE for c in cs):
        return A_CORRIGER
    if any(c["etat"] == DEPASSE for c in cs):
        return NON_CONFORME
    if any(c["etat"] in (A_VERIFIER_DETAIL, MANQUANT) for c in cs):
        return A_VERIFIER
    return CONFORME


def le_plus_grave(statuts: Iterable[str]) -> str:
    """Le statut d'une note de plusieurs cas : le plus grave des siens (``GRAVITE``)."""
    ss = set(statuts)
    return next((s for s in GRAVITE if s in ss), CONFORME)


def reserves(controles: Iterable[Dict]) -> List[Dict]:
    """Les contrôles qui ne sont pas « ok » : ce que le verdict doit dire en plus du taux."""
    return [c for c in controles if c["etat"] != OK]


def depasse(taux: Optional[float]) -> bool:
    """Un taux qui ne passe pas, sur la valeur BRUTE : au-dessus du seuil du site (100 %), ou non fini (NaN, ∞)."""
    return taux is None or not math.isfinite(taux) or taux > ME.SEUIL_NOK


# ------------------------------------------------------------------ résistance
def resistance(points: List[Dict], chaine_de: Dict[str, str]) -> List[Dict]:
    """Un contrôle par famille vérifiée : la gorge des cordons (« resistance ») et, s'il y en a, la section soudée à pleine
    pénétration (« piece », §4.7.1) — chacun à son point le plus chargé (le premier maximum, ``etat.verifier``)."""
    out = []
    for famille, pleine in ((RESISTANCE, False), (PIECE, True)):
        pts = [p for p in points if bool(p.get("pleine")) == pleine]
        if not pts:
            continue
        g = pts[0]
        for p in pts[1:]:
            if p["taux"] > g["taux"]:
                g = p
        quoi = "section soudée à pleine pénétration (§4.7.1)" if pleine else "gorge des cordons"
        ou = f"{chaine_de.get(g['cordon'], g['cordon'])}, {g['position']}"
        out.append(controle(famille, "piece" if pleine else "gorge",
                            f"{quoi} : {taux_texte(g['taux'])} au point le plus chargé ({ou}) — {g['critere']}",
                            DEPASSE if depasse(g["taux"]) else OK, "EN 1993-1-8 §4.7.1" if pleine else _ref_critere(g["critere"]),
                            court=f"{quoi} : {taux_texte(g['taux'])}", taux=g["taux"]))
    return out


def _ref_critere(critere: str) -> str:
    if "k·a" in critere:
        return "règle ELS du bureau"
    if "f_vw,d" in critere:
        return "EN 1993-1-8 §4.5.3.3"
    return "EN 1993-1-8 §4.5.3.2"


# ------------------------------------------------------------------ gorge et longueur (§4.5.2(2), §4.5.1(2))
def gorge_et_longueur(exclus: List[Dict], n_utiles: int, n_non_pleins: int = 1) -> List[Dict]:
    """Les règles de gorge et de longueur, chaîne par chaîne. ``exclus`` : les chaînes qui ne comptent pas, chacune
    {nom, a, l, l_eff, pleine, message} (``etat.verifier``) ; ``n_utiles`` : les cordons qui restent.
    - a < 3 mm (§4.5.2(2), règle applicable à tout cordon d'angle) : « depasse » ;
    - l_eff < max(30 mm ; 6a) (§4.5.1(2)) : le cordon « ne doit pas être compté pour porter » — le calcul l'ignore ;
      « a_verifier » tant que d'autres cordons portent (le dessin n'est pas celui qui est vérifié), « depasse » quand plus
      rien ne porte. Toutes satisfaites : un contrôle « ok » par règle. ``n_non_pleins`` : les cordons qui ne sont pas à
      pleine pénétration — aucun (C7 en pleine pénétration) : ces deux règles sont sans objet."""
    out = []
    if not n_non_pleins:
        return out
    gorges = [e for e in exclus if not e.get("pleine") and e["a"] < A_MIN - 1e-9]
    courts = [e for e in exclus if e not in gorges]
    for e in gorges:
        out.append(controle(CONSTRUCTIF, f"gorge:{e['nom']}", e["message"], DEPASSE, "EN 1993-1-8 §4.5.2(2)",
                            court=f"{e['nom']} : gorge {ecart(e['a'], A_MIN)} mm < {saisie(A_MIN)} mm (§4.5.2(2))"))
    if not gorges:
        out.append(controle(CONSTRUCTIF, "gorge", f"gorges ≥ {saisie(A_MIN)} mm", OK, "EN 1993-1-8 §4.5.2(2)"))
    for e in courts:
        out.append(controle(CONSTRUCTIF, f"longueur:{e['nom']}", e["message"], A_VERIFIER_DETAIL if n_utiles else DEPASSE,
                            "EN 1993-1-8 §4.5.1(2)", court=f"{e['nom']} ne compte pas : l_eff < max(30 mm ; 6a) (§4.5.1(2))"))
    if not courts:
        out.append(controle(CONSTRUCTIF, "longueur", f"longueurs efficaces ≥ max({saisie(L_MIN_ABS)} mm ; 6a)", OK, "EN 1993-1-8 §4.5.1(2)"))
    return out


# ------------------------------------------------------------------ soudure discontinue (§4.3.2.2, §4.12)
def limites_espacement(t_min: Optional[float]):
    """(compression ou cisaillement, traction) : les espacements de la fig. 4.1 (§4.3.2.2), min(200 mm ; 12 t) et
    min(200 mm ; 16 t), 200 mm sans épaisseur — LA règle, que le contrôle (``discontinu``) et le message du moteur
    (``etat._message_discontinu``) lisent tous deux."""
    if not t_min:
        return 200.0, 200.0
    return min(200.0, 12.0 * t_min), min(200.0, 16.0 * t_min)


def discontinu(d: Dict, t_min: Optional[float]) -> List[Dict]:
    """Les contrôles d'une soudure posée par tronçons ``d`` = {nom, n, l, espacement, ferme, message} :
    - un pourtour FERMÉ (un tube) : la fig. 4.1 vise les éléments composés — au-delà de ses limites, « a_verifier » (jamais
      « DÉPASSÉ ») ; un secteur UNIQUE demande sa propre justification (§4.12(2) : la dispense du §4.12(3) ne vaut que
      pour un cordon sur tout le pourtour) ;
    - un chemin OUVERT : un tronçon seul, centré, laisse les deux bouts de la pièce sans soudure (§4.3.2.2(4), règle
      applicable : « depasse »), sauf si un autre cordon de cette pièce y est (``bouts``, ``libres._aux_bouts``) ; au-delà
      des limites de la fig. 4.1, « a_verifier » (élément composé ou non)."""
    nom, n, esp = d["nom"], int(d["n"]), d.get("espacement")
    msg = d["message"]
    lim_c, lim_t = limites_espacement(t_min)
    if d.get("ferme") and n == 1:
        return [controle(CONSTRUCTIF, f"secteur:{nom}", msg + " — un seul secteur sur le pourtour : excentricité locale à justifier "
                         "(§4.12(2) ; la dispense du §4.12(3) vaut pour un cordon sur tout le pourtour)", A_VERIFIER_DETAIL,
                         "EN 1993-1-8 §4.12", court=f"{nom} : un seul secteur, excentricité locale à justifier (§4.12)")]
    if not d.get("ferme") and n == 1 and not d.get("bouts"):
        return [controle(CONSTRUCTIF, f"bouts:{nom}", msg + " — un seul tronçon, centré : un tronçon est exigé à chaque bout de la pièce",
                         DEPASSE, "EN 1993-1-8 §4.3.2.2(4)", court=f"{nom} : un seul tronçon, centré — un tronçon à chaque bout exigé (§4.3.2.2(4))")]
    if esp is None or esp <= lim_c + 1e-9:
        return [controle(CONSTRUCTIF, f"espacement:{nom}", msg, OK, "EN 1993-1-8 §4.3.2.2, fig. 4.1")]
    au_dela = (f"au-delà de {saisie(lim_t)} mm (traction) comme de {saisie(lim_c)} mm (compression ou cisaillement)" if esp > lim_t + 1e-9
               else f"au-delà de {saisie(lim_c)} mm (compression ou cisaillement), admis en traction seule")
    vise = "un pourtour de tube n'est pas un élément composé" if d.get("ferme") else "élément composé ou non"
    return [controle(CONSTRUCTIF, f"espacement:{nom}", msg + f" — {au_dela} : la fig. 4.1 vise les éléments composés ({vise}), "
                     "détail à vérifier", A_VERIFIER_DETAIL, "EN 1993-1-8 §4.3.2.2(2), fig. 4.1",
                     court=f"{nom} : espacement {ecart(esp, lim_c)} mm au-delà de la fig. 4.1, détail à vérifier")]


def bout_a_bout_discontinu(noms: List[str]) -> List[Dict]:
    """Une pénétration PARTIELLE sans cordon d'angle posée par tronçons (audit du 23/12/2026, SOUD-07) : c'est une soudure bout à bout,
    et la norme n'emploie pas de soudures bout à bout discontinues (§4.3.4). Le module la calcule (choix écrit de la méthode,
    docs/acier/SOUDURES.md § 2 et 4) : le détail reste « à vérifier ». Une pénétration qui traverse la pièce est, elle, refusée
    par tronçons (``configurations.refuser_troncons``)."""
    return [controle(CONSTRUCTIF, f"bout_a_bout:{nom}", f"{nom} : pénétration partielle par tronçons, une soudure bout à bout discontinue — écartée par le "
                     "§4.3.4 : souder en continu, ou justifier", A_VERIFIER_DETAIL, "EN 1993-1-8 §4.3.4",
                     court=f"{nom} : soudure bout à bout discontinue, écartée par le §4.3.4") for nom in noms]


def _tour_complet(els: List[Dict]) -> bool:
    """Les cordons ``els`` du pourtour d'un tube en font le tour : une passe fermée (un cercle, un contour carré), ou des arcs
    qui couvrent ensemble 360°."""
    runs = LB.passes(els)
    if any(TR.est_tour(math.degrees(run[0][1]["dt"])) if len(run) == 1 and run[0][1]["type"] == "arc" else
           len(run) > 1 and LB.proche(TR.fin(run[-1][1]), TR.debut(run[0][1])) for run in runs):
        return True
    if not all(el.get("type") == "arc" for el in els):
        return False
    ivs = sorted((min(m["t0"], m["t0"] + m["dt"]) % (2.0 * math.pi), abs(m["dt"])) for run in runs for _, m, _ in run)
    fin = ivs[0][0]
    for t0, dt in ivs + [(ivs[0][0] + 2.0 * math.pi, 0.0)]:
        if t0 > fin + 1e-9:
            return False
        fin = max(fin, t0 + dt)
    return True


def pourtour_tube(params: Dict) -> List[Dict]:
    """Les cordons libres soudés sur le POURTOUR d'un tube : ceux de la tuile « cercle et arcs », ou d'un tube « personnalisé »
    (l'``id`` de chaque élément les nomme)."""
    return [el for el in LB.elements_c8(params) if LB.est_actif(el) and str(el.get("id") or "").startswith(("pourtour", "arc ", "face ", "coin "))]


def arcs_sur_tube(params: Dict) -> List[Dict]:
    """(04/12/2026, l'écran « phrase ») un tube soudé sur une PARTIE de son pourtour (``pourtour_tube``) : la règle de C6 par
    tronçons (``discontinu``) — un détail à vérifier (la fig. 4.1 vise les éléments composés, §4.3.2.2 ; §4.12), et un secteur
    UNIQUE demande sa propre justification (§4.12(2)). Rien pour un tube soudé tout autour (``_tour_complet`` ; §4.12(3)). Avant
    (audit du 23/12/2026), la réserve ne se lisait que sur la tuile : « Personnaliser » la faisait tomber (SOUD-18), et les quatre
    coins arrondis d'un tube carré soudé tout autour passaient pour des arcs (SOUD-04)."""
    arcs = pourtour_tube(params)
    if not arcs or _tour_complet(arcs):
        return []
    n = len(LB.passes(arcs))
    quoi = f" ({n} arc{'s' if n > 1 else ''})" if all(el["type"] == "arc" for el in arcs) else ""
    out = [controle(CONSTRUCTIF, "tube_partiel", f"soudure partielle sur tube{quoi} : détail à vérifier — la fig. 4.1 "
                    "vise les éléments composés, un pourtour de tube n'en est pas un", A_VERIFIER_DETAIL, "EN 1993-1-8 §4.3.2.2, §4.12",
                    court="soudure partielle sur tube : détail à vérifier (§4.3.2.2, §4.12)")]
    if n == 1:
        out.append(controle(CONSTRUCTIF, "secteur", "un seul secteur sur le pourtour : excentricité locale à justifier (§4.12(2) ; la "
                            "dispense du §4.12(3) vaut pour un cordon sur tout le pourtour)", A_VERIFIER_DETAIL, "EN 1993-1-8 §4.12",
                            court="secteur unique sur tube : justification propre (§4.12)"))
    return out


# Le domaine de l'EN 1993-1-8 pour les soudures (§4.1(1)) : des pièces d'au moins 4 mm, des parois de profil creux d'au moins 2,5 mm ; en
# dessous, l'EN 1993-1-3 (tôles minces formées à froid)
T_MIN, T_MIN_CREUX = 4.0, 2.5


def pieces_minces(config: str, params: Dict, ep: Dict, profil: Optional[Dict] = None) -> List[Dict]:
    """Une pièce soudée plus mince que le domaine de la norme (audit du 23/12/2026, SOUD-11) : « à vérifier », le calcul reste celui de
    l'EN 1993-1-8. ``ep`` : l'épaisseur et le produit de chaque pièce (``configurations.epaisseurs``) ; ``profil`` : la fiche d'un
    profilé sur platine, dont chaque paroi soudée compte ; dans des cordons libres, l'épaisseur propre de chaque cordon soudé
    (``t_propre`` : l'âme d'un C5 « personnalisé » ou d'un contour de profilé, une épaisseur saisie sur sa ligne) ; ``params["creux_B"]`` : la pièce B des cordons
    libres est un profil creux (le garde-corps). Rien quand les épaisseurs sont inconnues, ou suffisent."""
    A, B = ep.get("A"), ep.get("B")
    creux = bool(params.get("creux_B")) or bool(B and B[1] in ("creux_chaud", "creux_froid"))
    ts = []
    if A and config != "C7" and not ep.get("hypothese_A"):
        ts.append(("t_p" if "tp" in params else "t_A", float(A[0]), T_MIN))
    if config == "C5" and profil:
        ts.append(("t_f", float(profil["tf"]), T_MIN))
    elif B:
        ts.append(("paroi t" if creux else "t" if config in ("C3", "C4", "C7") else "t_B", float(B[0]), T_MIN_CREUX if creux else T_MIN))
    tw = float(profil["tw"]) if profil else None
    propres = {tw: "t_w"} if tw and config == "C5" and params.get("ame", True) else {}
    if config == "C8":
        for el in LB.elements_c8(params):
            t = LB._lire_t(el.get("t")) if LB.est_actif(el) and el.get("t_propre") else None
            if t:
                propres[t] = "t_w" if (tw and abs(t - tw) < 1e-9) or str(el.get("id") or "").startswith("âme") else propres.get(t, "t")
    ts += [(propres[t], t, T_MIN_CREUX if creux else T_MIN) for t in sorted(propres)]
    minces = [(s, t, lim) for s, t, lim in ts if t < lim - 1e-9]
    if not minces:
        return []
    quoi = " ; ".join(" et ".join(f"{s} = {saisie(t)} mm" for s, t, x in minces if x == lim) + f" < {saisie(lim)} mm" + (" (profil creux)" if lim == T_MIN_CREUX else "")
                      for lim in (T_MIN, T_MIN_CREUX) if any(x == lim for _, _, x in minces))
    return [controle(CONSTRUCTIF, "epaisseur", f"{quoi} : pièce plus mince que le domaine de l'EN 1993-1-8 (§4.1(1)) — tôles minces : EN 1993-1-3", A_VERIFIER_DETAIL,
                     "EN 1993-1-8 §4.1(1)", court=f"{quoi} : hors du domaine de l'EN 1993-1-8 (§4.1(1)), voir l'EN 1993-1-3")]


def une_seule_face(config: str, params: Dict, cordons: List[Dict], points: List[Dict], profil: Optional[Dict] = None, N_en_G: float = 0.0) -> List[Dict]:
    """Une pièce TIRÉE hors du plan de joint et soudée d'UNE SEULE face (audit du 23/12/2026, SOUD-13) : l'effort passe à son plan
    moyen, à côté du cordon ; cette excentricité locale fléchit le cordon autour de son axe et tend sa racine (§4.12(2)). Elle n'est
    pas dans le calcul : « à vérifier ».
    - Platine d'about (C5, et ses cordons libres), semelles « Extérieur seul » : une semelle tendue (M_y, M_z ou N). L'âme retient la
      semelle en partie : le calcul ne compte pas la flexion locale (décision écrite, docs/acier/SOUDURES.md § 16), il la DIT ;
    - jonction, console, gousset (C2, C3, C4) et cordons libres : une seule ligne de cordon d'angle (ses tronçons, un arc ouvert), tirée
      hors du plan, même d'un seul bout (un moment le long de la ligne) ;
    - cordons libres, un bout à bout PARTIEL dans le plan des plats sans la même pénétration en face (SOUD-01 : un C7 des deux faces
      « personnalisé », dont une est retirée) : une ligne du plan ne sait pas où est le métal fondu dans l'épaisseur ;
    - une pénétration partielle d'une seule face (C2, C3, C7, cordons libres) : posée à sa place dans l'épaisseur, elle compte
      l'excentricité (t − p)/2 d'un effort normal — pas celle d'une traction qui VARIE le long d'elle, un moment (C7 sous M, C3 sous
      V·e : 57,9 et 43,4 % « Conforme » avant la relecture du 24/12/2026), ni celle d'une charge donnée au centre de la soudure (``N_en_G`` :
      N > 0, « réduite en G »).
    Un cordon d'angle refuse un effort normal ; un pourtour fermé en est dispensé (§4.12(3)) ; un secteur de tube a sa réserve
    (``discontinu``, ``arcs_sur_tube``)."""
    if config in ("C1", "C6"):                                      # dans le plan ; un pourtour
        return []
    if config == "C8" and _bout_a_bout_d_une_face(cordons, points):
        return _excentree("bout", "bout à bout partiel sans la même pénétration en face", "au plan moyen du plat, à côté du métal fondu")
    tendus = {p["cordon"] for p in points if p["f_vec"][2] > 1e-6}
    chaines = [c for c in cordons if c["nom"] in tendus and not c["pleine"]]
    if not chaines:
        return []
    if profil:
        # (la semelle qu'un cordon soude : le nom du gabarit ; en cordons libres, la ``piece`` de son élément — un nom se change à l'écran)
        soudee = {i: str(el.get("piece") or "") for i, el in enumerate(LB.elements_c8(params))} if config == "C8" else {}
        cotes = [s for s, semelle in ((1.0, "semelle sup."), (-1.0, "semelle inf."))
                 if any(soudee.get(c["element"], c["chaine"]).startswith(semelle) for c in chaines) and _une_face(config, params, cordons, profil, s)]
        if cotes:
            return _excentree("semelles", "semelles soudées d'une seule face, une semelle tendue", "au milieu de t_f, à côté du cordon")
    # (un secteur du pourtour d'un tube a la sienne : l'``id`` de ses cordons le nomme, dans la tuile « cercle et arcs » comme « personnalisée »)
    if config == "C5" or not _seule_ligne(cordons) or pourtour_tube(params):
        return []
    if any(not c["bande"] for c in chaines):
        return _excentree("cordon", "cordon d'angle seul, tendu hors du plan de joint", "à côté du cordon")
    if any(max(n) > 1e-6 and (N_en_G > 1e-6 or max(n) - min(n) > 1e-6) for n in _par_mm(cordons, points)):
        return _excentree("bande", "pénétration d'une seule face, " + ("charge réduite en G" if N_en_G > 1e-6 else "tendue par un moment"),
                          "au plan moyen de la pièce, à côté du métal fondu")
    return []


def _par_mm(cordons: List[Dict], points: List[Dict]) -> List[List[float]]:
    """La force hors du plan que chaque soudure passe par mm (> 0 : traction), point par point le long d'elle : les trois lignes d'une
    bande ajoutées — la flexion de la bande autour de son axe, que le calcul compte, s'y annule."""
    fz = {c["nom"]: [p["f_vec"][2] for p in points if p["cordon"] == c["nom"]] for c in cordons}
    chaines: Dict[str, List[List[float]]] = {}
    for c in cordons:
        chaines.setdefault(c["chaine"], []).append(fz[c["nom"]])
    return [[sum(v) for v in zip(*lignes)] for lignes in chaines.values() if all(lignes)]


def _excentree(cle: str, quoi: str, ou: str) -> List[Dict]:
    """La réserve d'une soudure d'une seule face : ``quoi`` est soudé, ``ou`` passe l'effort."""
    return [controle(CONSTRUCTIF, f"une_face:{cle}", f"{quoi} : l'effort passe {ou} ; cette excentricité locale n'est pas comptée (§4.12(2)) — souder les deux "
                     "faces, ou la justifier", A_VERIFIER_DETAIL, "EN 1993-1-8 §4.12(2)", court=f"{quoi} : excentricité locale à justifier (§4.12(2))")]


def _bout_a_bout_d_une_face(cordons: List[Dict], points: List[Dict]) -> bool:
    """Un bout à bout partiel dans le plan des plats est-il chargé en travers sans une pénétration au moins égale en face, sur toute sa
    longueur ? (Deux cordons au même endroit sont deux faces : une même face soudée deux fois est arrêtée avant, ``doublons``.)"""
    bouts = [c for c in cordons if c["bout_a_bout"] and not c["pleine"] and not c["bande"]]
    charges = {p["cordon"] for p in points if abs(p["sigma_perp"]) > 1e-6}
    for c in (x for x in bouts if x["nom"] in charges):
        (x1, y1), (x2, y2) = c["p1"][:2], c["p2"][:2]
        L = math.hypot(x2 - x1, y2 - y1)
        ex, ey = (x2 - x1) / L, (y2 - y1) / L
        s, face = 0.0, []                                        # (jusqu'où, depuis le début, la face opposée est soudée ; ses morceaux)
        for o in bouts:
            if o is not c and o["a"] >= c["a"] - 1e-9 and all(abs(ex * (q[1] - y1) - ey * (q[0] - x1)) < 1.0 for q in (o["p1"], o["p2"])):
                face.append(sorted(ex * (q[0] - x1) + ey * (q[1] - y1) for q in (o["p1"], o["p2"])))
        for deb, fin in sorted(face):
            s = max(s, fin) if deb <= s + 1.0 else s
        if s < L - 1.0:
            return True
    return False


def _une_face(config: str, params: Dict, cordons: List[Dict], profil: Dict, sens: float) -> bool:
    """La semelle du côté ``sens`` (+1 : en haut) d'une platine d'about n'est-elle soudée que de l'extérieur ? En cordons libres : aucun
    cordon de cette semelle (``piece``, « Personnaliser ») tourné vers l'intérieur, aucun posé sur sa face intérieure, y = ±(h/2 − t_f) —
    qu'ils comptent dans le calcul ou non, comme le réglage du gabarit."""
    if config == "C5":
        return params.get("semelles", "deux faces") != "deux faces"
    y, semelle = sens * (float(profil["h"]) / 2.0 - float(profil["tf"])), "semelle sup." if sens > 0 else "semelle inf."
    return not any((el.get("piece") == semelle and LB.dehors(el)[1] * sens < 0) or max(abs(float(el["y1"]) - y), abs(float(el["y2"]) - y)) < 1.0
                   for el in LB.elements_c8(params) if LB.est_actif(el) and el["type"] == "segment")


def _seule_ligne(cordons: List[Dict]) -> bool:
    """Les cordons du groupe, d'angle ou à pénétration partielle, sont-ils une seule ligne ouverte : des segments sur une même droite, ou
    un arc ouvert seul ? (Une pénétration, la bande dans l'épaisseur, y est par la ligne de sa face.)"""
    if any(c["pleine"] or (c["bout_a_bout"] and not c["bande"]) or c["ferme"] for c in cordons):
        return False
    if any(c.get("arc") for c in cordons):
        return len({c["chaine"] for c in cordons}) == 1
    lignes = [c for c in cordons if not c["bande"] or c["ligne_bande"] == "face"]
    (x1, y1), (x2, y2) = lignes[0]["p1"][:2], lignes[0]["p2"][:2]
    L = math.hypot(x2 - x1, y2 - y1)
    return L > 0.0 and all(abs((x2 - x1) * (q[1] - y1) - (y2 - y1) * (q[0] - x1)) / L < 0.01 for c in lignes for q in (c["p1"], c["p2"]))


def ambiance(discontinus: List[Dict]) -> List[Dict]:
    """Une soudure discontinue est exclue en ambiance corrosive (§4.3.2.2(1)) : l'ambiance n'est pas saisie, la donnée
    MANQUE (« manquant ») tant qu'un tronçon existe."""
    if not discontinus:
        return []
    noms = ", ".join(d["nom"] for d in discontinus)
    return [controle(DONNEES, "ambiance", f"soudure discontinue ({noms}) : ambiance non corrosive à confirmer — pas de soudure "
                     "discontinue en ambiance corrosive", MANQUANT, "EN 1993-1-8 §4.3.2.2(1)",
                     court="soudure discontinue : ambiance non corrosive à confirmer (§4.3.2.2(1))")]


def joint_long(longs: List[Dict], reponse: Optional[bool], gabarit: Optional[str] = None) -> List[Dict]:
    """Un cordon d'angle plus long que 150·a (``libres.cordons_longs``) dans des cordons libres qui ne disent pas s'ils forment
    un assemblage par RECOUVREMENT (``params["recouvrement"]``, la ``reponse`` : None) : la réduction βLw,1 (§4.11)
    s'appliquerait ou non selon le détail — la donnée MANQUE (« manquant » : à vérifier, jamais une conclusion verte). « Oui »
    applique βLw à chaque cordon ; « non » : la question tombe, et l'hypothèse est dite — « déclaré » quand l'ingénieur a répondu, pas
    quand un ``gabarit`` répond (relecture du 24/12/2026). Un gousset C4, « personnalisé » ou non, est posé à plat : βLw n'y est pas
    appliqué, le choix écrit du bureau (docs/acier/SOUDURES.md § 10, SDR-16), et la même ligne le dit. Avant (relecture du 04/12/2026), le
    moteur se taisait : deux cordons de 1 200 mm, a 5, V_x 300 kN rendaient 12,13 % « conforme » ; en recouvrement,
    βLw,1 = 0,88 donne 13,78 % (et βLw,1 = 0,4 pour 3 m : le taux × 2,5)."""
    if reponse is not None or not longs:
        if reponse or not longs:
            return []
        if gabarit == "C4":
            return [controle(DONNEES, "recouvrement", "βLw (§4.11) non appliqué", OK)]
        return [controle(DONNEES, "recouvrement", f"{'sans' if gabarit else 'déclaré sans'} recouvrement : βLw ne réduit pas les cordons de plus de 150·a",
                         OK, "EN 1993-1-8 §4.11")]
    out = []
    for d in longs:
        out.append(controle(DONNEES, f"recouvrement:{d['nom']}",
                            f"{d['nom']} : l = {ecart(d['L'], 150.0 * d['a'])} mm > 150·a = {saisie(150.0 * d['a'])} mm — en recouvrement, la "
                            f"résistance serait réduite par βLw,1 = {nombre(d['beta'], 2)} (§4.11) : déclarer le recouvrement, ou qu'il n'y en a pas",
                            MANQUANT, "EN 1993-1-8 §4.11", court=f"{d['nom']} : cordon long, recouvrement ? (§4.11)"))
    return out


def efforts_nuls(efforts) -> List[Dict]:
    """Aucun effort saisi : le calcul tourne, mais ne vérifie rien — la donnée manque."""
    vals = (efforts.N, efforts.Vx, efforts.Vy, efforts.Mx, efforts.My, efforts.Mz)
    if any(abs(v) > 0.0 for v in vals):
        return []
    return [controle(DONNEES, "efforts", "aucun effort saisi : rien n'est vérifié", MANQUANT)]


# ------------------------------------------------------------------ portée
_HORS = {"C1": "les plats assemblés", "C2": "la pièce debout et son support", "C3": "la console et son support",
         "C4": "le gousset et son support", "C5": "le profilé, la platine, ses ancrages et leur support",
         "C6": "le tube, la platine, les ancrages et leur support", "C7": "les plats, hors de la section soudée",
         "C8": "les pièces assemblées et leur support"}


def portee(config: str, pleine: bool = False) -> str:
    """La phrase de PORTÉE : le composant vérifié, ce qui est hors de ce calcul (une phrase, pas une réserve)."""
    quoi = "les cordons et la section soudée à pleine pénétration" if pleine else "les cordons (leur gorge)"
    return f"Vérifié ici : {quoi}. Hors de ce calcul : {_HORS.get(config, 'les pièces assemblées et leur support')}."


# ------------------------------------------------------------------ la borne de bonne pratique de la gorge
def epaisseur_jointe(config: str, params: Dict, pieces: Dict, chaine: str, profil: Optional[Dict] = None) -> Optional[float]:
    """La plus mince des deux pièces que la chaîne ``chaine`` assemble (mm) ; None quand une épaisseur manque (cordons
    libres sans t_A ni t_B) ou pour une soudure bout à bout (C7). Un profilé sur platine (C5) : la semelle t_f pour les
    cordons de semelle, l'âme t_w pour ceux de l'âme (``profil`` : sa fiche du catalogue). Des cordons libres : t_A, t_B et
    l'épaisseur que porte l'élément (``t`` : l'âme d'un C5 « personnalisé », dont t_B est la paroi la plus épaisse) — jamais son nom,
    que l'utilisateur change."""
    pieces = pieces or {}
    # la paroi du profilé que la chaîne soude, d'après le mot qui commence son nom
    paroi = next(((profil or {}).get(k) for mot, k in (("semelle", "tf"), ("âme", "tw")) if chaine.startswith(mot)), None)
    if config == "C7":
        return None
    if config == "C5" and paroi:
        return min(float(paroi), float(params.get("tp", 15.0)))
    if config == "C6":
        t, tp = pieces.get("t_min"), pieces.get("tp")
        return min(float(t), float(tp)) if t and tp else (float(t) if t else None)
    if config == "C8":
        nom = chaine.split(" · tronçon ")[0]
        pieces_t = [t for t in (LB._lire_t(params.get(k)) for k in ("tA", "tB")) if t is not None]
        siens = [t for t in (LB._lire_t(el.get("t")) for el in LB.elements_c8(params) if nom in (el["nom"], el.get("passe"))) if t is not None]
        return min(pieces_t + siens) if len(pieces_t) == 2 else None
    t = pieces.get("t_min")
    return float(t) if t else None


def gorge_max(t: Optional[float]) -> Optional[float]:
    """La gorge la plus grande que le sélecteur PROPOSE sur une pièce d'épaisseur t (``BORNE_GORGE``) ; None sans t."""
    return None if not t else K_GORGE_MAX * float(t)
