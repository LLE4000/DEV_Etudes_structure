# -*- coding: utf-8 -*-
"""Fondations de grues — les ÉCARTS trouvés en relisant les classeurs (``docs/beton/FONDATIONS_GRUE_ETUDE.md`` § 5).

Le module reproduit les classeurs TELS QU'ILS SONT (``classeur.py``), sauf le moment maximal, publié exact (décision du
bureau du 16/12/2026) : E8 donne alors la valeur du classeur pour comparaison. Ce fichier ne corrige rien : pour la
fondation calculée, il dit où une formule du classeur s'écarte de ce que la statique ou sa propre logique donnent, avec
les deux chiffres, pour que le bureau tranche. Chaque écart :

    {"code": "E1", "gravite": "non_conservatif" | "conservatif" | "incoherence" | "manque" | "limite",
     "bloc": le groupe de résultats concerné (« horizontal », « pieux », « poutre »…),
     "cellule": la cellule du classeur, "titre": une ligne, "message": la phrase complète,
     "effet": ce que la valeur redémontrée change, en une phrase (vide : rien) — la note n'imprime que le titre, les deux valeurs et
     cet effet ; la phrase complète se lit à l'écran (01/01/2027, le propriétaire : « raccourcir les longs textes »),
     "classeur": la valeur du classeur, "redemontre": la valeur redémontrée, "unite": …,
     "change_verdict": True si la valeur redémontrée ferait changer l'état de la vérification}

« change_verdict » compare des ÉTATS (audit du 28/11/2026, FG-07 et FGE-05) : l'état que le classeur donne, et celui
que la MÊME règle du classeur donnerait avec la valeur redémontrée — jamais un simple seuil (un état déjà « PAS OK » qui
le reste ne « change » pas).

Un écart n'apparaît que s'il a un EFFET sur la fondation calculée (ou s'il manque une vérification). Bibliothèque
standard seulement.
"""
import math

from acier import ecriture as EC
from acier import formats as FMT

from . import classeur as K
from . import donnees as D
from . import entree as E
from . import lits as LI
from . import nombres as N
from . import statique as S

NON_CONSERVATIF, CONSERVATIF, INCOHERENCE, MANQUE, LIMITE = "non_conservatif", "conservatif", "incoherence", "manque", "limite"
LIBELLES_GRAVITE = {NON_CONSERVATIF: "non conservatif", CONSERVATIF: "conservatif", INCOHERENCE: "incohérence",
                    MANQUE: "vérification absente", LIMITE: "limite du classeur"}
SEUIL = 1e-9                     # en deçà, deux valeurs sont tenues pour égales (bruit du calcul flottant)
X_MAX_TABLEAU = (K.N_X - 1) * K.PAS_X     # 10,5 m : fin des grands tableaux de BASE


def _n(x: float, nd: int = 1) -> str:
    """Un nombre à la française pour un message : ``nd`` décimales, virgule, les milliers à l'espace fine (« 1 043,5 kN »,
    comme les tableaux de la note — reliquat 16), le signe « − » (l'écrivain du moteur, ``acier.ecriture.saisie``)."""
    return EC.saisie(x, nd, nd)


def _ecart(code, gravite, bloc, cellule, titre, message, classeur=None, redemontre=None, unite="", change=False, saisie=None, effet=""):
    """Un écart ; « saisie » (lot DH, étape 4, K5.3c) NOMME la valeur qui EST une saisie (« classeur » : la part de V
    saisie de E6, le pas choisi de E15), que l'écran et la note écrivent telle que saisie."""
    return {"code": code, "gravite": gravite, "bloc": bloc, "cellule": cellule, "titre": titre, "message": message,
            "effet": effet.strip(), "classeur": classeur, "redemontre": redemontre, "unite": unite, "change_verdict": bool(change),
            "saisie": saisie}


def _differe(a: float, b: float) -> bool:
    return abs(a - b) > SEUIL * max(abs(a), abs(b), 1.0)


# ------------------------------------------------------------------ les états refaits (« change le verdict »)
NOMS_PIECE = {"support": "poutre support", "semelle": "semelle", "renfort": "renfort au pieu", "poutre": "poutre",
              "secondaire": "poutre secondaire", "primaire": "poutre primaire"}
NOMS_POSTE = {"hauteur": "hauteur", "inf": "armatures inf.", "sup": "armatures sup.", "etriers": "étriers",
              "etriers_centre": "étriers du centre", "tau_zone": "zone de cisaillement"}


def _nom_etat(cle: str) -> str:
    """« etat.semelle.inf » → « semelle · armatures inf. » ; « etat.pieux » → « pieu »."""
    parts = cle.split(".")
    if len(parts) == 2:
        return {"pieux": "pieu", "perfos": "perfos"}.get(parts[1], parts[1])
    return f"{NOMS_PIECE.get(parts[1], parts[1])} · {NOMS_POSTE.get(parts[2], parts[2])}"


def _changements(r: K.Releve, etats: dict) -> list:
    """[(clé, état du classeur, état refait)] pour chaque état qui change."""
    return [(k, r[k], v) for k, v in etats.items() if v != r[k]]


def _dire(changements: list) -> str:
    """« Ce qui change : pieu OK → LIMITE. » (vide si rien ne change)."""
    if not changements:
        return ""
    return " Ce qui change : " + " ; ".join(f"{_nom_etat(k)} {a} → {b}" for k, a, b in changements) + "."


# l'espace insécable des phrases de E8 : entre un nombre et son unité, devant « : » et « ; » — la note coupe ses lignes
# aux espaces ordinaires, et une fin de ligne n'y sépare plus une valeur de son unité (garde des coupures des notes)
_NB = "\u00a0"

# (lot DH, étape 4, reliquat 21 — décision du bureau du 19/12/2026) un SYMBOLE et son INDICE s'écrivent d'un tenant : une
# fin de ligne séparait « R » de « max » (« sa réaction R ⏎ max = 516,5 kN »). Une constante par symbole, l'espace
# insécable entre eux ; tests/test_saisies_beton.py replie chaque message et exige qu'aucune ligne n'y coupe.
R_MAX, RA_MAX, RB_MAX = f"R{_NB}max", f"RA{_NB}max", f"RB{_NB}max"
M_MAX, M_MAX_EQ, V_MAX = f"M{_NB}max", f"M{_NB}max{_NB}éq", f"V{_NB}max"
OMEGA_INF, OMEGA_ETRIERS = f"Ω{_NB}inf", f"Ω{_NB}étriers"
SYMBOLES = (R_MAX, RA_MAX, RB_MAX, M_MAX, M_MAX_EQ, V_MAX, OMEGA_INF, OMEGA_ETRIERS)

# les états de la flexion de la poutre support, que le moment maximal publié (exact) décide (classeur.py)
ETATS_FLEXION_SUPPORT = ("etat.support.hauteur", "etat.support.inf", "etat.support.sup")


def _dire_classeur(differents: list) -> str:
    """« Poutre support · armatures inf. : le classeur dirait OK ; publié : LIMITE. » pour chaque état publié (sur le
    maximum exact) que le classeur, sur son maximum lu au pas de son tableau, ne donne pas — [(clé, état du classeur,
    état publié)] ; vide s'il n'y en a pas. Insécables devant « : » et « ; »."""
    return "".join(f" {_nom_etat(k)[:1].upper()}{_nom_etat(k)[1:]}{_NB}: le classeur dirait {a}{_NB}; publié{_NB}: {b}."
                   for k, a, b in differents)


def _flexion_base(f: dict, r: K.Releve, piece: str, M: float, M_eq: float, d: float):
    """Les états de flexion d'une pièce de la fiche BASE (« support » ou « semelle ») refaits avec un autre moment ou une
    autre hauteur utile, par les règles de la fiche : h calc sur M (C126, C172), Ω inf sur M éq (C128, C174 ; M éq = M
    pour la semelle), Ω sup = 25 % (C135, C180), états à 5 % près (G161 G165 G166, G197 G201 G202). Rend (Ω inf, états)."""
    omega = M_eq * 10 ** 6 / (r["materiaux.sigma_adm"] * 0.9 * d)
    h = math.sqrt(M * 10 ** 6 / (r["materiaux.mu"] * f[piece]["b"] * 10 * r["materiaux.sigma_b"]))
    return omega, {f"etat.{piece}.hauteur": K._etat3(d, h),
                   f"etat.{piece}.inf": K._etat3(r[f"section.{piece}.omega_inf_choisie"], omega),
                   f"etat.{piece}.sup": K._etat3(r[f"section.{piece}.omega_sup_choisie"], 0.25 * omega)}


def etats_renfort(f: dict, r: K.Releve, d: float, hA, hB, oA: float, oB: float, omega_e: float) -> dict:
    """Les trois états du « renforcement au droit du pieu » refaits avec d'autres valeurs, par les règles de la fiche :
    BASE G243 (hauteur, à 5 % près), G245 (brins horizontaux : « A VERIFIER » sous 95 %), G246 (étriers, à 5 % près) ;
    variantes G120/G122/G123 (VAR4) et G145/G147/G148 (VAR8), strictes. COPIE NOMMÉE des règles de ``classeur.py`` :
    ``tests/test_audit_fondation_grue.py`` exige qu'elle redonne les états du classeur sur ses propres valeurs."""
    oh, choisie = r["renfort.omega_brins_horizontaux"], r["renfort.omega_etriers_choisie"]
    deux = K._sup(d, hA) and K._sup(d, hB)
    if f["type"] == E.SEMELLES8:
        return {"etat.renfort.hauteur": K.OK if deux else (
                    K.LIMITE if (hA is not None and hB is not None and d > 0.95 * hA and d > 0.95 * hB) else K.PAS_OK),
                "etat.renfort.sup": K.OK if (oh > oA and oh > oB) else (
                    K.LIMITE if (oh > 0.95 * oA and oh > 0.95 * oB) else K.A_VERIFIER),
                "etat.renfort.etriers": K._etat3(choisie, omega_e)}
    return {"etat.renfort.hauteur": K._etat2(deux), "etat.renfort.sup": K._etat2(oh > oA and oh > oB),
            "etat.renfort.etriers": K._etat2(choisie > omega_e)}


# ------------------------------------------------------------------ écarts communs aux deux variantes
def _horizontal_variantes(f: dict, r: K.Releve, cellule: str) -> list:
    """E1 — =MAX(Hhs/3;Hs/3+M/2/L/100) avec L en cm : le terme du moment est divisé par 100·L(cm) au lieu de L(m)."""
    ch, L = f["charges"], f["chassis"] / 100
    H = r["horizontal.H_pied"]
    diagonale = max(ch["H_hs"] / 3, ch["H_s"] / 3 + ch["M_s"] / (2 * L / math.sin(math.radians(45))))
    cote = max(ch["H_hs"] / 3, ch["H_s"] / 3 + ch["M_s"] / (2 * L))
    if not (_differe(H, diagonale) or _differe(H, cote)):
        return []
    choisi = r["horizontal.omega_perfos_choisie"]
    pire = max(diagonale, cote)
    change = _changements(r, {"etat.perfos": K._etat2(choisi > pire * 1000 / D.TAUX_PERFOS)})
    return [_ecart(
        "E1", NON_CONSERVATIF, "horizontal", cellule, "Effort horizontal par pied : le moment ne compte pas",
        f"La formule du classeur divise le moment par 100 × L (en cm) au lieu de L (en m) : son terme vaut "
        f"{_n(ch['M_s'] / 2 / f['chassis'] / 100, 4)} kN. Classeur : {_n(H)} kN. Avec la formule du classeur BASE "
        f"(bras = diagonale du châssis) : {_n(diagonale)} kN ; avec M / (2·L) : {_n(cote)} kN, soit "
        f"{N.resultat(pire * 1000 / D.TAUX_PERFOS, N.ND_SECTION)} mm² de perfos au lieu de "
        f"{N.resultat(r['horizontal.omega_perfos'], N.ND_SECTION)} "
        f"(choisi : {N.resultat(choisi, N.ND_SECTION)} mm²).",
        H, {"diagonale": diagonale, "cote": cote}, "kN", change=bool(change), effet=_dire(change))]


def _seuil_tau(f: dict, r: K.Releve, cles_cellules) -> list:
    """E2 — le seuil « 0,56 » est écrit en dur : il vaut 0,016·R'wk en C30/37 seulement."""
    seuil = 0.016 * D.RWK[f["beton"]]
    if not _differe(seuil, D.TAU_SEUIL_EN_DUR):
        return []
    out = []
    for cle, cellule, bloc in cles_cellules:
        tau = r[cle]
        change = (tau < D.TAU_SEUIL_EN_DUR) != (tau < seuil)
        out.append(_ecart(
            "E2", NON_CONSERVATIF if seuil < D.TAU_SEUIL_EN_DUR else CONSERVATIF, bloc, cellule,
            "Seuil de cisaillement écrit en dur",
            f"Le classeur compare τ = {_n(tau, 2)} N/mm² à 0,56 (0,016 × 35, le béton C30/37). Pour le {f['beton']}, "
            f"0,016 × R'wk = {_n(seuil, 2)} N/mm²" + (" : la conclusion change." if change else "."),
            D.TAU_SEUIL_EN_DUR, seuil, "N/mm²", change, effet="La conclusion du cisaillement change." if change else ""))
    return out


def _moment_sous_charge(r: K.Releve, poutres: dict, cle_M: str, cellule: str, bloc: str, cle_omega: str,
                        cle_choisi: str, cle_etat: str, d: float, sigma: float) -> list:
    """E16 — CAS B : le classeur prend le moment SOUS LA CHARGE (RA·e − pp·e²/2) ; si l'effort tranchant ne change pas
    de signe sous la charge, le maximum est plus loin dans la travée. Avec e = 0 (pied au droit du pieu), le moment du
    classeur est nul : l'écart le dit sans pourcentage (audit du 28/11/2026, FG-01 : la division par zéro faisait
    tomber toute la note)."""
    exact = poutres["B"].extremes()["M_max"]
    M = r[cle_M]
    if exact["valeur"] <= M * (1 + 1e-6):
        return []
    omega = exact["valeur"] * 10 ** 6 / (sigma * 0.9 * d)
    ecart = f"+{_n(100 * (exact['valeur'] / M - 1))} %" if M > 0 else "le classeur retient 0 : pied au droit du pieu, e = 0"
    ch = _changements(r, {cle_etat: K._etat2(r[cle_choisi] > omega)})
    return [_ecart(
        "E16", NON_CONSERVATIF, bloc, cellule, "Moment maximal pris sous la charge",
        f"En CAS B le classeur prend le moment sous le pied de la grue : {N.resultat(M, N.ND_MOMENT)} kN·m. L'effort "
        f"tranchant y reste positif (le poids propre continue de charger la travée) : le maximum est "
        f"{N.resultat(exact['valeur'], N.ND_MOMENT)} kN·m, {N.metres(exact['x'] - poutres['B'].xa)} m après l'appui "
        f"({ecart}), soit {OMEGA_INF} = {N.resultat(omega, N.ND_SECTION)} mm² au lieu de "
        f"{N.resultat(r[cle_omega], N.ND_SECTION)} (choisi : {N.resultat(r[cle_choisi], N.ND_SECTION)} mm²).",
        M, exact["valeur"], "kN·m", change=bool(ch), effet=_dire(ch))]


def _soulevement(r: K.Releve, cle: str, cellule: str, bloc: str, nom: str) -> list:
    """E5 — une réaction d'appui négative (soulèvement) que le classeur ne signale pas."""
    RB = r[cle]
    if RB >= 0:
        return []
    return [_ecart("E5", LIMITE, bloc, cellule, "Appui soulevé",
                   f"{nom} : RB = {_n(RB)} kN en CAS A. L'appui opposé à la charge se soulève ; le classeur ne le "
                   f"signale pas et ne vérifie pas que la poutre y est tenue.", RB, None, "kN")]


CELLULES_ESSAI = {k: "" for k in ("P", "p1", "p2a", "p2b", "M_A", "M_B", "h_A", "h_B", "d", "om_A", "om_B", "s_h_A", "s_h_B")}


def _renfort_sur_reaction(f: dict, r: K.Releve, reaction: float, cel_reaction: str, cel_P: str, b: float) -> list:
    """E18 (audit du 28/11/2026, FG-06) — le « renforcement au droit du pieu » est calculé avec P = V max (la cellule
    « sollicitation pieu ») ; or la console qu'il modélise (p1 = P/b, p2 = P/D, ``classeur._renfort_pieu``) et les
    suspentes (Ω = P/σ) portent l'effort que la poutre TRANSMET au pieu, sa réaction R max, plus grande que V max du
    poids propre en porte-à-faux. Même origine que E3. Le calcul du classeur est rejoué tel quel avec P = R max (même
    fonction, aucune formule recopiée) ; τ au droit du pieu reste sur V (un cisaillement de poutre)."""
    P_cl = r["renfort.P"]
    if not _differe(P_cl, reaction):
        return []
    m = D.materiaux(f["beton"], f["acier"])
    rr = K.Releve()
    K._renfort_pieu(rr, reaction, b, f["pieux"]["D"], r["renfort.d"], m, CELLULES_ESSAI)
    omega_e = reaction * 10 ** 3 / m["sigma_adm"]
    etats = etats_renfort(f, r, r["renfort.d"], rr["renfort.h_calc_A"], rr["renfort.h_calc_B"], rr["renfort.omega_sup_A"],
                          rr["renfort.omega_sup_B"], omega_e)
    ch = _changements(r, etats)
    return [_ecart(
        "E18", NON_CONSERVATIF, "renfort", cel_P, f"Renfort au pieu calculé sur {V_MAX}, pas sur la réaction du pieu",
        f"Le classeur prend pour sollicitation du pieu P = {V_MAX} = {_n(P_cl)} kN ; la poutre transmet au pieu sa "
        f"réaction {R_MAX} = {_n(reaction)} kN (+{_n(100 * (reaction / P_cl - 1))} %). Avec {R_MAX} : "
        f"moments au droit du pieu {_n(rr['renfort.M_A'], 2)} kN·m (CAS A) et {_n(rr['renfort.M_B'], 2)} kN·m (CAS B), "
        f"{OMEGA_ETRIERS} = {N.resultat(omega_e, N.ND_SECTION)} mm² au lieu de "
        f"{N.resultat(r['renfort.omega_etriers'], N.ND_SECTION)} "
        f"(choisi : {N.resultat(r['renfort.omega_etriers_choisie'], N.ND_SECTION)} mm²)."
        + _dire(ch), P_cl, reaction, "kN", change=bool(ch), effet=_dire(ch))]


# ------------------------------------------------------------------ par schéma
def _cadre4(f: dict, r: K.Releve) -> list:
    out = _horizontal_variantes(f, r, "C130")
    out += _seuil_tau(f, r, (("section.poutre.tau", "F63", "poutre"), ("renfort.tau", "F112", "renfort")))
    L, e = f["chassis"] / 100, f["e"] / 100
    poutres = S.poutre_un_pied(L, e, f["charges"]["P"], r["pp.poutre"])
    out += _moment_sous_charge(r, poutres, "poutre.cas_B.M_max", "G37", "poutre", "section.poutre.omega_inf",
                               "section.poutre.omega_inf_choisie", "etat.poutre.inf", r["section.poutre.d"],
                               r["materiaux.sigma_adm"])
    out += _soulevement(r, "poutre.cas_A.RB", "C35", "poutre", "Poutre")
    out += _renfort_sur_reaction(f, r, r["poutre.dim.R_max"], "C43", "C94", f["poutre"]["b"])
    part = f["poutre"]["part_V"]
    if part != 100:
        out.append(_ecart(
            "E6", INCOHERENCE, "poutre", "C63 / C66", "τ et étriers ne parlent pas du même effort",
            f"τ est calculé sur {EC.saisie(part)} % de {V_MAX} ({_n(r['poutre.dim.V_max'] * part / 100)} kN), les étriers à "
            f"l'appui sur 100 % ({_n(r['poutre.dim.V_max'])} kN). Dans la variante 8 pieux, la même part s'applique "
            f"aux deux.", part, 100.0, "%", saisie="classeur"))
    return out


def _diagonales8(f: dict, r: K.Releve) -> list:
    out = _horizontal_variantes(f, r, "C155")
    out += _seuil_tau(f, r, (("section.secondaire.tau", "F78", "secondaire"), ("section.primaire.tau", "F103", "primaire"),
                             ("renfort.tau", "F137", "renfort")))
    L, e = f["chassis"] / 100, f["e_secondaire"] / 100
    poutres = S.poutre_un_pied(L, e, f["charges"]["P"], r["pp.secondaire"])
    out += _moment_sous_charge(r, poutres, "secondaire.cas_B.M_max", "G39", "secondaire", "section.secondaire.omega_inf",
                               "section.secondaire.omega_inf_choisie", "etat.secondaire.inf", r["section.secondaire.d"],
                               r["materiaux.sigma_adm"])
    out += _soulevement(r, "secondaire.cas_A.RB", "C37", "secondaire", "Poutre secondaire")
    out += _renfort_sur_reaction(f, r, r["primaire.dim.R_max"], "C62", "C119", f["primaire"]["b"])
    out.append(_ecart(
        "E4", MANQUE, "pieux", "C62", "Capacité des pieux non vérifiée",
        f"Le classeur calcule la réaction maximale d'un pieu ({R_MAX} de la poutre primaire = "
        f"{_n(r['primaire.dim.R_max'])} kN, soit {_n(r['primaire.dim.R_max'] / 10)} T) mais ne la compare à aucune "
        f"capacité portante.", r["primaire.dim.R_max"], None, "kN"))
    return out


def _semelles8(f: dict, r: K.Releve) -> list:
    out = _seuil_tau(f, r, (("renfort.tau", "F231", "renfort"),))
    # E3 — le pieu vérifié avec V max de la semelle au lieu de sa réaction R max
    V, R, cap = r["semelle.dim.V_max"], r["semelle.dim.R_max"], f["pieux"]["capacite"]
    if _differe(V, R):
        def etat(t):
            return K.OK if t * K.MARGES_PIEU[0] < cap else (K.LIMITE if t * K.MARGES_PIEU[1] < cap else K.PAS_OK)
        e_r = etat(R / 10)
        ch = _changements(r, {"etat.pieux": e_r})
        out.append(_ecart(
            "E3", NON_CONSERVATIF, "pieux", "C222", "Pieu vérifié sur l'effort tranchant, pas sur sa réaction",
            f"Le classeur compare à la capacité {V_MAX} de la semelle / 10 = {_n(V / 10)} T (effort tranchant au nu "
            f"intérieur du pieu). La réaction du pieu, {R_MAX} = {_n(R)} kN soit {_n(R / 10)} T, est calculée et "
            f"n'est pas utilisée. Avec {R_MAX} : état « {e_r} » (capacité {EC.saisie(cap)} T).",
            V / 10, R / 10, "T", change=bool(ch), effet=_dire(ch)))
    # E18 — le renfort au droit du pieu, de même, sur V max et non sur R max (C209 = C121)
    out += _renfort_sur_reaction(f, r, R, "C119", "C209", f["semelle"]["b"])
    # E7 — bras des étriers : d − enrobage au lieu de la hauteur de l'étrier calculée à côté
    for cle, h_cle, cellule, bloc, nom, pas_cle in (
            ("section.support.pas_centre", "section.support.hauteur_etrier_centre", "C152", "support",
             "étriers de la partie centrale", "support/etriers_centre/pas"),
            ("section.semelle.pas", "section.semelle.hauteur_etrier", "C189", "semelle", "étriers de la semelle",
             "semelle/etriers/pas")):
        d = r["section.support.d" if bloc == "support" else "section.semelle.d"]
        z, h = d - f["enrobage"], r[h_cle]
        if _differe(z, h):
            pas = r[cle] * h / z
            out.append(_ecart(
                "E7", CONSERVATIF if h > z else NON_CONSERVATIF, bloc, cellule, "Bras de levier des étriers",
                f"Le pas des {nom} est calculé avec d − enrobage = {N.exacte(z)} mm ; la « hauteur de calcul des "
                f"étriers » affichée à côté ({_n(h, 0)} mm) n'entre pas dans la formule, alors que les étriers des "
                f"extrémités l'utilisent. Avec elle : {_n(pas, 0)} mm au lieu de {_n(r[cle], 0)} mm "
                f"(choisi : {EC.saisie(E.lire(f, pas_cle))} mm).", r[cle], pas, "mm"))
    # E15 — le « Check : pas choisi ≤ hauteur étrier » n'est qu'un texte
    pas_c, h_c = f["support"]["etriers_centre"]["pas"], r["section.support.hauteur_etrier_centre"]
    if pas_c > h_c:
        out.append(_ecart(
            "E15", LIMITE, "support", "G152", "Pas des étriers centraux supérieur à leur hauteur",
            f"Pas choisi en partie centrale : {EC.saisie(pas_c)} mm, hauteur de l'étrier : {FMT.f_ecart(h_c, pas_c)} mm. Le classeur "
            f"l'écrit en rouge (« Check : pas choisi ≤ hauteur étrier ? ») sans changer l'état de la vérification.",
            pas_c, h_c, "mm", saisie="classeur"))
    # E9 — hauteur calculée sur M max alors que Ω inf est calculée sur M max éq
    M, Meq = r["support.dim.M_max"], r["support.dim.M_max_eq"]
    if _differe(M, Meq):
        h_eq = math.sqrt(Meq * 10 ** 6 / (r["materiaux.mu"] * f["support"]["b"] * 10 * r["materiaux.sigma_b"]))
        ch = _changements(r, {"etat.support.hauteur": K._etat3(r["section.support.d"], h_eq)})
        out.append(_ecart(
            "E9", NON_CONSERVATIF, "support", "C126", "Hauteur calculée sans le moment horizontal",
            f"La hauteur calculée de la poutre support utilise {M_MAX} = {N.resultat(M, N.ND_MOMENT)} kN·m alors que "
            f"{OMEGA_INF} utilise {M_MAX_EQ} = {N.resultat(Meq, N.ND_MOMENT)} kN·m (avec l'effet de H). Avec "
            f"{M_MAX_EQ} : {N.resultat(h_eq, 0)} mm au lieu de {N.resultat(r['section.support.h_calc'], 0)} mm "
            f"(hauteur utile : {N.exacte(r['section.support.d'])} mm).",
            r["section.support.h_calc"], h_eq, "mm", change=bool(ch), effet=_dire(ch)))
    # E8 — le classeur lit le maximum sur un tableau : 5 cm (poutre support, C94), 1 % de la zone chargée (semelle, C115),
    # tableaux arrêtés à 10,5 m. Décision du bureau du 16/12/2026 : le module PUBLIE le maximum exact (classeur.py) ;
    # l'écart donne la valeur du classeur pour comparaison et, pour la poutre support, les états que le classeur dirait
    # quand ils ne sont pas ceux publiés (la flexion refaite par les règles du classeur sur ses propres valeurs : les
    # clés « classeur. » du relevé). Il ne « change » plus le verdict : le verdict publié EST celui du maximum exact.
    M_cl, M = r["classeur.support.dim.M_max"], r["support.dim.M_max"]
    dit = _dire_classeur([(k, r["classeur." + k], r[k]) for k in ETATS_FLEXION_SUPPORT if r["classeur." + k] != r[k]])
    if M > M_cl * (1 + 1e-4):
        out.append(_ecart(
            "E8", NON_CONSERVATIF, "support", "C94", "Moment maximal lu tous les 5 cm",
            f"Le classeur prend le plus grand M(x) d'un tableau au pas de 5{_NB}cm{_NB}: {_n(M_cl, 2)}{_NB}kN·m. Le "
            f"maximum publié est le maximum exact, {_n(M, 2)}{_NB}kN·m (+{_n(100 * (M / M_cl - 1), 2)}{_NB}%){_NB}: le pied "
            f"de la grue ne tombe pas sur un point du tableau." + dit, M_cl, M, "kN·m", effet=dit))
    L_max = max(t["geometrie"]["L"] for t in r.tableaux.values())
    if L_max > X_MAX_TABLEAU:
        out.append(_ecart(
            "E8", NON_CONSERVATIF, "support", "A246", "Poutre plus longue que le tableau du classeur",
            f"La portée atteint {_n(L_max, 2)}{_NB}m{_NB}; les tableaux du classeur s'arrêtent à x{_NB}={_NB}"
            f"{_n(X_MAX_TABLEAU)}{_NB}m{_NB}: le classeur ne lit pas le moment au-delà{_NB}; le maximum publié est exact "
            f"sur toute la portée." + dit,
            X_MAX_TABLEAU, L_max, "m", effet=dit))
    Ma, Ma_cl = r["semelle.cas_A.M_max"], r["classeur.semelle.cas_A.M_max"]
    if Ma > Ma_cl * (1 + 1e-4):
        # (la semelle reste dimensionnée sur le CAS B, C120 = G115, règle du classeur : le CAS A exact ne compte que s'il
        #  le dépasse — ce que l'écart dit, sans le corriger)
        Ms = max(Ma, r["semelle.dim.M_max"])
        ch = _changements(r, _flexion_base(f, r, "semelle", Ms, Ms, r["section.semelle.d"])[1]) \
            if Ms > r["semelle.dim.M_max"] else []
        out.append(_ecart(
            "E8", NON_CONSERVATIF, "semelle", "C115", "Moment de la semelle lu en 101 points",
            f"CAS A de la semelle{_NB}: {_n(Ma_cl, 2)}{_NB}kN·m au tableau du classeur, {_n(Ma, 2)}{_NB}kN·m exact "
            f"(publié)."
            + _dire(ch), Ma_cl, Ma, "kN·m", change=bool(ch), effet=_dire(ch)))
    # E10 — la semelle n'est calculée qu'avec RA,max ; « change le verdict » : la fiche refaite a ↔ b (la poutre
    # retournée : son RA,max est le RB,max de celle-ci), états de la semelle, du pieu et du renfort comparés
    RA, RB = r["support.dim.RA_max"], r["support.dim.RB_max"]
    if f["cote_b"] == E.COTE_SEMELLES and RB > RA * (1 + 1e-9):
        rb = K.semelles8(dict(f, dist_a=f["dist_b"], dist_b=f["dist_a"]))
        ch = _changements(r, {k: rb[k] for k in r if k == "etat.pieux" or k.startswith(("etat.semelle.", "etat.renfort."))})
        out.append(_ecart(
            "E10", NON_CONSERVATIF, "semelle", "C104", "Semelle du côté b plus chargée",
            f"La semelle est calculée avec {RA_MAX} = {_n(RA)} kN. Avec quatre semelles, celle du côté b reçoit "
            f"{RB_MAX} = {_n(RB)} kN (+{_n(100 * (RB / RA - 1))} %), que le classeur réserve à la paroi de pieux sécants. "
            f"Avec {RB_MAX} : pieu {_n(rb['pieux.sollicitation_T'], 2)} T, état « {rb['etat.pieux']} »." + _dire(ch),
            RA, RB, "kN", change=bool(ch), effet=_dire(ch)))
    # E17 (audit du 28/11/2026, FG-04) — le plan met le second groupe de barres inférieures en 2ᵉ lit ; le classeur le
    # compte dans le 1ᵉʳ (d = h − c − Ø étrier − max(Ø₁ ; Ø₂)/2). Les états qui dépendent de d, refaits au centre de
    # gravité des deux lits : hauteur, armatures, étriers (pas en d − c), zone de τ ; pour la semelle, le renfort au
    # droit du pieu (G224 = G172).
    su = f["support"]
    for piece, cel, d_et, M_, M_eq, cle_pas, cle_et in (
            ("support", "G126", max(su["etriers_extremites"]["d"], su["etriers_centre"]["d"]), r["support.dim.M_max"],
             r["support.dim.M_max_eq"], "section.support.pas_centre", "etriers_centre"),
            ("semelle", "G172", f["semelle"]["etriers"]["d"], r["semelle.dim.M_max"], r["semelle.dim.M_max"],
             "section.semelle.pas", "etriers")):
        g1, g2 = f[piece]["inf"]
        if not (g1["n"] > 0 and g2["n"] > 0):
            continue
        d, c = r[f"section.{piece}.d"], f["enrobage"]
        lits = LI.deux_lits(f[piece]["h"], c, d_et, g1, g2)
        dG = lits["dG"]
        omega, etats = _flexion_base(f, r, piece, M_, M_eq, dG)
        etats[f"etat.{piece}.{cle_et}"] = K._etat3_pas(E.lire(f, f"{piece}/{cle_et}/pas"), r[cle_pas] * (dG - c) / (d - c))
        etats[f"etat.{piece}.tau_zone"] = K._zone_tau(r[f"section.{piece}.tau"] * d / dG, r["materiaux.Rwk"])[1]
        if piece == "semelle":
            etats.update(etats_renfort(f, r, dG, r["renfort.h_calc_A"], r["renfort.h_calc_B"],
                                       r["renfort.omega_sup_A"] * d / dG, r["renfort.omega_sup_B"] * d / dG,
                                       r["renfort.omega_etriers"]))
        ch = _changements(r, etats)
        out.append(_ecart(
            "E17", NON_CONSERVATIF, piece, cel, "Second groupe de barres en 2ᵉ lit sur le plan",
            f"Le plan (fichiers pour RBAR) dessine le second groupe, {g2['n']}Ø{g2['d']}, en 2ᵉ lit au-dessus du premier "
            f"({g1['n']}Ø{g1['d']}), à {_n(lits['s'], 0)} mm d'espacement libre (EN 1992-1-1 § 8.2(2), granulat de "
            f"{_n(LI.D_GRANULAT, 0)} mm supposé) ; le classeur compte les deux groupes dans un seul lit : d = {N.exacte(d)} mm. "
            f"Au centre de gravité des deux lits, d = {N.resultat(dG, N.ND_HAUTEUR)} mm : {OMEGA_INF} = {N.resultat(omega, N.ND_SECTION)} mm² "
            f"au lieu de {N.resultat(r[f'section.{piece}.omega_inf'], N.ND_SECTION)} "
            f"(choisi : {N.resultat(r[f'section.{piece}.omega_inf_choisie'], N.ND_SECTION)} mm²)."
            + _dire(ch), d, dG, "mm", change=bool(ch), effet=_dire(ch)))
    return out


_PAR_TYPE = {E.CADRE4: _cadre4, E.DIAGONALES8: _diagonales8, E.SEMELLES8: _semelles8}


def signaler(f: dict, r: K.Releve) -> list:
    """Les écarts qui touchent la fondation NORMALISÉE ``f``, dont ``r`` est le relevé (``classeur.FICHES``)."""
    return _PAR_TYPE[f["type"]](f, r)
