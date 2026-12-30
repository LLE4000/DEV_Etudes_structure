# -*- coding: utf-8 -*-
"""Rigidité du sol (api_web/sol.py) — LE CADRE DONNÉES : la fondation et sa méthode, les sondages et leurs couches, l'import
d'un essai, les options, la fiche mémo ; les textes d'aide de ces champs.
"""
import re
from typing import Dict, List, Optional, Tuple

from sol import cotes as CO
from sol import frottement as FR
from sol import qc_seul as Q
from sol import rigidite as R

from . import commun as C
from . import sol_essais as SE
from . import sol_mots as SM

AIDES_MODES = {
    "cpt": "Importer un essai (GEF, CSV, TXT, ou un tableau collé) ou saisir les couches : k est calculé par le tassement, "
           "encadré (les corrélations CPT divergent d'un facteur 2 à 4) et zoné, prêt à encoder dans SCIA.",
    "profil": "Saisir les couches depuis le terrain naturel, avec leur module OEDOMÉTRIQUE M. Choisir un type de sol préremplit "
              "les valeurs.",
    "rapide": "Si un tassement a déjà été calculé par le géotechnicien : k = q / w.",
    "theories": "Sol homogène. Sert à situer un ordre de grandeur, jamais à produire la valeur retenue.",
    "abaque": "Les coefficients tabulés sont des valeurs mesurées à la PLAQUE de 0,30 m ; la correction de taille de Terzaghi "
              "est appliquée pour la largeur choisie.",
    "plat": "Contact assimilé à une compression 1D : k = E / h<sub>c</sub>.",
}
MEMO = ("<b>Winkler</b> : q = k·w, donc k = q / w ; q en kPa, w en m, k en kN/m³ (1 MN/m³ = 1 000 kN/m³).<br>"
        "<b>k n'est pas une propriété du sol.</b> Sur un même terrain, il varie d'un facteur 5 à 10 entre une semelle isolée et un "
        "grand radier : il se calcule POUR une fondation donnée — c'est pourquoi la géométrie est demandée.<br>"
        "<b>Méthode</b> : Δσ(z) = q<sub>net</sub>·I(z) (Boussinesq/Newmark), puis w = Σ Δσ<sub>i</sub>·h<sub>i</sub> / M<sub>i</sub>, "
        "puis k = q<sub>net</sub> / w.<br>"
        "<b>M est le module OEDOMÉTRIQUE</b>, pas le module de Young : M = E(1 − ν) / [(1 + ν)(1 − 2ν)] ≈ 1,35·E pour ν = 0,3.<br>"
        "<b>Profondeur d'influence</b> : elle se calcule (Δσ ≤ 20 %·σ'<sub>v0</sub>), elle ne se décrète pas à 2B. Sous un radier de "
        "20 m, 2B = 40 m n'a aucun sens.<br>"
        "<b>Les deux bornes se calculent</b> : un k faible étale la charge, augmente les tassements et, sous une charge "
        "concentrée, les moments de flexion de la dalle ; un k élevé concentre les pressions sous les charges. D'où l'encadrement "
        "systématique, à passer dans les deux bornes.<br>"
        "<b>Rocher</b> : le CPT est en refus de pointe — caractériser par RQD/pressiomètre, jamais par une corrélation sur qc.")
# (03/12/2026) le texte disait « Les couches seront créées d'après qc seul » : l'écran n'en créait qu'UNE, de tout le
#  sondage, au qc moyen et sans module — sol/qc_seul.py les découpe désormais vraiment, et pose M = a·qc
SANS_FS = "Essai sans frottement (cône mécanique) : le module est tiré de la pointe, M = a × q<sub>c</sub>."
# (03/12/2026) un essai à frottement gardait le découpage de l'écran, sans coupe à l'assise ni contrôle : sol/frottement.py
AVEC_FS = ("Essai avec frottement : le sol est reconnu d'après q<sub>c</sub> et f<sub>s</sub> (Robertson) ; le module M en est "
           "tiré, entre deux bornes.")
ECART_ALERTE = 0.05      # au-delà de 5 % d'écart sur k avec le calcul mesure par mesure, les couches ne résument plus l'essai
AIDE_A = ("Module tiré de la pointe : M = a × qc. Les rapports de sondage belges prennent a = 1,5 pour les sables peu compacts et les "
          "couches faibles, 2,0 pour les sables compacts, 2,5 pour les couches raides surconsolidées, 0,5 à 0,7 pour l'argile "
          "organique et la tourbe. Avec 1,5, le tassement réel vaut environ 2/3 du tassement calculé : d'où la valeur haute 2,25.")
AIDE_COTE = ("En cote : l'assise est à UN niveau, chaque sondage garde la cote de son terrain, et sa profondeur d'assise en découle "
             "(terrain − assise). À préférer dès que les sondages ne partent pas du même niveau. La nappe reste une profondeur sous "
             "chaque terrain.")
AIDE_IMPORT = ("Les valeurs sont lues, jamais estimées. Le plus simple : copier les colonnes dans le classeur du laboratoire, titres "
               "compris, et les coller ici (profondeur ; qc ; fs s'il existe) — le tableau belge « profondeur, cote, qc, effort total » "
               "est reconnu. L'unité écrite est convertie (MPa, kPa, bar, kg/cm²…) ; sans unité, qc est pris en MPa et fs en kPa. "
               "Fichiers : GEF (format d'échange belge/néerlandais), CSV, TXT. Un PDF ne se lit pas ici (un scan ou une photo ne "
               "contient aucune donnée lisible) : en recopier les valeurs.")
AIDE_COUCHES = ("Saisir tout le profil depuis la surface : le niveau d'assise est appliqué par le calcul, il ne faut pas retirer les "
                "couches supérieures à la main. M est le module OEDOMÉTRIQUE (déformation latérale empêchée) : c'est lui qui entre "
                "dans le tassement, pas le module de Young E — M = E(1 − ν) / ((1 + ν)(1 − 2ν)), soit ≈ 1,35·E pour ν = 0,3. "
                "γ sert au poids des terres σ'v0, donc à la profondeur d'influence.")
AIDE_SONDAGES = "Plusieurs sondages sous une même fondation : le résultat les enveloppe et zone la dalle."


# ------------------------------------------------------------------ le cadre Données
def _bornes(cle: str) -> Dict:
    lo, hi = R.BORNES.get(cle, (None, None))
    return {"mini": lo, "maxi": hi}


def _n(chemin: List, valeur, unite: str, cle: str, dec: int = 3) -> str:
    return C.num(chemin, valeur, unite, dec=dec, **_bornes(cle))


def _champs_mode(f: Dict) -> Tuple[str, str]:
    """Les champs des modes 3 à 6 (ceux de l'écran Streamlit) et leur résumé."""
    m, L = f["mode"], C.ligne
    if m == "rapide":
        x = f["rapide"]
        return (L("pression", _n(["rapide", "q"], x["q"], "kPa", "rapide.q"), "q")
                + L("tassement", _n(["rapide", "w"], x["w"], "mm", "rapide.w"), "w",
                    "Valable si w provient d'un vrai calcul de tassement, pour cette fondation et cette charge."),
                f"q {C.nb(x['q'])} kPa · w {C.nb(x['w'])} mm")
    if m == "theories":
        x = f["theories"]
        return (L("module de Young", _n(["theories", "E"], x["E"], "MPa", "theories.E"), "E",
                  "Sol homogène de 60 m, q = 150 kPa (pression brute), assise au terrain naturel, critère 20 %.")
                + L("largeur", _n(["theories", "B"], x["B"], "m", "theories.B"), "B")
                + L("longueur", _n(["theories", "L"], x["L"], "m", "theories.L"), "L")
                + L("coefficient de Poisson", _n(["theories", "nu"], x["nu"], "", "theories.nu"), "ν"),
                f"E {C.nb(x['E'])} MPa · {C.nb(x['B'])} × {C.nb(x['L'])} m · ν {C.nb(x['nu'])}")
    if m == "abaque":
        x = f["abaque"]
        return (L("largeur de fondation", _n(["abaque", "B"], x["B"], "m", "abaque.B"), "B")
                + L("tassement de référence", _n(["abaque", "w_ref"], x["w_ref"], "mm", "abaque.w_ref"), "w<sub>réf</sub>",
                    "La dernière colonne de l'abaque donne la pression qui produit ce tassement."),
                f"B {C.nb(x['B'])} m · w<sub>réf</sub> {C.nb(x['w_ref'])} mm")
    x = f["plat"]
    corps = (L("largeur", _n(["plat", "B"], x["B"], "mm", "plat.B"), "B")
             + L("longueur", _n(["plat", "L"], x["L"], "mm", "plat.L"), "L")
             + L("hauteur mobilisée", _n(["plat", "alpha"], x["alpha"], "", "plat.alpha"), "α", "h_c = α·min(B, L)")
             + L("module du béton", _n(["plat", "E"], x["E"], "GPa", "plat.E"), "E<sub>c</sub>")
             + C.case(["plat", "mortier"], x["mortier"], "Lit de mortier"))
    if x["mortier"]:
        corps += (L("épaisseur du mortier", _n(["plat", "tg"], x["tg"], "mm", "plat.tg"), "t<sub>g</sub>")
                  + L("module du mortier", _n(["plat", "Eg"], x["Eg"], "GPa", "plat.Eg"), "E<sub>g</sub>"))
    return corps, f"{C.nb(x['B'])} × {C.nb(x['L'])} mm · α {C.nb(x['alpha'])}" + (" · mortier" if x["mortier"] else "")


def _methodes(f: Dict) -> List[Tuple[str, str]]:
    """Le menu « Méthode », TRIÉ (03/12/2026) : le calcul sur le terrain d'abord, sous UN libellé — « sondage CPT » et
    « profil saisi » demandent les mêmes données (le second ne se propose plus ; une note qui le porte le garde, et le
    lit) —, puis les quatre outils d'appoint, dits tels. Des libellés COURTS : le menu natif coupe sans rien dire ce qui
    dépasse sa colonne (184 px sur PC ; le harnais, filtre « sol », mesure chaque libellé aux trois formats)."""
    out = [("cpt", "Sondage CPT ou couches")]
    if f["mode"] == "profil":
        out.append(("profil", "Profil saisi à la main"))
    return out + [("rapide", "Outil · k = q / w"), ("theories", "Outil · comparer les théories"),
                  ("abaque", "Outil · abaque des sols"), ("plat", "Outil · plat en béton")]


def _avis_nette(f: Dict, res: Dict) -> str:
    """La fondation pèse MOINS que les terres enlevées — une dalle au fond d'un terrassement : en pression nette il ne
    reste rien à calculer, et le résultat dit « Calcul impossible ». Le dire là où l'on saisit, avec le geste qui en
    sort : la pression brute, qui rend une valeur BASSE de k (le sol, seulement rechargé, est plus raide qu'au premier
    chargement). '' hors de ce cas."""
    rs = res["resultats"]
    if not f["q_net"] or not rs or not all("pression nette nulle" in str(r["convergence"]) for r in rs):
        return ""
    p = res["parametres"]
    sv = max(SM.ST.contraintes_en_place(r["bas"], r["D"], p["nappe"])[0] for r in rs)
    return (C.message(f"La fondation pèse moins que les terres enlevées : q = {C.nb(p['q'])} kPa pour {C.fr(sv, 0)} kPa de terres à l'assise. "
                      "En pression nette, il ne reste rien à calculer : le sol est seulement rechargé. La pression brute donne une "
                      "valeur basse de k.", True)
            + '<button type="button" class="btn sm primary sol-brute" data-chemin="q_net" data-valeur="false">'
              f'{C.icon("check")}Calculer en pression brute</button>')


def _section_fondation(f: Dict, p: Optional[Dict], avis: str = "") -> str:
    """La rubrique 1 : la méthode (ce qu'elle fait : au survol de ⓘ), puis ce qu'elle demande — la semelle et sa charge
    (sondage, profil ; ``p`` : les paramètres relus par le moteur) ou les champs du mode (``p`` None). ``avis`` : ce qui
    empêche le calcul et se règle ici (``_avis_nette``)."""
    L = C.ligne
    corps = L("Méthode", C.choix(["mode"], f["mode"], _methodes(f)), aide=SM._sans_balises(AIDES_MODES[f["mode"]]), full=True)
    if p is None:
        champs, resume = _champs_mode(f)
        return C.section(1, "Fondation", f"{C.esc(SM.COURTS[f['mode']])} · {resume}", corps + champs, True, "fo")
    corps += avis
    corps += (L("largeur", _n(["B"], f["B"], "m", "B"), "B",
                "Petit côté de la zone chargée (B et L sont échangés si L < B). k dépend de la fondation : sans elle, le calcul n'a pas de sens.")
              + L("longueur", _n(["L"], f["L"], "m", "L"), "L")
              + _champs_assise(f)
              + L("pression ELS", _n(["q"], f["q"], "kPa", "q"), "q", "Pression de contact à l'ELS sous la fondation.")
              + C.case(["nappe_active"], f["nappe_active"], "Nappe"))
    if f["nappe_active"]:
        corps += L("nappe sous le TN", _n(["nappe"], f["nappe"], "m", "nappe"), "z<sub>w</sub>")
    if p["echange"]:
        corps += C.aide("B est le petit côté par convention : B et L ont été échangés pour le calcul.")
    # la position de référence SCIA : dans l'écran Streamlit, elle se choisit DANS le panneau des résultats (toujours
    # visible) ; le cadre Résultat du site n'a pas de champ, elle vient donc ici, dans la rubrique ouverte, et non dans les
    # options repliées
    corps += L("k SCIA", C.choix(["position"], f["position"], list(SM.ST.POSITIONS.items())), "",
               "La position de référence des valeurs à encoder dans SCIA (paramètres de sol C1z) : centre, milieu d'un côté ou angle. "
               "Le zonage de la dalle donne les quatre.", full=True)
    assise = f"assise {SM._c(f['cotes']['assise'])}" if f["cotes"]["actif"] else f"D {C.nb(f['D'])} m"
    resume = (f"{C.esc(SM.COURTS[f['mode']])} · {C.nb(f['B'])} × {C.nb(f['L'])} m · {assise} · q {C.nb(f['q'])} kPa"
              + (f" · nappe {C.nb(f['nappe'])} m" if f["nappe_active"] else ""))
    return C.section(1, "Fondation", resume, corps, True, "fo")


def _champs_assise(f: Dict) -> str:
    """L'assise de la fondation : sa PROFONDEUR sous le terrain naturel (celle de l'écran, commune à tous les sondages), ou sa
    COTE — avec alors, pour chaque sondage, la cote de son terrain et la profondeur d'assise qui en découle."""
    L, k = C.ligne, f["cotes"]
    out = L("Assise", C.segments(["cotes", "mode"], "cote" if k["actif"] else "profondeur", [("profondeur", "sous le terrain"), ("cote", "en cote")]),
            aide=AIDE_COTE, full=True)
    if not k["actif"]:
        return out + L("assise sous le TN", _n(["D"], f["D"], "m", "D"), "D",
                       "Profondeur du dessous de fondation sous le terrain naturel. Les couches au-dessus sont automatiquement écartées "
                       "du calcul.")
    out += L("cote de l'assise", C.num(["cotes", "assise"], k["assise"], "m", mini=-SM.COTE_MAX, maxi=SM.COTE_MAX), "",
             "Le niveau du dessous de fondation, dans le repère des cotes des sondages (TAW, DNG, ou le zéro du chantier).")
    for s in f["sondages"]:
        t = k["terrains"][str(s["id"])]
        d = CO.profondeur(t, k["assise"])
        suite = (f'<span class="hint sol-cote">assise à {SM._prof(d)} m sous ce terrain</span>' if d is not None
                 else f'<span class="hint sol-cote att">{C.icon("triangle-alert")}terrain sous l\'assise</span>')
        out += (L(f"terrain · {C.esc(s['nom'] or 'sondage')}", C.num(["cotes", "terrains", str(s["id"])], t, "m", mini=-SM.COTE_MAX, maxi=SM.COTE_MAX))
                + suite)
    return out


def _carte_sondage(f: Dict, i: int, s: Dict, r: Optional[Dict]) -> str:
    """La carte d'un sondage dans la liste : nom, couches, profondeur, son k au centre."""
    H = sum(c["h"] for c in s["couches"])
    if r is None:
        etat_, txt = "c", "écarté : aucun M"
    elif r["k_bas"] > 0:
        etat_, txt = "", f"{SM._plage_courte(r['k_bas'], r['k_haut'])} MN/m³"
    else:
        etat_, txt = "r", "k non calculé"
    trace = ' <span class="sol-trace" title="Sondage dessiné">dessiné</span>' if i == f["trace"] and len(f["sondages"]) > 1 else ""
    return (f'<div class="secard sol-carte{" on" if i == f["trace"] else ""}"><div class="sh2"><span class="indice">{i + 1}</span>'
            f'<span class="nm">{C.esc(s["nom"] or f"Sondage {i + 1}")}</span>{trace}<span class="pct {etat_}">{txt}</span></div>'
            f'<div class="hint">{len(s["couches"])} couche{"s" if len(s["couches"]) > 1 else ""} · {SM._prof(H)} m depuis le TN'
            + (f" · {len(s['points'])} mesures CPT" if s["points"] else "") + (" · essai en attente" if s["import"] else "") + "</div></div>")


def _section_sondages(n: int, f: Dict, res: Dict) -> str:
    par_index = {r["index"]: r for r in res["resultats"]}
    cartes = "".join(_carte_sondage(f, i, s, par_index.get(i)) for i, s in enumerate(f["sondages"]))
    corps = (f'<div class="secards">{cartes}</div>'
             f'<button type="button" class="addrow" data-chemin="sondages/+" data-valeur="1" title="{C.esc(AIDE_SONDAGES)}">'
             f'{C.icon("plus")}Ajouter un sondage</button>')
    if len(f["sondages"]) > 1:
        corps += C.ligne("Dessiné", C.choix(["trace"], f["trace"], [(i, s["nom"] or f"Sondage {i + 1}") for i, s in enumerate(f["sondages"])]),
                         full=True)
    titre = "Profil" if f["mode"] == "profil" else "Sondages"
    return C.section(n, titre, f"{len(f['sondages'])} sondage{'s' if len(f['sondages']) > 1 else ''}", corps, False, "so")


RAPPORT_USUEL = 2.5      # au-delà de 2,5 × qc (la valeur des rapports belges pour une couche raide), le module est dit élevé
_A_ORGANIQUE = f"{C.nb(Q.A_ORGANIQUE[0], 1)} à {C.nb(Q.A_ORGANIQUE[1], 1)}"      # « 0,5 à 0,7 » : argile organique, tourbe


def _rapport(c: Dict) -> Optional[float]:
    """M / qc d'une couche qui porte les deux, sinon None : le choix qui décide de k, dit en clair."""
    lv = R.lire_couche(c)
    return lv["M"] / lv["qc"] if lv["qc"] > 0 and lv["M"] > 0 else None


def _legende_couche(i: int, j: int, c: Dict) -> str:
    """Ce qu'on lit sous une couche dépliée (03/12/2026 : le rapport M / qc d'abord). L'écran écrivait « M suggéré (qc) »,
    la valeur de la base des sols (E = α·qc, puis × 1,35) : 4 à 5 fois celle des rapports de sondage belges (1,5·qc) —
    elle reste dite, comme valeur HAUTE de la littérature, et la valeur prudente s'applique d'un geste."""
    inf = R.infos_couche(c)
    lv = R.lire_couche(c)
    out = [f'<span class="ok">{C.icon("check")}prise en compte</span>' if inf["prise_en_compte"]
           else f'<span class="att">{C.icon("triangle-alert")}ignorée (h ou M manquant)</span>']
    r = _rapport(c)
    if r is not None:
        txt = f"M = {C.nb(r, 2)} × q<sub>c</sub>"
        out.append(f'<span class="att">{txt} : élevé (rapports de sondage : 1,5 à 2,5)</span>' if r > RAPPORT_USUEL * 1.02 else txt)
    if inf["Ic"] is not None:
        out.append(f"I<sub>c</sub> = {C.fr(inf['Ic'], 2)}")
    if inf["sbt"]:
        out.append(f"CPT : {C.esc(inf['sbt'])}")
    if inf["M_suggere"]:
        out.append(f"littérature, valeur haute : {C.fr(inf['M_suggere'], 0)} MPa")
    elif inf["roche"]:
        out.append("roche : refus de pointe probable, qc sans objet")
    organique = inf["Ic"] is not None and inf["Ic"] >= FR.IC_ORGANIQUE
    if organique:
        out.append(f'<span class="att">sol organique d\'après Robertson (rapports de sondage : {_A_ORGANIQUE} × q<sub>c</sub>)</span>')
    elif 0 < lv["qc"] < Q.QC_TRES_MOU:
        out.append(f'<span class="att">q<sub>c</sub> &lt; {C.nb(Q.QC_TRES_MOU, 1)} MPa : très mou, peut-être organique (alors 0,5 à 0,7 × q<sub>c</sub>)</span>')
    prudent = Q.module_prudent(lv["qc"])
    geste = ""
    # (le module d'un essai découpé vaut 1,5 × la pointe NON arrondie : à 0,5 % près, il EST la valeur prudente ; sur un sol
    #  que Robertson dit organique, 1,5 × qc n'est PAS prudent : le geste offert est celui des sols organiques)
    if prudent is not None and not organique and abs(prudent - lv["M"]) > 0.005 * prudent + 5e-4:
        geste = (f'<button type="button" class="btn sm sol-prudent" data-chemin="{C._attr_chemin(["sondages", i, "couches", j, "prudent"])}" '
                 f'data-valeur="1" title="{C.esc(AIDE_A)}"><span>Prudent : M = 1,5 × q<sub>c</sub> = {C.nb(prudent, 2)} MPa</span></button>')
    m0, m1 = Q.A_ORGANIQUE[0] * lv["qc"], Q.A_ORGANIQUE[1] * lv["qc"]
    if (organique or 0 < lv["qc"] < Q.QC_TRES_MOU) and lv["qc"] > 0 and abs(m0 - lv["M"]) > 0.005 * m0 + 5e-4:
        geste += (f'<button type="button" class="btn sm sol-organique" data-chemin="{C._attr_chemin(["sondages", i, "couches", j, "organique"])}" '
                  f'data-valeur="1" title="{C.esc(AIDE_A)}"><span>{"Organique" if organique else "Si organique"} : M = {_A_ORGANIQUE} × q<sub>c</sub> = '
                  f'{C.nb(m0, 2)} à {C.nb(m1, 2)} MPa</span></button>')
    return f'<div class="sol-leg">{" · ".join(out)}</div>{geste}'


def _nom_couche(c: Dict) -> str:
    """Le nom d'une couche dans un DESSIN : son type ; sans type (« — »), sa classe de Robertson si un essai à frottement
    la lui a donnée, sinon sa pointe — une couche née d'un essai sans frottement n'a qu'elle pour se reconnaître, et un
    tiret ne dit rien."""
    lv = R.lire_couche(c)
    if lv["type"] not in R.SANS_TYPE:
        return lv["type"]
    if c.get("sbt"):
        return c["sbt"]
    return f"qc {C.nb(lv['qc'], 2)} MPa" if lv["qc"] > 0 else lv["type"]


def _resume_couche(c: Dict) -> str:
    """Ce qu'une couche REPLIÉE dit sur sa ligne : son sol s'il est précisé, sa pointe, son module (ou qu'il manque)."""
    lv = R.lire_couche(c)
    out = []
    if lv["type"] not in R.SANS_TYPE:
        out.append(C.esc(lv["type"]))
    elif c.get("sbt"):
        out.append(C.esc(c["sbt"]))              # (un essai à frottement : la classe de Robertson, le type restant à choisir)
    if lv["qc"] > 0:
        out.append(f"q<sub>c</sub> {C.nb(lv['qc'], 2)}")
    if lv["M"] > 0 and lv["h"] > 0:
        mh = c.get("M_haut")
        out.append(f"M {C.nb(lv['M'], 2)}" + (f"–{C.nb(mh, 2)}" if mh and mh > lv["M"] else "") + " MPa")
    else:
        out.append('<span class="att">sans module</span>')
    return " · ".join(out)


def _rang_couche(i: int, j: int, c: Dict, z0: float) -> str:
    """Une couche REPLIÉE : une ligne (profondeurs, sol, qc, M) ; un clic la déplie pour la modifier."""
    return (f'<button type="button" class="sol-rang" data-chemin="ouverte" data-valeur="{i}/{j}" title="Modifier cette couche">'
            f'<span class="indice">{j + 1}</span><span class="sol-z">{SM._prof(z0)} → {SM._prof(z0 + c["h"])} m</span>{C.icon("chevron-down")}'
            f'<span class="sol-rs">{_resume_couche(c)}</span></button>')


def _couche(i: int, j: int, c: Dict, z0: float, n: int, avec_rf: bool = True) -> str:
    """Une couche DÉPLIÉE : son sol, puis ce qui compte dans l'ordre où on le lit — l'épaisseur, la pointe mesurée, le
    module qu'on en tire —, puis le module haut (facultatif), le poids et, si l'essai en porte, le frottement."""
    base = ["sondages", i, "couches", j]
    retirer = (f'<button type="button" class="moins" data-chemin="{C._attr_chemin(base + ["-"])}" data-valeur="1" title="Retirer la couche">'
               f'{C.icon("x")}</button>') if n > 1 else ""
    desc = (SM.SB.SOIL_DB.get(c["type"]) or {}).get("desc", "")
    aide = f'<span class="aide" title="{C.esc(desc)}">{C.icon("info")}</span>' if desc else ""
    replier = (f'<button type="button" class="moins sol-replier" data-chemin="ouverte" data-valeur="{i}/{j}" title="Replier la couche">'
               f'{C.icon("chevron-down")}</button>')
    rf = (f'<label><span>frottement R<sub>f</sub></span>{_n(base + ["rf"], c["rf"], "%", "couche.rf")}</label>' if avec_rf
          else '<label class="sol-vide"></label>')
    return (f'<div class="secard sol-couche on"><div class="sh2"><span class="indice">{j + 1}</span>'
            f'<span class="sol-z">{SM._prof(z0)} → {SM._prof(z0 + c["h"])} m</span>{aide}{retirer}{replier}</div>'
            f'{C.choix(base + ["type"], c["type"], [(t, t) for t in R.TYPES])}'
            f'<div class="trio"><label><span>épaisseur h</span>{_n(base + ["h"], c["h"], "m", "couche.h")}</label>'
            f'<label><span>pointe q<sub>c</sub></span>{_n(base + ["qc"], c["qc"], "MPa", "couche.qc")}</label>'
            f'<label><span>module M</span>{_n(base + ["M"], c["M"], "MPa", "couche.M")}</label></div>'
            f'<div class="trio"><label><span>module haut</span>{C.num(base + ["M_haut"], c.get("M_haut") or None, "MPa", auto="aucun")}</label>'
            f'<label><span>poids γ</span>{_n(base + ["gamma"], c["gamma"], "kN/m³", "couche.gamma")}</label>{rf}</div>'
            f'{_legende_couche(i, j, c)}</div>')


def _csv_couches_qc(nom: str, lignes: List[Dict]) -> str:
    """Le CSV des couches d'un essai sans frottement (R.csv_couches écrit Ic et la classe de Robertson, qu'il n'a pas)."""
    out, z = ["sondage;de_m;a_m;h_m;qc_MPa;M_bas_MPa;M_haut_MPa"], 0.0
    for x in lignes:
        out.append(f"{nom};{z:.2f};{z + x['h']:.2f};{x['h']:.2f};{x['qc']:.3f};{x['M']:.3f};{(x['M_haut'] or x['M']):.3f}")
        z += x["h"]
    return "\n".join(out) + "\n"


def _csv_couches_fs(nom: str, lignes: List[Dict]) -> str:
    """Le CSV des couches VÉRIFIÉES d'un essai à frottement, telles qu'elles iront au tableau (R.csv_couches écrit celles de
    l'écran, le module au dixième)."""
    out, z = ["sondage;de_m;a_m;h_m;sol;Ic;qc_MPa;Rf_pct;M_bas_MPa;M_haut_MPa;gamma_kNm3"], 0.0
    for x in lignes:
        ic = "" if x["Ic"] is None else f"{x['Ic']:.2f}"
        out.append(f"{nom};{z:.2f};{z + x['h']:.2f};{x['h']:.2f};{x['sbt'] or ''};{ic};{x['qc']:.3f};{x['rf']:.2f};{x['M']:.3f};"
                   f"{(x['M_haut'] or x['M']):.3f};{x['gamma']:.1f}")
        z += x["h"]
    return "\n".join(out) + "\n"


def _marque_assise(D: float) -> str:
    """La ligne qui marque l'ASSISE dans une liste de couches (``D`` : sa profondeur sous CE sondage) : au-dessus d'elle,
    rien n'entre dans le calcul."""
    return f'<div class="sol-assise">assise de la fondation · {C.metres(D)} m</div>'


def _sous_assise(D: float, z0: float, z1: float, deja: bool) -> bool:
    """La couche [z0, z1] est-elle la PREMIÈRE à descendre sous l'assise ? (au centimètre, comme le tableau)"""
    return not deja and z1 > D + 0.005


def _apercu_sans_fs(f: Dict, imp: Dict, b: List) -> Tuple[str, Optional[Dict]]:
    """L'aperçu d'un essai SANS frottement : ses deux rapports M / qc (le choix qui décide de k), puis ses couches, une
    par ligne — profondeurs, pointe, module bas à haut —, l'assise marquée, et ce que ces couches gardent d'écart avec
    le calcul mesure par mesure. Rend (HTML, aperçu ou None)."""
    a = f["qc_seul"]
    out = (C.message(SANS_FS)
           + C.ligne("nappe sous le TN", _n(b + ["nappe"], imp["nappe"], "m", "import.nappe"), "z<sub>w</sub>")
           + C.ligne("module bas", C.num(["qc_seul", "a_bas"], a["a_bas"], "× q<sub>c</sub>", mini=Q.A_MIN, maxi=Q.A_MAX), "M", AIDE_A)
           + C.ligne("module haut", C.num(["qc_seul", "a_haut"], a["a_haut"], "× q<sub>c</sub>", mini=Q.A_MIN, maxi=Q.A_MAX), "M"))
    D = SM._assise(f, f["sondages"][b[1]], True)
    ap = SE._apercu_qc(f, imp, D)
    if not any(x["M"] > 0 for x in ap["lignes"]):
        return out + C.message("Aucune couche exploitable n'a pu être formée.", True), None
    lignes, z, marque = "", 0.0, False
    for x in ap["lignes"]:
        de, z = z, z + x["h"]
        if _sous_assise(D, de, z, marque):
            lignes += f'<tr class="sol-dq-assise"><td colspan="3">{_marque_assise(D)}</td></tr>'
            marque = True
        if x["M"] > 0:
            lignes += (f'<tr class="sol-dq"><td>{C.metres(de)} – {C.metres(z)}</td><td>{C.fr(x["qc"], 2)}</td>'
                       f'<td>{C.nb(x["M"], 2)}{" – " + C.nb(x["M_haut"], 2) if x["M_haut"] else ""}</td></tr>')
        else:
            lignes += f'<tr class="sol-dq sans"><td>{C.metres(de)} – {C.metres(z)}</td><td colspan="2">pas de mesure (préforage)</td></tr>'
    out += ('<div class="sol-decs"><table class="sol-dqt"><thead><tr><th>profondeur (m)</th><th>q<sub>c</sub> (MPa)</th><th>M (MPa)</th></tr></thead>'
            f'<tbody>{lignes}</tbody></table></div>')
    return out + _phrase_ecart(ap["ecart"], len(imp["points"])), ap


def _signe(e: float) -> str:
    """« 12 % trop grand » / « 12 % trop petit » : l'écart d'un k avec le calcul mesure par mesure."""
    return f"{C.nb(100 * abs(e), 0)} % trop {'grand' if e > 0 else 'petit'}"


def _phrase_ecart(e: Optional[float], n: int) -> str:
    """Ce que les couches d'un aperçu gardent d'écart avec le calcul mesure par mesure, pour la fondation du moment : un avis
    au-delà de la tolérance du découpage, sinon une ligne qui le chiffre ; rien s'il ne se mesure pas."""
    if e is None:
        return ""
    if abs(e) > Q.TOLERANCE + 0.005:
        return C.message(f"Ces couches s'écartent du calcul mesure par mesure : k y sort {_signe(e)} pour cette fondation.", True)
    pres = (f"k s'y écarte de {C.nb(100 * abs(e), 1)} % du calcul mesure par mesure" if abs(e) >= 0.0005
            else "k y est celui du calcul mesure par mesure")
    return C.aide(f"Ces couches résument les {n} mesures : pour cette fondation, {pres}.")


def _avis_organique(lignes: List[Dict]) -> str:
    """Les couches que Robertson classe « sol organique » (Ic ≥ 3,6) : la corrélation y donne un module bien plus grand que
    celui des rapports de sondage belges (0,5 à 0,7 × qc pour l'argile organique et la tourbe) — dit avec les deux
    chiffres, le choix reste à l'ingénieur. '' s'il n'y en a pas."""
    zones, rapports, z = [], [], 0.0
    for x in lignes:
        de, z = z, z + x["h"]
        if x.get("organique") and x["M"] > 0 and x["qc"] > 0:
            if zones and abs(zones[-1][1] - de) < 1e-9:
                zones[-1][1] = z
            else:
                zones.append([de, z])
            rapports += [x["M"] / x["qc"], (x["M_haut"] or x["M"]) / x["qc"]]
    if not zones:
        return ""
    ou = " et ".join(f"de {SM._prof(a)} à {SM._prof(b)} m" for a, b in zones)
    return C.message(f"Sol organique d'après Robertson (I<sub>c</sub> ≥ {C.nb(FR.IC_ORGANIQUE, 1)}) {ou} : la corrélation y donne M = "
                     f"{C.nb(min(rapports), 1)} à {C.nb(max(rapports), 1)} × q<sub>c</sub>, quand les rapports de sondage prennent "
                     f"{_A_ORGANIQUE} × q<sub>c</sub> pour l'argile organique et la tourbe. Corriger le module de ces couches si le sol "
                     "est bien organique.", True)


def _apercu_avec_fs(f: Dict, imp: Dict, b: List) -> Tuple[str, Optional[Dict]]:
    """L'aperçu d'un essai AVEC frottement : la nappe et les réglages du découpage de l'écran (finesse, épaisseur minimale),
    puis ses couches VÉRIFIÉES pour la fondation, une par ligne — profondeurs, pointe, module bas à haut —, rangées sous le
    nom de leur sol (la classe de Robertson), l'assise marquée, et ce qu'elles gardent d'écart avec le calcul mesure par
    mesure. Rend (HTML, aperçu ou None)."""
    out = (C.message(AVEC_FS)
           + C.ligne("nappe sous le TN", _n(b + ["nappe"], imp["nappe"], "m", "import.nappe"), "z<sub>w</sub>")
           + C.ligne("Finesse", C.choix(b + ["seuil"], imp["seuil"], [(x, C.fr(x, 2)) for x in R.SEUILS_IC]), full=True,
                     aide="Écart d'indice Ic au-delà duquel on ouvre une nouvelle couche. Plus petit = plus de couches.")
           + C.ligne("épaisseur mini", _n(b + ["h_min"], imp["h_min"], "m", "import.h_min"), "h<sub>min</sub>",
                     "Épaisseur minimale d'une couche de sol : une couche plus mince est fusionnée avec sa voisine la plus proche en Ic. "
                     "Le découpage est ensuite affiné pour la fondation, sans cette limite."))
    D = SM._assise(f, f["sondages"][b[1]], True)
    try:
        ap = SE._apercu_fs(f, imp, D)
    except ValueError as e:
        return out + C.message(C.esc(SM._dit(e)), True), None
    if not ap["lignes"]:
        return out + C.message("Aucune couche exploitable n'a pu être formée.", True), None
    lignes, z, marque, classe, tete = "", 0.0, False, None, 0.0
    for x in ap["lignes"]:
        de, z = z, z + x["h"]
        if _sous_assise(D, de, z, marque):
            lignes += f'<tr class="sol-dq-assise"><td colspan="3">{_marque_assise(D)}</td></tr>'
            marque = True
        if not x["mesure"]:
            tete = z
            lignes += f'<tr class="sol-dq sans"><td>{C.metres(de)} – {C.metres(z)}</td><td colspan="2">pas de mesure (préforage)</td></tr>'
            continue
        if x["sbt"] != classe:
            classe = x["sbt"]
            lignes += f'<tr class="sol-dq-nat{" org" if x["organique"] else ""}"><td colspan="3">{C.esc(classe or "—")}</td></tr>'
        if x["M"] > 0:
            lignes += (f'<tr class="sol-dq"><td>{C.metres(de)} – {C.metres(z)}</td><td>{C.fr(x["qc"], 2)}</td>'
                       f'<td>{C.nb(x["M"], 2)}{" – " + C.nb(x["M_haut"], 2) if x["M_haut"] else ""}</td></tr>')
        else:
            lignes += (f'<tr class="sol-dq sans"><td>{C.metres(de)} – {C.metres(z)}</td>'
                       '<td colspan="2">sans module (frottement nul ou absent)</td></tr>')
    out += ('<div class="sol-decs"><table class="sol-dqt"><thead><tr><th>profondeur (m)</th><th>q<sub>c</sub> (MPa)</th><th>M (MPa)</th></tr></thead>'
            f'<tbody>{lignes}</tbody></table></div>')
    out += _phrase_ecart(ap["ecart"], len(imp["points"]))
    if tete > D + 0.005:
        out += C.message(f"L'assise ({C.metres(D)} m) est au-dessus de la première mesure ({C.metres(tete)} m) : k ne sera calculé "
                         "qu'avec un module saisi au tableau pour cette profondeur.", True)
    if not ap["complet"]:
        out += C.message("Une couche n'a pas de module : le frottement y est nul ou absent sur toute son épaisseur. Son module sera à "
                         "saisir au tableau.", True)
    out += _avis_organique(ap["lignes"])
    return out + C.aide("Le détail (I<sub>c</sub>, classe de sol, modules) est dans les vues « Import » et « Découpage » de la toile."), ap


def _bloc_import(f: Dict, i: int, s: Dict) -> str:
    """L'essai d'un sondage : un tableau COLLÉ d'abord (le geste courant — copier les colonnes du classeur du laboratoire),
    ou un fichier ; puis l'aperçu (réglages du découpage, couches découpées) et « Remplir le tableau » — l'expander
    « 📥 Importer un sondage » de l'écran. Chaque famille d'essais a son aperçu (``_apercu_sans_fs``, ``_apercu_avec_fs``) ;
    dans les deux, les couches sont coupées à l'assise et vérifiées pour la fondation."""
    base = ["sondages", i]
    out = (SM._grp("Essai de sol", AIDE_IMPORT)
           + C.zone_texte(base + ["colle"], s["colle"], 3, "Coller l'essai : profondeur ; qc ; fs s'il existe — le tableau du laboratoire convient",
                          coller=True)
           + f'<div class="sol-import">{C.fichier(base + ["fichier"], "ou un fichier GEF, CSV, TXT", ".gef,.csv,.txt,.asc")}</div>')
    imp = s["import"]
    if s["colle"].strip() and (imp is None or imp.get("origine") != "colle"):
        try:
            SE._lire_colle(s["colle"], s["nom"] or "Tableau", f["nappe"])
        except ValueError as e:
            out += C.message(f"Tableau collé illisible : {C.esc(SM._dit(e))}", True)
    if imp is None:
        return out
    pts = imp["points"]
    sans_fs = SE._sans_fs(pts)
    # (la source d'un tableau collé dit déjà « — 87 points » : le compte ne s'écrit qu'une fois ; ce qu'elle dit de la lecture
    #  — les unités converties ou supposées, ``_dit_lecture`` — vient après lui)
    source, _, dit = imp["source"].partition(" · ")
    source = re.sub(rf"\s*—\s*{len(pts)} points?$", "", source)
    out += (f'<div class="secard sol-attente"><div class="sh2">{C.icon("file-text")}<span><b>{C.esc(imp["nom"])}</b> — {C.esc(source)} · '
            f'{len(pts)} points de {SM._prof(pts[0][0])} à {SM._prof(pts[-1][0])} m{" · " + C.esc(dit) if dit else ""}</span></div>')
    a_verifier = SE._avis_mesures(pts)                          # (en rouge : une unité fausse rend k dix à mille fois trop grand)
    out += "".join(C.message(C.esc(a), a in a_verifier) for a in imp["avertissements"])
    b = base + ["import"]
    corps, ap = (_apercu_sans_fs if sans_fs else _apercu_avec_fs)(f, imp, b)
    out += corps
    actions = ""
    if ap:
        actions += (f'<button type="button" class="btn sm primary" data-chemin="{C._attr_chemin(b + ["valider"])}" data-valeur="1">'
                    f'{C.icon("check")}Remplir le tableau</button>')
    actions += (f'<button type="button" class="btn sm" data-chemin="{C._attr_chemin(b + ["annuler"])}" data-valeur="1">'
                f'{C.icon("x")}Abandonner</button>')
    liens = SM._lien_csv(f"{imp['nom']}_mesures.csv", R.csv_mesures(imp["nom"], pts), "CSV des mesures")
    if ap and sans_fs:
        liens += SM._lien_csv(f"{imp['nom']}_couches.csv", _csv_couches_qc(imp["nom"], ap["lignes"]), "CSV des couches")
    elif ap:
        liens += SM._lien_csv(f"{imp['nom']}_couches.csv", _csv_couches_fs(imp["nom"], ap["lignes"]), "CSV des couches")
    out += f'<div class="sol-actions">{actions}</div><div class="sol-actions">{liens}</div></div>'
    return out


def _section_sondage(n: int, f: Dict, i: int, s: Dict, r: Optional[Dict]) -> str:
    """La rubrique d'un sondage : son nom, son essai (coller, ou un fichier), puis ses couches — une LIGNE chacune, celle
    qu'on modifie dépliée (``ouverte``) : douze couches d'un essai tiennent sur un écran de téléphone."""
    base = ["sondages", i]
    corps = C.ligne("Nom", C.texte(base + ["nom"], s["nom"], "ex. CPT01"), full=True)
    if s["source"]:
        corps += C.aide(f"Source : {C.esc(s['source'])}")
    D_s = SM._assise(f, s)
    if f["cotes"]["actif"]:
        # en cote : où est ce sondage, et à quelle profondeur l'assise y tombe (les cotes se saisissent dans « Fondation »)
        t_s = SM._terrain(f, s)
        corps += C.aide(f"Terrain à la cote {SM._c(t_s)} · assise à {SM._prof(D_s)} m sous ce terrain" if CO.profondeur(t_s, f["cotes"]["assise"]) is not None
                        else f"Terrain à la cote {SM._c(t_s)}, SOUS l'assise ({SM._c(f['cotes']['assise'])}) : vérifier les cotes")
    corps += _bloc_import(f, i, s)
    corps += SM._grp("Couches, depuis le terrain naturel", AIDE_COUCHES)
    redecouper = (f'<button type="button" class="addrow" data-chemin="{C._attr_chemin(base + ["redecouper"])}" data-valeur="1" '
                  f'title="Revoir le découpage de l’essai gardé (ses mesures), pour la fondation du moment">'
                  f'{C.icon("layers")}Redécouper l’essai</button>') if s["points"] and s["import"] is None else ""
    # la fondation a changé depuis le découpage (ou les couches ont été retouchées) : elles ne résument plus l'essai
    e = SE._ecart_tableau(f, s) if s["import"] is None else None              # (à l'aperçu, le geste est déjà fait : la réserve reste au résultat)
    if e is not None and abs(e) > ECART_ALERTE:
        corps += (C.message(f"Ces couches ne résument plus l'essai pour cette fondation : k y sort {_signe(e)} par rapport au calcul "
                            "mesure par mesure. Le découpage a été fait pour une autre assise ou une autre taille.", True)
                  + f'<div class="sol-actions">{redecouper}</div>')
    z = 0.0
    cartes, marque = "", False
    # le frottement Rf ne se montre que s'il existe : un essai qui le mesure, ou une couche qui le porte
    avec_rf = any(p[2] is not None for p in s["points"]) or any(float(c.get("rf") or 0) > 0 for c in s["couches"])
    for j, c in enumerate(s["couches"]):
        if _sous_assise(D_s, z, z + c["h"], marque):
            cartes += _marque_assise(D_s)
            marque = True
        cartes += (_couche(i, j, c, z, len(s["couches"]), avec_rf) if f.get("ouverte") == [i, j] else _rang_couche(i, j, c, z))
        z += c["h"]
    corps += (f'<div class="secards sol-couches">{cartes}</div>'
              f'<button type="button" class="addrow" data-chemin="{C._attr_chemin(base + ["couches", "+"])}" data-valeur="1">'
              f'{C.icon("plus")}Ajouter une couche</button>')
    pied = (f'<button type="button" class="addrow" data-chemin="{C._attr_chemin(base + ["copie"])}" data-valeur="1">'
            f'{C.icon("copy")}Copier ce sondage</button>'
            f'<button type="button" class="addrow" data-chemin="sondages/+" data-valeur="1" title="{C.esc(AIDE_SONDAGES)}">'
            f'{C.icon("plus")}Ajouter un sondage</button>')
    if s["points"]:
        pied += redecouper + SM._lien_csv(f"{s['nom']}_mesures.csv", R.csv_mesures(s["nom"], s["points"]), "Exporter les mesures brutes (CSV)")
    if len(f["sondages"]) > 1:
        pied += (f'<button type="button" class="btn sm sol-suppr" data-chemin="{C._attr_chemin(base + ["-"])}" data-valeur="1">'
                 f'{C.icon("x")}Supprimer ce sondage</button>')
    corps += f'<div class="sol-actions">{pied}</div>'
    if r is None:
        resume = "écarté : aucun module M"
    elif r["k_bas"] > 0:
        resume = f"k {SM._plage_courte(r['k_bas'], r['k_haut'])} MN/m³"
    else:
        resume = "k non calculé"
    titre = f"Sondage {C.esc(s['nom'] or str(i + 1))}"
    # ouverte d'elle-même tant qu'un essai attend d'être versé dans le tableau (c'est ce qu'on est en train de faire), et
    # quand le sondage est SEUL : c'est là qu'on colle l'essai, il ne se cherche pas
    return C.section(n, titre, f"{len(s['couches'])} couche{'s' if len(s['couches']) > 1 else ''} · {resume}", corps,
                     s["import"] is not None or len(f["sondages"]) == 1, f"s{s['id']}")


def _section_options(n: int, f: Dict) -> str:
    L = C.ligne
    corps = (L("Critère", C.choix(["critere"], f["critere"], [(v, f"Δσ ≤ {v} % · σ'v0") for v in R.CRITERES]), full=True,
               aide="Critère de profondeur d'influence : 20 % est l'usage courant ; 10 % est plus strict et descend plus profond "
                    "(k plus faible).")
             + L("coefficient de Poisson", _n(["nu"], f["nu"], "", "nu"), "ν",
                 "Sert à convertir le module de Young en module oedométrique dans le découpage d'un essai CPT.")
             + C.case(["q_net"], f["q_net"], "Utiliser la pression NETTE (q − poids des terres excavées)")
             + C.aide("Usage normal en fondation : le sol a déjà supporté le poids des terres retirées."))
    resume = f"Δσ ≤ {f['critere']} % · ν {C.nb(f['nu'])} · pression {'nette' if f['q_net'] else 'brute'}"
    return C.section(n, "Options de calcul", resume, corps, False, "op", secondaire=True)


def _section_memo(n: int) -> str:
    return C.section(n, "Fiche mémo", "ce que k est, et ce qu'il n'est pas", f'<div class="sol-memo">{MEMO}</div>', False, "me", secondaire=True)


def formulaire(f: Dict, c: Dict) -> str:
    """Les rubriques de la fondation ouverte : 1 « Fondation » (la méthode et ce qu'elle demande, seule ouverte), puis —
    sondage, profil — 2 « Sondages » et un sondage par rubrique ; enfin les rubriques secondaires : options de calcul,
    fiche mémo. Le nom de la fondation se modifie sur sa ligne, en tête de la colonne."""
    if f["mode"] in ("cpt", "profil"):
        res = c["res"]
        par_index = {r["index"]: r for r in res["resultats"]}
        out = _section_fondation(f, res["parametres"], _avis_nette(f, res))
        n = 2
        # la liste des sondages (leur k, lequel est dessiné) ne se montre qu'à partir de DEUX : seul, le sondage est sa rubrique
        if len(f["sondages"]) > 1:
            out += _section_sondages(n, f, res)
            n += 1
        for i, s in enumerate(f["sondages"]):
            out += _section_sondage(n + i, f, i, s, par_index.get(i))
        n += len(f["sondages"])
        return out + _section_options(n, f) + _section_memo(n + 1)
    return _section_fondation(f, None) + _section_memo(2)


def _dims(f: Dict, c: Dict) -> str:
    """« · Sondage CPT · k 12,3–24,7 MN/m³ » : ce qu'on lit d'une fondation dans la liste de la note (HTML)."""
    if c["k"]:
        kb, kh = c["k"]
        k = f" · k {SM._plage_courte(kb, kh, 0 if c['mode'] == 'plat' else 1)}{C.NBSP}MN/m³"
    else:
        k = "" if c["mode"] == "abaque" else " · k non calculé"
    return f"· {C.esc(SM.COURTS[f['mode']])}{k}"
