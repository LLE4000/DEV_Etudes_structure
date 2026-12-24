# -*- coding: utf-8 -*-
"""Synthèse des vérifications du pied de poteau, regroupées par élément
physique — même structure que les assemblages poutre–poutre (écran + note).
Rien n'est recalculé. Les vérifications hors périmètre (béton d'ancrage en
mode EC3) ou d'information (niveau 2, pression maximale) sont affichées,
marquées, et ne comptent ni dans le taux d'un élément ni dans le verdict."""
from acier import ecriture as EC
from acier.formats import F, pct
from .notation import ref_courte
from .moteur import DETAIL_SEUL, INFO_SEUL

TABLES = [
    ("pied", "Pied — flexion composée N + Mx + My",
     [("fc1", "Niveau 1 : interaction linéaire (Tab. 6.7)"),
      ("fc2", "Niveau 2 : domaine exact (information)")]),
    ("platine", "Platine",
     [("tpq", "Épaisseur requise tp"),
      ("pc", "Comprimée — flexion du débord"), ("pt", "Tendue — tronçon en T"),
      ("pts", "Tendue — section au nu du poteau")]),
    ("beton", "Béton d'appui (EC3 §6.2.5)",
     [("ncp", "Compression : N ≤ fjd·Aeff"), ("bet", "Pression maximale ≤ fjd (information)")]),
    ("ancrages", "Ancrages dans le béton (EN 1992-4)",
     [("cone", "Cône de béton du groupe tendu"), ("pull", "Arrachement (tête) / adhérence (crosse, scellée)"),
      ("edge", "Rupture du bord en cisaillement"), ("pry", "Pry-out du groupe"),
      ("cv", "Interaction N / V du béton")]),
    ("tiges", "Tiges d'ancrage (acier)",
     [("ta", "Traction"), ("tv", "Cisaillement"), ("tvn", "Interaction traction / cisaillement")]),
    ("poteau", "Poteau",
     [("cfc", "Aile / paroi comprimée")]),
    ("soudure", "Cordons poteau / platine",
     [("w", "Contrainte équivalente"), ("wp", "Contrainte normale σ⊥"), ("wa", "Gorge minimale")]),
]
ORDRE = tuple(t[0] for t in TABLES)
COURT = {k: l for _, _, ls in TABLES for k, l in ls}
# Les critères de l'épaisseur requise : la clé de ``R.plaque["t_" + clé]`` et son nom à l'écran (Streamlit et site) ;
# « S » n'existe que quand une tige de coin tire (vérification « pts »)
CRITERES = (("c", "console comprimée"), ("N", "appui N ≤ fjd·Aeff"), ("M", "flexion composée (niveau 1)"),
            ("T", "tronçon en T"), ("S", "section au nu du poteau"))


def criteres(R):
    """Les critères de l'épaisseur requise de CE pied, dans l'ordre de l'écran."""
    return [(k, nom) for k, nom in CRITERES if k != "S" or R.ck["pts"].active]


def effet_de_levier(T):
    """La ligne « Effet de levier » du côté tendu (``R.plaque["tendu"]``), des deux écrans : la comparaison de Lb à Lb*, et ce
    que le tronçon en T en fait. Béton d'ancrage dans le verdict : le levier n'est pas compté (sa force s'y ajouterait)."""
    dit = "avec" if T["levier"] else ("non compté, sa force s'ajouterait à la traction des ancrages" if T["levier_exclu"]
                                      else "sans")
    return ("Lb = " + F(T["Lb"], 0) + (" ≤ " if T["levier"] or T["levier_exclu"] else " > ") + "Lb* = "
            + F(min(T["Lb_star"], 9999), 0) + " mm : " + dit + " → FT,Rd = " + ("4" if T["levier"] else "2")
            + "·Mpl,1/m… = " + F(T["FT_Rd"], 0) + " kN (mode " + str(T["mode"]) + ")")


def lignes_section(R):
    """La section au nu du poteau sous les tiges de coin, en deux lignes « (libellé, valeur, forte) » au bas du côté tendu
    du calcul à la main ; aucune quand aucune tige de coin ne tire."""
    if not R.ck["pts"].active:
        return []
    s, t, fy = R.pire_section, R.plaque["t_S"], R.plaque["fy_S"]
    rel, M, Mpl = EC.relation(s["M"], s["Mpl"], 2)
    return [("Section au nu du poteau (" + s["nom"] + ")", "M = ΣT·m = " + M + " kNm " + rel + " Mpl = 0,25·b·tp²·fy/γM0 = " + Mpl
             + " kNm (b = " + F(s["b"], 0) + " mm)", True),
            ("Épaisseur pour cette section", "tS = ∞" if t == float("inf") else "tS = √(4·M·γM0/(b·fy)) = " + F(t, 1) + " mm"
             + ("" if abs(fy - R.fy_p) < 1e-9 else " (fy = " + F(fy, 0) + " MPa à cette épaisseur)"), False)]


ELEMENTS = [("Pied", "Pied"), ("Platine", "Platine"), ("Béton", "Appui"), ("Ancrages", "Ancrages"),
            ("Tiges", "Tiges"), ("Poteau", "Poteau"), ("Soudure", "Soudure")]


def court(c):
    return COURT.get(c.key, c.label)


def info(R, k):
    """Vérification affichée en information : hors périmètre ou renseignement."""
    return k in getattr(R, "info_keys", INFO_SEUL)


def taux_par_element(R):
    """``(nom, η, ok, pire)`` par élément ; une ligne d'information (niveau 2,
    pression maximale, béton d'ancrage hors périmètre) ou un minimum de
    détail satisfait ne fixe pas le taux de son élément ; un élément qui n'a
    que des lignes d'information n'apparaît pas."""
    out = []
    for grp, nom in ELEMENTS:
        on = [c for c in R.checks if c.grp == grp and c.active and not info(R, c.key)]
        if on:
            utiles = [c for c in on if not (c.key in DETAIL_SEUL and c.ok)] or on
            pire = max(utiles, key=lambda c: c.eta)
            out.append((nom, pire.eta, all(c.ok for c in on), pire))
    return out


def pire_information(R):
    """La vérification d'information la plus sollicitée du béton d'ancrage
    (mode EC3) — pour le dire à l'écran et sur la note, hors verdict."""
    hors = [c for c in R.checks if c.grp == "Ancrages" and c.active and info(R, c.key)]
    return max(hors, key=lambda c: c.eta) if hors else None


# (lot DH, étape 4, P8 — R10) « Ed / Rd unité » : l'écriture UNIQUE des huit types, l'Ed tel que saisi quand le moteur
# le nomme saisi (``acier/assemblages/ed_saisi.py``)
from acier.assemblages.ed_saisi import ed_rd  # noqa: E402,F401


def lignes(R, cle):
    out = []
    for _, _, ls in [t for t in TABLES if t[0] == cle]:
        for k, lab in ls:
            c = R.ck.get(k)
            if c is None or not c.active:
                continue
            ed, rd, un = ed_rd(c)
            if info(R, k) and "(information)" not in lab and cle != "ancrages":
                lab = lab + " (information)"
            out.append(dict(key=k, lab=lab, Ed=ed, Rd=rd, unit=un, eta=c.eta, pct=pct(c.eta, 1),
                            ok=bool(c.ok), ref=ref_courte(c.ref), nat=c.nat, c=c, info=info(R, k)))
    return out


def titre_table(cle, R=None):
    """Le titre d'un tableau ; celui des ancrages dit « information, hors
    verdict » quand le périmètre est l'EN 1993-1-8 seule."""
    t = {t[0]: t[1] for t in TABLES}[cle]
    if cle == "ancrages" and R is not None and getattr(R, "perim_ec3", False):
        t += " — information, hors verdict"
    return t
