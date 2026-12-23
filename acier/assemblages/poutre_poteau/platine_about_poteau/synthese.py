# -*- coding: utf-8 -*-
"""Synthèse des vérifications de la platine d'about sur poteau, regroupées
par élément physique — même structure que les modules existants (écran +
note). Rien n'est recalculé.

L'ordre des tables est celui de la liste ordonnée de l'étude
(`POUTRE_POTEAU.md` §8.3) : Boulons · Platine d'about · Poutre portée ·
Poteau porteur · Soudure. Le groupe « Poteau porteur » n'est JAMAIS vide ici
(la platine est boulonnée : la pression diamétrale du poteau est toujours
active), mais son contenu change avec le cas d'appui — tronçon en T de
l'aile et âme en traction transversale en cas (a), cisaillement local de
l'âme en cas (b)."""
from acier.formats import F, pct
from .notation import ref_courte
from .moteur import DETAIL_SEUL

TABLES = [
    ("boulons", "Boulons",
     [("bg", "Groupe : cisaillement et pression diam."), ("gl", "Glissement"),
      ("bvt", "Cisaillement + traction")]),
    ("platine", "Platine d'about",
     [("pcg", "Cisaillement brut"), ("pcn", "Cisaillement net"), ("pcb", "Rupture de bloc"),
      ("pip", "Flexion dans le plan (platine courte)"),
      ("ptT", "Flexion en traction (tronçon en T)"), ("pp", "Poinçonnement")]),
    ("portee", "Poutre portée",
     [("vwS", "Âme – cisaillement sur hp"), ("vgS", "Grugeage – cisaillement"),
      ("mN", "Grugeage – flexion + V"), ("stN", "Grugeage – stabilité (c)"),
      ("stD", "Grugeage – stabilité (dc)"), ("tnS", "Âme – traction")]),
    ("poteau", "Poteau porteur",
     [("pdP", "Pression diamétrale"), ("vlP", "Cisaillement local de l'âme – brut"),
      ("vnP", "Cisaillement local de l'âme – net"), ("tfP", "Aile en flexion (tronçon en T)"),
      ("twtP", "Âme en traction transversale"), ("ahP", "Âme hors plan (chaînage)")]),
    ("soudure", "Soudure (double cordon)",
     [("w", "Effort au point critique"), ("wT", "Tying – cordons"), ("wa", "Gorge minimale")]),
]
COURT = {k: l for _, _, ls in TABLES for k, l in ls}

ELEMENTS = [("Boulons", "Boulons"), ("Platine d'about", "Platine"), ("Poutre portée", "Portée"),
            ("Poteau porteur", "Poteau"), ("Soudure", "Soudure")]


def court(c):
    return COURT.get(c.key, c.label)


def taux_par_element(R):
    """``(nom, η, ok, pire)`` par élément ; un minimum de détail satisfait
    (gorge ≥ 3 mm) ne fixe pas le taux de son élément."""
    out = []
    for grp, nom in ELEMENTS:
        on = [c for c in R.checks if c.grp == grp and c.active]
        if on:
            utiles = [c for c in on if not (c.key in DETAIL_SEUL and c.ok)] or on
            pire = max(utiles, key=lambda c: c.eta)
            out.append((nom, pire.eta, all(c.ok for c in on), pire))
    return out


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
            out.append(dict(key=k, lab=lab, Ed=ed, Rd=rd, unit=un, eta=c.eta, pct=pct(c.eta, 1),
                            ok=bool(c.ok), ref=ref_courte(c.ref), nat=c.nat, c=c))
    return out


def titre_table(cle):
    return {t[0]: t[1] for t in TABLES}[cle]


def refs_fusionnees(refs):
    vus = []
    for r in refs:
        for p in r.split(" · "):
            if p not in vus:
                vus.append(p)
    return " · ".join(vus)
