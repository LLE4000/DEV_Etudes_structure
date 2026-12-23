# -*- coding: utf-8 -*-
"""Synthèse des vérifications du joint par éclisses, regroupées par pièce — la même structure que les autres
assemblages (écran, note, export). Rien n'est recalculé.

Les vérifications d'un groupe de semelle portent un suffixe : ``_f`` quand les deux semelles ont la même
disposition (une seule ligne, la semelle la plus chargée), ``_s`` et ``_i`` quand elles se règlent à part."""
from acier.formats import F, pct
from .notation import ref_courte
from .verifs import G_BS, G_CJ, G_SE, G_BA, G_EC, G_AM, G_ELS

SUFFIXES = (("f", ""), ("s", " – sup."), ("i", " – inf."))


def _par_semelle(lignes):
    return [(k + "_" + s, lab + de) for s, de in SUFFIXES for k, lab in lignes]


TABLES = [
    ("boulons_semelle", G_BS, _par_semelle([("bv", "Cisaillement"), ("gl", "Glissement"), ("pdf", "Pression diamétrale – semelle"),
                                            ("pde", "Pression diamétrale – couvre-joint ext."),
                                            ("pdi", "Pression diamétrale – demi-plats int.")])),
    ("couvre_joints", G_CJ, _par_semelle([("cte", "Extérieur – traction"), ("cce", "Extérieur – compression"),
                                          ("cbe", "Extérieur – rupture de bloc"), ("cti", "Intérieurs – traction"),
                                          ("cci", "Intérieurs – compression"), ("cbi", "Intérieurs – rupture de bloc")])),
    ("semelles", G_SE, _par_semelle([("stn", "Traction – section nette"), ("sbl", "Rupture de bloc")])),
    ("boulons_ame", G_BA, [("bv_w", "Cisaillement du groupe"), ("gl_w", "Glissement"), ("pd_a", "Pression diamétrale – âme"),
                           ("pd_e", "Pression diamétrale – éclisses")]),
    ("eclisses", G_EC, [("ecg", "Cisaillement brut"), ("ecn", "Cisaillement net"), ("ecb", "Rupture de bloc"),
                        ("evm", "Contraintes – section nette"), ("efn", "Flexion + N – section brute")]),
    ("ame", G_AM, [("avn", "Cisaillement net"), ("avm", "Contraintes – section nette"), ("abl", "Rupture de bloc (traction)")]),
    ("service", G_ELS, _par_semelle([("els_cj", "Couvre-joints"), ("els_se", "Semelle")])
     + [("els_ec", "Éclisses – Von Mises"), ("els_am", "Âme – Von Mises")]),
]
COURT = {k: l for _, _, ls in TABLES for k, l in ls}

ELEMENTS = [(G_BS, "Boulons de semelle"), (G_CJ, "Couvre-joints"), (G_SE, "Semelles"), (G_BA, "Boulons d'âme"),
            (G_EC, "Éclisses"), (G_AM, "Âme"), (G_ELS, "Service")]


def court(c):
    return COURT.get(c.key, c.label)


def taux_par_element(R):
    out = []
    for grp, nom in ELEMENTS:
        on = [c for c in R.checks if c.grp == grp and c.active]
        if on:
            pire = max(on, key=lambda c: c.eta)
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
            out.append(dict(key=k, lab=lab, Ed=ed, Rd=rd, unit=un, eta=c.eta, pct=pct(c.eta, 1), ok=bool(c.ok),
                            ref=ref_courte(c.ref), nat=c.nat, c=c))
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


def combinaisons(R):
    """Les combinaisons, leurs efforts et leur taux : [(nom, N, V, M, F_s, F_i, η, vérification la plus chargée)]."""
    return [(c.nom, c.N, c.V, c.M, c.F_s, c.F_i, c.eta, COURT.get(c.cle, c.cle)) for c in R.cas]
