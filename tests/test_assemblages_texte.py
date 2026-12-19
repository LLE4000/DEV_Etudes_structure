# -*- coding: utf-8 -*-
"""Export texte : identique aux cinq exports de référence, en version
essentielle et en version complète (mêmes lignes, mêmes nombres).

Lancement : python3 tests/test_assemblages_texte.py
"""
import json
import os
import sys

RACINE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.chdir(RACINE)
sys.path.insert(0, RACINE)

from acier.assemblages.poutre_poutre.doubles_cornieres import moteur, texte  # noqa: E402

OK, KO = [], []


def chk(nom, cond, info=""):
    (OK if cond else KO).append((nom, info))
    print(("  OK    " if cond else "  ECHEC ") + nom
          + (f"   [{info}]" if info and not cond else ""))


with open("acier/reference/reference_double_corniere.json", encoding="utf-8") as fh:
    REF = json.load(fh)
# Lot A (16/11/2026) : cette suite compare au CORRIGÉ de référence (textes, nombres, dessins) ; elle tourne donc sur
# SON matériau (EN 1993-1-1 tableau 3.1, sans épaisseur : S355 355/510). Le harnais suit : les notes prennent la table
# belge (tableau 3.3 ANB) — écart nommé et contrôlé par tests/test_assemblages_parite.py §4 et §5.
from acier.assemblages import materiau as _MT  # noqa: E402
from acier.assemblages.poutre_poutre.doubles_cornieres.parite import materiau_du_corrige as _corrige  # noqa: E402
_MT.table_du_site = _corrige(REF)
cas = {c["id"]: c for c in REF["cas"]}

import re as _re  # noqa: E402
from acier.profiles.designation import ecrite as _ecrite  # noqa: E402
_L_DESIGNATION = _re.compile(r"\bL\d+(?:[.,]\d+)?x\d+(?:[.,]\d+)?x\d+(?:[.,]\d+)?\b")
# (lot DH, étape 4, P8 — K2.6, le contrôle SUIT) « l'outil » est un repère interne : le site écrit « la méthode » (le corrigé,
# le texte de l'outil de référence, garde le sien)
_K26 = (("hypothèse de l'outil", "hypothèse de la méthode"), ("vérifiée par l'outil", "vérifiée par la méthode"),
        ("interprétation de l'outil", "interprétation de la méthode"), ("domaine de l'outil", "domaine de la méthode"))


def _k26(x):
    for a_, b_ in _K26:
        x = x.replace(a_, b_)
    return x

print("=== Exports texte de référence ===")
n_lignes = 0
for ident, ex in REF["exports_texte"].items():
    R = moteur.compute(cas[ident]["inputs"])
    for version, complet in (("essentiel", False), ("complet", True)):
        # (lot DH, étape 4, P8 — K4.7, le contrôle SUIT) le corrigé écrit la cornière « L100x100x10 » ; le site l'écrit par
        # ``designation.ecrite`` (« L100×100×10 ») : la désignation du corrigé est lue écrite, le reste à l'identique
        attendu = [_k26(_L_DESIGNATION.sub(lambda m: _ecrite(m.group(0)), x)) for x in ex[version].split("\n")]
        obtenu = texte.construire_texte(R, complet).split("\n")
        n_lignes += len(attendu)
        diff = [(i, a, b) for i, (a, b) in enumerate(zip(attendu, obtenu)) if a != b]
        chk(f"{ident} — {version} : {len(attendu)} lignes identiques",
            len(attendu) == len(obtenu) and not diff,
            f"{len(attendu)}/{len(obtenu)} lignes ; première différence : {diff[:1]}")
chk(f"au moins 500 lignes comparées ({n_lignes})", n_lignes >= 500)
chk("nom de fichier : caractères sûrs", texte.nom_fichier({"id_rep": "P3/S7 é"}, ".txt") == "assemblage_P3_S7_.txt"
    and texte.nom_fichier({}, ".json") == "assemblage_double_corniere.json")

print(f"\nRÉSULTAT : {len(OK)} OK, {len(KO)} échec(s)")
for nom, info in KO:
    print("   -", nom, "|", str(info)[:400])
sys.exit(1 if KO else 0)
