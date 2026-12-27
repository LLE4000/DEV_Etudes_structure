# -*- coding: utf-8 -*-
"""LES ÉTATS ANCIENS (lot DH, étape 5, S3 point 9 ; reliquats 51 et 62) : une note enregistrée avant une règle s'ouvre avec la règle
d'aujourd'hui, et son CALCUL ne change pas.

1. Le plancher : un texte de GABARIT gardé par une note (la source du hourdis générique, ses « (P-1) » ; la source d'une filière,
   un chemin de fichier) est remplacé, à l'ouverture, par celui d'aujourd'hui — mot pour mot seulement : un texte retouché, ne
   serait-ce que d'une espace, reste le sien (``plancher/charges/migration.py``). La note d'avant et la même note au texte
   d'aujourd'hui rendent la même réponse ; le fichier de l'écran d'origine passe par la même porte.
2. Une longueur ENREGISTRÉE hors du millimètre (6,0049 m : on n'en saisit plus depuis le 19/12/2026) est NOMMÉE à l'écran —
   « Longueur enregistrée au-delà du millimètre : portée, 6,0049 m — à ressaisir. » —, gardée telle quelle dans le calcul, et jamais
   écrite arrondie : ni à l'écran, ni dans la note. Ressaisie, le message disparaît.
3. Les trois écrivains des mètres (l'écran, le moteur des barres, celui du plancher) reconnaissent les mêmes longueurs.

    /usr/bin/python3.12 tests/test_etats_anciens.py"""
import copy
import json
import os
import re
import sys
import time

RACINE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [RACINE, os.path.join(RACINE, "tests")]

from outils_gardes import rejeu as RJ  # noqa: E402
from acier import ecriture as ECR  # noqa: E402
from acier.barre import longueurs as LG  # noqa: E402
from api_web import commun as C  # noqa: E402
from plancher.charges import bibliotheque as BIB  # noqa: E402
from plancher.charges import ecriture as ECP  # noqa: E402
from plancher.charges import etat as ET  # noqa: E402
from plancher.charges import migration as MIG  # noqa: E402

OK, KO = [], []
T0 = time.time()


def chk(nom, cond, info=""):
    (OK if cond else KO).append(nom)
    print(("OK   " if cond else "KO   ") + nom + ("" if cond else f"  | {str(info)[:1200]}"), flush=True)


def lus(rep) -> list:
    return [t for _ch, _s, t in RJ.lus(rep)]


# ====================================================================== 1 · le plancher : les textes de gabarit
print("\n=== 1. Plancher : le texte d'un gabarit ancien, à l'ouverture ===")
P1, FICHIER = list(MIG.ANCIENS)
NOUVEAU = next(d["source"] for d in BIB._lire("hourdis.json") if d["nom"] == MIG.ANCIENS[P1])
chk("le gabarit d'avant le 19/12/2026 porte des repères internes, celui d'aujourd'hui aucun ; les deux disent la même chose à renseigner",
    "(P-1)" in P1 and "(P-" not in NOUVEAU and P1 != NOUVEAU and NOUVEAU.startswith("GABARIT : aucune valeur de catalogue"))
neuf = RJ.req("plancher", {"action": "nouveau"})["etat"]
generique = copy.deepcopy(neuf)
ET.appliquer_type_hourdis(ET.cas_actif(generique), ET.types_hourdis(generique)[MIG.ANCIENS[P1]])
chk("le cas d'essai : le hourdis générique choisi, son texte est celui de sa fiche",
    ET.cas_actif(generique)["plancher"]["hourdis"]["source"] == NOUVEAU, ET.cas_actif(generique)["plancher"]["hourdis"].get("source"))


def avec_source(etat, texte):
    e = copy.deepcopy(etat)
    ET.cas_actif(e)["plancher"]["hourdis"]["source"] = texte
    e.setdefault("fiches", {}).setdefault("hourdis", []).append(dict(ET.types_hourdis(etat)[MIG.ANCIENS[P1]], nom="Fiche ajoutée", source=texte))
    e["fiches"].setdefault("repartiteurs", []).append(
        {"nom": "Filière ajoutée", "type": "filiere", "materiau": "S235", "E": 210000.0, "f": 235.0, "masse": 22.4,
         "section": {"profil": "IPE 200"}, "source": FICHIER if texte == P1 else BIB.SOURCE_PROFILS})
    return e


vieux, jumeau = RJ.req("plancher", {"action": "calculer", "etat": avec_source(generique, P1)}), RJ.req(
    "plancher", {"action": "calculer", "etat": avec_source(generique, NOUVEAU)})
hs = ET.cas_actif(vieux["etat"])["plancher"]["hourdis"] if vieux.get("ok") else {}
chk("la note d'avant s'ouvre : le hourdis de son cas porte le texte d'aujourd'hui", vieux.get("ok") and hs.get("source") == NOUVEAU, vieux.get("erreur"))
chk("… ses fiches ajoutées aussi (hourdis, filière du catalogue)", vieux.get("ok") and [f["source"] for f in vieux["etat"]["fiches"]["hourdis"]] == [NOUVEAU]
    and [f["source"] for f in vieux["etat"]["fiches"]["repartiteurs"]] == [BIB.SOURCE_PROFILS])
chk("aucun repère interne ne se lit plus sur son écran", not [t for t in lus(vieux) if re.search(r"\(P-\d", t)])
memes = {k: v for k, v in vieux.items() if k != "carnet"}, {k: v for k, v in jumeau.items() if k != "carnet"}
chk("le MÊME calcul, le même écran : la note d'avant et la même note au texte d'aujourd'hui rendent la même réponse, à l'octet",
    json.dumps(memes[0], sort_keys=True, ensure_ascii=False) == json.dumps(memes[1], sort_keys=True, ensure_ascii=False))
for retouche in (P1 + " ", P1.replace("Renseigner", "Renseigner :"), "Fiche du fabricant, page 12"):
    r = RJ.req("plancher", {"action": "calculer", "etat": avec_source(generique, retouche)})
    chk(f"un texte retouché reste le sien (« …{retouche[-24:]} »)", r.get("ok") and ET.cas_actif(r["etat"])["plancher"]["hourdis"]["source"] == retouche)
fichier = json.loads(ET.texte_json(avec_source(generique, P1)))
chk("le fichier de l'écran d'origine passe par la même porte (etat.charger)",
    ET.cas_actif(ET.charger(fichier))["plancher"]["hourdis"]["source"] == NOUVEAU)
note_ancienne = avec_source(generique, P1)
anciens, MIG.ANCIENS = MIG.ANCIENS, {}
r = RJ.req("plancher", {"action": "calculer", "etat": note_ancienne})
MIG.ANCIENS = anciens
chk("témoin de mutation — sans la table des anciens textes, « (P-1) » se relit : ce contrôle rougirait",
    ET.cas_actif(r["etat"])["plancher"]["hourdis"]["source"] == P1)

# ====================================================================== 2 · une longueur hors du millimètre
print("\n=== 2. Une longueur enregistrée au-delà du millimètre ===")
L0 = 6.0049
CLE = "au-delà du millimètre : "


def longueurs_ecrites(textes, motif) -> list:
    return sorted({m.group(0) for t in textes for m in re.finditer(motif, t)})


barre = RJ.req("profil", {"action": "nouveau"})["etat"]
barre["elements"][0]["travees"] = [L0]
for cas in barre["elements"][0]["cas"]:
    for ch in cas["charges"]:
        ch["b"] = L0                                          # (les charges vont d'un bout à l'autre : le bout est à 6,0049 m)
r = RJ.req("profil", {"action": "calculer", "etat": barre})
ecran = lus(r)
chk("profil : la note s'ouvre et garde 6,0049 m dans son état (rien n'est arrondi)", r.get("ok") and r["etat"]["elements"][0]["travees"] == [L0], r.get("erreur"))
chk("… la longueur est NOMMÉE : « Longueurs enregistrées au-delà du millimètre : portée, 6,0049 m ; abscisse d'une charge, 6,0049 m — à "
    "ressaisir. »", any("enregistrées " + CLE + "portée, 6,0049 m ; abscisse d'une charge, 6,0049 m — à ressaisir." in t.replace("\u00a0", " ")
                      for t in ecran), [t for t in ecran if CLE in t])
arrondies = longueurs_ecrites(ecran, r"(?<![\d,])6,00\d?(?![\d])(?=\s*m\b)")
chk("… et jamais écrite arrondie à l'écran (« 6,00 m », « 6,005 m »)", not arrondies and any("6,0049" in t for t in ecran), arrondies)
from acier.barre import moteur as MO  # noqa: E402
ref = MO.verifier(copy.deepcopy(r["etat"]["elements"][0]))
chk("… le calcul porte sur 6,0049 m : la portée que rend le moteur", abs(ref["barre"]["travees"][0] - L0) < 1e-12, ref["barre"]["travees"])
note = [t for _p, t in RJ.note("profil", r["etat"])]
arrondies = longueurs_ecrites(note, r"(?<![\d,])6,00\d?(?![\d])(?=\s*m\b)")
chk("… la note PDF non plus ne l'arrondit pas", len(note) > 20 and not arrondies and any("6,0049" in t for t in note), (arrondies, note[:3]))
r2 = RJ.req("profil", {"action": "modifier", "etat": r["etat"], "chemin": ["travees", "0"], "valeur": "6,005"})
chk("… ressaisie au millimètre, le message disparaît et la longueur s'écrit 6,005 m",
    r2.get("ok") and not any(CLE in t for t in lus(r2)) and any("6,005" in t for t in lus(r2)), r2.get("message") or r2.get("erreur"))
CAS = RJ.cas_reference().CAS
exemple = next(c for c in CAS["plancher"] if c["nom"].startswith("exemple hourdis"))
e, rep, _ = RJ.rejouer("plancher", exemple["pas"])
x0 = ET.cas_actif(e)["charges"][0]["x"]
vieille = copy.deepcopy(e)
ET.cas_actif(vieille)["charges"][0]["x"] = 2.0004
r = RJ.req("plancher", {"action": "calculer", "etat": vieille})
chk("plancher : une POSITION enregistrée à 2,0004 m est nommée (« … — à ressaisir. »), gardée, et ne s'écrit pas « 2,00 m »",
    r.get("ok") and ET.cas_actif(r["etat"])["charges"][0]["x"] == 2.0004 and any(CLE in t and "2,0004" in t for t in lus(r)),
    (r.get("erreur"), [t for t in lus(r) if CLE in t], x0))
r = RJ.req("plancher", {"action": "calculer", "etat": e})
chk("… une note aux positions rondes n'a pas ce message", r.get("ok") and not any(CLE in t for t in lus(r)))
vraie, C.retenir_hors_mm = C.retenir_hors_mm, lambda xs: C.HORS_MM.clear()
r = RJ.req("profil", {"action": "calculer", "etat": barre})
C.retenir_hors_mm = vraie
chk("témoin de mutation — sans la retenue, l'écran arrondit de nouveau (« 6,00 m ») et ne dit rien : ce contrôle rougirait",
    longueurs_ecrites(lus(r), r"(?<![\d,])6,00(?![\d])(?=\s*m\b)") and not any(CLE in t for t in lus(r)))

# ====================================================================== 3 · trois écrivains, une règle
print("\n=== 3. Les écrivains des mètres : l'écran, le moteur des barres, celui du plancher ===")
essais = [6.0049, 6.0, 6.005, 2.0004, 0.1235, 1.6666666667, -0.8751, 12345.67891]
C.retenir_hors_mm(essais[:1] + essais[3:5] + essais[6:])
ECR.retenir_hors_mm(essais[:1] + essais[3:5] + essais[6:])
ecarts = [(x, C.metres(x), LG.metres(x), ECP.metres(x)) for x in essais if len({C.metres(x), LG.metres(x), ECP.metres(x)}) > 1]
chk("une longueur retenue s'écrit entière partout, une valeur calculée garde deux décimales, les trois copies d'accord",
    not ecarts and C.metres(6.0049) == "6,0049" and C.metres(1.6666666667) == "1,67" and C.HORS_MM == ECR.HORS_MM, ecarts or (C.HORS_MM, ECR.HORS_MM))
C.retenir_hors_mm([])
ECR.retenir_hors_mm([])
chk("rien de retenu : la règle d'avant (« 6,00 » pour 6,0049, une valeur calculée)", C.metres(6.0049) == "6,00" == LG.metres(6.0049) == ECP.metres(6.0049))

print(f"\nDurée : {time.time() - T0:.1f} s")
print(f"\nRÉSULTAT : {len(OK)} OK, {len(KO)} échec(s)")
for k in KO:
    print("   -", k)
sys.exit(1 if KO else 0)
