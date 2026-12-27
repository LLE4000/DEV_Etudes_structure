# -*- coding: utf-8 -*-
"""LA SONDE DU CORPUS DES NOTES voit chaque note (lot DH, étape 5).

Les quatre gardes de classe des notes (coupures, textes de dessin, notes sans les taux, point décimal) jugent un CORPUS : les
notes que les suites et les cas de référence demandent, relevées par ``tests/outils_notes/sonde.py``. Une note qui n'y
entre pas n'est jugée par personne — et les gardes restent vertes. C'est arrivé : 52 états de dalle et de poutre, essayés
par leurs suites à travers ``note_dalle.document`` et ``note_poutre.document``, n'étaient dans aucun document (l'appel du
dedans ne se copie pas) ; deux étiquettes de la coupe d'une dalle s'y écrivaient l'une sur l'autre, sans un rouge.

Ce que cette suite garde, sans jouer le corpus :
- la sonde relève les fonctions qui font la note sans être son générateur (``sources.EQUIVALENTS``) comme ce générateur ;
- une note qu'aucune entrée ne porte est dite PERDUE — un générateur dont les entrées ne se copient pas et qui n'en appelle
  aucun autre ; un PDF du site qu'aucun générateur relevé n'a fait — et la garde du corpus rougit ;
- ce qui est porté par un appel du dedans, ou nommé dans ``sources.PAS_DES_NOTES``, n'est pas perdu ;
- les cas de référence de TOUS les modules sont joués (``sources.REFERENCES`` = les modules de ``cas.py``).

    /usr/bin/python3.12 tests/test_sonde_notes.py
"""
import json
import os
import pickle
import subprocess
import sys
import tempfile

ICI = os.path.dirname(os.path.abspath(__file__))
RACINE = os.path.dirname(ICI)
os.chdir(RACINE)
sys.path[:0] = [RACINE, ICI]

from outils_notes import corpus as CO, gardes as G, sources as SO  # noqa: E402

OK, KO = [], []


def chk(nom, cond, info=""):
    (OK if cond else KO).append((nom, info))
    print(("  OK    " if cond else "  ÉCHEC ") + nom + (f"   [{str(info)[:1200]}]" if info and not cond else ""))


def sonder(texte, dossier, nom="essai_sonde", avant=""):
    """Une suite d'essai (``texte``) jouée sous la sonde, dans son processus ; ``avant`` : une mutation des sources, jouée
    avant que la sonde ne pose ses relevés. Rend ce que la sonde écrit."""
    suite, sortie = os.path.join(dossier, nom + ".py"), os.path.join(dossier, nom + ".pkl")
    with open(suite, "w", encoding="utf-8") as fh:
        fh.write(texte)
    prog = (f"import sys\nsys.path[:0] = [{RACINE!r}, {ICI!r}]\nfrom outils_notes import sources as CO\n{avant}\n"
            f"from outils_notes import sonde\nsys.argv = ['sonde', '--suite', {suite!r}, {sortie!r}]\nsonde.main()\n")
    p = subprocess.run([sys.executable, "-c", prog], capture_output=True, text=True, cwd=RACINE)
    if not os.path.exists(sortie):
        raise SystemExit(f"la sonde n'a rien écrit : {p.stdout[-600:]}{p.stderr[-1500:]}")
    with open(sortie, "rb") as fh:
        return pickle.load(fh)


# un état d'un cas de référence, ouvert par le routeur comme à l'écran
OUVRIR = '''
import json, os, tempfile
import carnets_essai as CE
from reference_refonte import cas as RC
def etat(module, rang=0):
    e = None
    for pas in RC.CAS[module][rang]["pas"]:
        q = dict(pas, module=module)
        if "etat" not in q and e is not None:
            q["etat"] = e
        e = json.loads(CE.traiter(json.dumps(q))).get("etat", e)
    return e
chemin = os.path.join(tempfile.mkdtemp(), "n.pdf")
'''

with tempfile.TemporaryDirectory() as d:
    # ---- (1) les fonctions qui font la note sans être son générateur
    x = sonder(OUVRIR + '''
from api_web import note_dalle, note_poutre
note_dalle.document(etat("dalle"), {}, chemin)
note_poutre.document(etat("poutre"), {}, chemin)
note_poutre.pdf(etat("poutre"), {})
''', d)
    cibles = [e["cible"] for e in x["entrees"]]
    chk("« document » de la dalle et de la poutre : relevé comme la note « pdf » qui l'enveloppe, une seule fois (le même état "
        "demandé par « pdf » est la même note), rien de perdu",
        x["code"] == 0 and cibles == ["api_web.note_dalle:pdf", "api_web.note_poutre:pdf"] and x["perdues"] == [],
        (x["code"], cibles, x["perdues"], x["erreurs"]))
    m = sonder(OUVRIR + '''
from api_web import note_dalle
note_dalle.document(etat("dalle"), {}, chemin)
''', d, avant="CO.ENTREES = tuple(e for e in CO.ENTREES if e[2] != 'document')")
    chk("mutation — « document » retiré des générateurs (le corpus d'avant) : la note est PERDUE, la sonde le dit",
        m["entrees"] == [] and len(m["perdues"]) >= 1 and m["perdues"][0][1] == "ndc_pdf.styles:Style.build", m["perdues"])

    # ---- (2) une note portée par un appel du dedans n'est pas perdue ; un PDF qu'aucun générateur relevé n'a fait l'est
    x = sonder(OUVRIR + '''
from api_web import note_cas, plancher
note_cas.pdf(plancher.NOTE, etat("plancher"), {})
''', d)
    chk("la note du plancher (son générateur porte une fonction locale, qui ne se copie pas) : portée par le générateur du "
        "moteur, pas perdue", [e["cible"] for e in x["entrees"]] == ["plancher.charges.note:generer_note"]
        and len(x["erreurs"]) == 1 and x["perdues"] == [], (x["erreurs"], x["perdues"]))
    x = sonder(OUVRIR + '''
import copy
from api_web import note_cas, plancher
e = etat("plancher")
e["cas"] = [e["cas"][0], copy.deepcopy(e["cas"][0])]
note_cas.pdf(plancher.NOTE, e, {})
''', d)
    with open(os.path.join(d, "deux.pkl"), "wb") as fh:
        pickle.dump(x["entrees"], fh)
    p = subprocess.run([sys.executable, "-c", f"import pickle, sys\nsys.path[:0] = [{RACINE!r}, {ICI!r}]\n"
                        "from outils_notes import rendre as R\nimport pymupdf\n"
                        f"for e in pickle.load(open({os.path.join(d, 'deux.pkl')!r}, 'rb')):\n"
                        "    print('PAGES', pymupdf.open(stream=R.rendre(e, None)[0], filetype='pdf').page_count)\n"],
                       capture_output=True, text=True, cwd=RACINE)
    chk("la note du plancher à DEUX cas, que ``note_cas`` compose lui-même : relevée avec son générateur donné par son nom, et "
        "elle se rend (quatre pages)", [e["cible"] for e in x["entrees"]] == ["api_web.note_cas:pdf"] and x["perdues"] == []
        and p.stdout.split() == ["PAGES", "4"], ([e["cible"] for e in x["entrees"]], x["perdues"], p.stdout, p.stderr[-600:]))
    prog = (f"import json, sys\nsys.path[:0] = [{RACINE!r}, {ICI!r}]\nfrom outils_notes import sources as CO\n"
            "CO.ENTREES = tuple(e for e in CO.ENTREES if e[0] not in RETIRES)\nfrom outils_notes import sonde as S\n"
            "from reference_refonte import cas as RC\nRC.CAS['bois'] = RC.CAS['bois'][:3]\nS.poser()\nS.references('bois')\n"
            "print('PERDUES', json.dumps([p[1] for p in S.PERDUES], ensure_ascii=False))\n")
    r = {k: subprocess.run([sys.executable, "-c", prog.replace("RETIRES", repr(v))], capture_output=True, text=True, cwd=RACINE)
         for k, v in (("rien", ()), ("le module", ("bois",)), ("le module et le kit", ("bois", "kit")))}
    lu = {k: json.loads(next((ln[8:] for ln in v.stdout.splitlines() if ln.startswith("PERDUES ")), "null")) for k, v in r.items()}
    chk("un PDF du site qu'aucun générateur relevé n'a fait est PERDU — mutations : les générateurs du bois retirés (le kit qu'ils "
        "appellent ne se copie pas), le kit aussi (seule la réponse du routeur le dit) ; rien sans mutation",
        lu["rien"] == [] and set(lu["le module"] or ["?"]) == {"ndc_pdf.styles:Style.build"}
        and bool(lu["le module et le kit"]) and all("telecharger" in p for p in lu["le module et le kit"]),
        (lu, [v.stderr[-300:] for v in r.values()]))

    # ---- (3) la garde du corpus le lit
    os.makedirs(os.path.join(d, "rendus", "docs"))
    with open(os.path.join(d, "rendus", "docs", "index.json"), "w", encoding="utf-8") as fh:
        json.dump({k: {} for k in (G.attendus() or {}).get("documents", [])}, fh)

    def verdict(**k):
        vus = {}
        m0 = dict(dossier_rendus=os.path.join(d, "rendus"), codes_suites={"s": 0}, fichiers_charges=[], notes_perdues=[],
                  modules_reference=sorted(SO.REFERENCES))
        m0.update(k)
        G.controler_corpus(m0, lambda nom, cond, info="": vus.__setitem__(nom, bool(cond)), dire=lambda s: None)
        return [n for n, c in vus.items() if not c]
    chk("la garde du corpus : verte quand rien n'est perdu", verdict() == [], verdict())
    perdue = verdict(notes_perdues=[["test_x", "dalle", "ndc_pdf.styles:Style.build", "test_x:12", "…"]])
    chk("… rouge pour une note perdue, rouge pour un manifeste qui n'en dit rien, rouge pour un module de référence oublié",
        len(perdue) == 1 and "n'échappe au corpus" in perdue[0] and len(verdict(notes_perdues=None)) == 1
        and len(verdict(modules_reference=sorted(SO.REFERENCES) + ["neuf"])) == 1, perdue)

# ---- (4) les listes elles-mêmes
from reference_refonte import cas as RC  # noqa: E402
chk(f"les cas de référence de TOUS les modules de cas.py sont joués ({len(SO.REFERENCES)} modules)",
    sorted(SO.REFERENCES) == sorted(RC.CAS), sorted(set(SO.REFERENCES) ^ set(RC.CAS)))
gens = {f"{m_}:{a_}" for _g, m_, a_, _a3 in SO.ENTREES}
faux = [k for k, v in SO.EQUIVALENTS.items() if k not in gens or f"{k.split(':')[0]}:{v}" not in gens]
chk("chaque équivalent nomme une fonction relevée et un générateur relevé du même module", not faux, faux)
faux = [k for k, v in SO.PAS_DES_NOTES.items() if k[0] not in SO.SUITES_A3 + SO.SUITES_AUTRES or k[1] not in gens or len(v) < 30]
chk("chaque exception (« pas une note du site ») nomme une suite source, un générateur relevé et sa raison", not faux, faux)
chk("cette suite est hors de la clé du corpus (elle ne fait pas de note)", CO.hors_cle("tests/test_sonde_notes.py"))

print(f"\nRÉSULTAT : {len(OK)} OK, {len(KO)} échec(s)")
if KO:
    for nom, info in KO:
        print("  -", nom, "|", str(info)[:600])
    sys.exit(1)
