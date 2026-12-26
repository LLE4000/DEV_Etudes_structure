# -*- coding: utf-8 -*-
"""L'API du site (api_web) : ce que l'écran du navigateur demande au moteur, vérifié en Python ordinaire.

- le résultat affiché est celui du moteur (taux, statut, élément gouvernant), arrondi sans quitter sa bande de couleur ;
- chaque champ du cadre Données pointe un endroit réel de l'état, et le réécrire avec sa propre valeur ne change rien ;
- les saisies ont les effets de bord de l'écran Streamlit (type → système et remplissage, catégorie → q_h) ;
- un nombre illisible est refusé sans toucher l'état ;
- le sélecteur est trié par masse, marque UN retenu et l'optimal du moteur (le plus léger qui tient) ;
- les éléments de la note s'ajoutent, se copient, se suppriment (jamais le dernier) ;
- toutes les combinaisons type × fixation × méthode se calculent sans erreur ;
- un nom saisi est échappé dans le HTML ; une requête fautive rend une erreur, jamais une exception.

    python3 tests/test_api_web.py
"""
import copy
import itertools
import json
import os
import re
import sys

RACINE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, RACINE)

from acier.garde_corps import charges as CH  # noqa: E402
from acier.garde_corps import etat as ET  # noqa: E402
from acier.garde_corps import types as TY  # noqa: E402
from api_web import commun as C  # noqa: E402
from api_web import garde_corps as G  # noqa: E402
from api_web import routeur as R  # noqa: E402

OK, KO = [], []


def chk(nom, cond, info=""):
    (OK if cond else KO).append((nom, info))
    print(("OK   " if cond else "KO   ") + nom + ("" if cond else f"  | {str(info)[:240]}"))


def req(**k):
    return json.loads(R.traiter(json.dumps(k)))


# 1. le résultat est celui du moteur
r = req(module="garde_corps", action="nouveau")
chk("nouveau : la requête aboutit", r["ok"], r.get("erreur"))
cas0 = ET.cas_actif(ET.nouvel_etat())
ref = ET.verifier(cas0)
chk("le taux affiché est celui du moteur, arrondi dans sa bande", r["resume"]["taux"] == C.pct(ref["taux_max"]), (r["resume"], ref["taux_max"]))
# (second audit, 23/12/2026 — suit) le garde-corps neuf ne prend pas la charge ponctuelle en tête de la NBN B 03-004 : « À vérifier » (« p » → « v »)
chk("le niveau de couleur est le statut du moteur : « v », ce qui empêche de conclure est nommé ; la charge posée, la couleur du taux",
    r["resume"]["niveau"] == "v" and r["resume"]["statut"] == "À vérifier" and ref["a_verifier"]
    and req(module="garde_corps", action="modifier", etat=r["etat"], chemin=["charges", "poser_Q"], valeur="1")["resume"]["niveau"] == C.niveau(ref["taux_max"]))
chk("l'élément gouvernant est celui du moteur", r["resume"]["gouvernant"].endswith(ref["gouvernant"]["libelle"]), r["resume"])
# (25/12/2026 — le harnais SUIT : la ligne est sur la grille du tableau, « el gcl » : nom, section, taux ; critère, comparaison, jauge)
lignes = re.findall(r'<div class="el gcl[^"]*"[^>]*><b class="n">([^<]+)</b>.*?<span class="pct (\w)">([^<]+)</span>', r["resultat"], re.S)
chk("une ligne de résultat par élément du moteur", len(lignes) == len(ref["elements"]), (len(lignes), len(ref["elements"])))
chk("chaque ligne porte le taux et la couleur de son élément",
    all(t == f"{C.pc(C.pct(e['taux']))}{C.NBSP}%" and n == C.niveau(e["taux"]) for (_, n, t), e in zip(lignes, ref["elements"])), lignes[:2])
chk("une seule ligne gouvernante (la ligne du tableau qui porte le filet : « el gcl gov »)", r["resultat"].count('class="el gcl gov"') == 1)
# (25/12/2026 — le harnais SUIT) l'écran a SES dessins, où l'on règle (api_web/garde_corps_dessin.py : élévation, charges, fixation) ; du
# moteur, il garde la section — et le plan dès que le garde-corps tourne (droit, c'est un trait). La note PDF garde toutes celles du moteur.
vues_moteur = [k for k, _, _ in __import__("acier.garde_corps.schemas", fromlist=["x"]).vues(ref)]
e_l = G.nouvel_etat()
G.modifier(e_l, ["geometrie", "forme"], "L")
chk("les vues de l'écran : ses trois dessins (élévation, charges, fixation), puis du moteur la section — et le plan dès que le garde-corps tourne",
    [v["cle"] for v in r["vues"]] == ["elevation", "coupe", "pied", "section"] and "section" in vues_moteur and "plan" in vues_moteur
    and [v["cle"] for v in G.resultat(e_l)["vues"]] == ["elevation", "coupe", "pied", "plan", "section"]
    and all(v["svg"].lstrip().startswith("<svg") for v in r["vues"]), ([v["cle"] for v in r["vues"]], [v["cle"] for v in G.resultat(e_l)["vues"]], vues_moteur))
chk("une fenêtre de calcul pour chaque ligne qui en annonce une",
    all(f'id="ck-{c}"' in r["volets"] for c in re.findall(r'data-calcul="([^"]+)"', r["resultat"])))

# 2. chaque champ pointe l'état ; le réécrire avec sa propre valeur ne change rien
etat = r["etat"]
champs = re.findall(r'<input data-chemin="([^"]+)" data-sorte="(\w+)"[^>]*?value="([^"]*)"', r["donnees"])
champs += [(c, "choix", v) for c, v in re.findall(r'<select data-chemin="([^"]+)" data-sorte="choix"[^>]*>.*?<option value="([^"]*)" selected', r["donnees"], re.S)]
chk(f"le cadre Données porte des champs ({len(champs)})", len(champs) > 20, len(champs))
mauvais = []
for chemin, sorte, valeur in champs:
    e2 = copy.deepcopy(etat)
    msg = G.modifier(e2, chemin.split("/"), valeur.replace("&amp;", "&") if sorte != "case" else valeur)
    avant, apres = ET.verifier(ET.cas_actif(etat))["taux_max"], ET.verifier(ET.cas_actif(e2))["taux_max"]
    if msg or abs(avant - apres) > 1e-12:
        mauvais.append((chemin, valeur, msg, avant, apres))
chk("réécrire chaque champ avec sa valeur affichée ne change pas le résultat", not mauvais, mauvais[:3])

# 3. les effets de bord de l'écran Streamlit
e = copy.deepcopy(etat)
G.modifier(e, ["type"], "lisses")
c = ET.cas_actif(e)
chk("le type pose le système et le remplissage (TY.appliquer_type)",
    c["type"] == "lisses" and c["remplissage"]["type"] == TY.TYPES["lisses"]["remplissage"] and c["geometrie"]["systeme"] == TY.TYPES["lisses"]["systeme"])
G.modifier(e, ["charges", "categorie"], "C5")
chk("la catégorie pose q_h (CH.normaliser)", ET.cas_actif(e)["charges"]["qh"] == CH.qh_de_categorie("C5"), ET.cas_actif(e)["charges"]["qh"])
G.modifier(e, ["geometrie", "H"], "1 250,5")
chk("« 1 250,5 » se lit 1250,5", ET.cas_actif(e)["geometrie"]["H"] == 1250.5)
avant = copy.deepcopy(e)
msg = G.modifier(e, ["geometrie", "H"], "douze")
chk("un nombre illisible est refusé, l'état reste intact", msg is not None and e == avant, msg)
G.modifier(e, ["remplissage", "n_lisses"], "3")
chk("un champ entier reste un entier", ET.cas_actif(e)["remplissage"]["n_lisses"] == 3 and isinstance(ET.cas_actif(e)["remplissage"]["n_lisses"], int))
G.modifier(e, ["geometrie", "troncons", "0", "entraxes"], "1200 900; 1500")
chk("les entraxes saisis se lisent en liste", ET.cas_actif(e)["geometrie"]["troncons"][0]["entraxes"] == [1200.0, 900.0, 1500.0])
G.modifier(e, ["charges", "mode_P"], True)
chk("la case « charge P par montant » pose le mode P", ET.cas_actif(e)["charges"]["mode"] == "P")

# 4. le sélecteur
s = req(module="garde_corps", action="selecteur", etat=etat, role="montant")
rows = re.findall(r'<button class="pk-row( cur)?( opt)?" data-choix="([^"]+)".*?<span class="kg">([^<]+)</span>', s["html"], re.S)
masses = [float(m.replace(" ", "").replace(",", ".")) for *_, m in rows]
chk(f"le sélecteur du montant liste des sections ({len(rows)})", len(rows) > 20, len(rows))
chk("trié par masse croissante", masses == sorted(masses), masses[:6])
chk("un seul retenu, et c'est la section du cas", [n for cur, _, n, _ in rows if cur] == [ET.cas_actif(etat)["montant"]["section"]["nom"]])
cands = sorted((c for c in ET.candidats(ET.cas_actif(etat), "montant", ["creux", "froid"], 25.0) if c["section"]["famille"].replace("-F", "") == "RHS"),
               key=lambda c: c["masse"])
best = ET.plus_leger(cands)
chk("l'étoile est l'optimal du moteur (le plus léger qui tient)", [n for _, opt, n, _ in rows if opt] == ([best["section"]["nom"]] if best else []),
    ([n for _, opt, n, _ in rows if opt], best and best["section"]["nom"]))
r2 = req(module="garde_corps", action="choisir", etat=etat, role="montant", nom="RHS 60x40x3")
chk("choisir une section la retient et recalcule", r2["ok"] and ET.cas_actif(r2["etat"])["montant"]["section"]["nom"] == "RHS 60x40x3")

# 5. les éléments de la note
e = copy.deepcopy(etat)
G.gerer_elements(e, "ajouter")
G.gerer_elements(e, "dupliquer")
chk("ajouter puis copier : trois garde-corps, le dernier ouvert", len(e["cas"]) == 3 and e["actif"] == 2)
G.gerer_elements(e, "supprimer", 0)
chk("supprimer le premier garde l'élément ouvert", len(e["cas"]) == 2 and e["actif"] == 1)
# le résumé de la NOTE est son élément le plus chargé, même s'il n'est pas ouvert
G.modifier(e, ["charges", "categorie"], "C5")
e["actif"] = 0
rn = json.loads(R.traiter(json.dumps({"module": "garde_corps", "action": "calculer", "etat": e})))
t_max = max(ET.verifier(c)["taux_max"] for c in e["cas"])
chk("le résumé de la note est son élément le plus chargé (ici l'élément fermé)", rn["resume"]["taux"] == C.pct(t_max) and rn["resume"]["niveau"] == "r",
    (rn["resume"], t_max))
G.gerer_elements(e, "supprimer", 0)
G.gerer_elements(e, "supprimer", 0)
chk("le dernier garde-corps ne se supprime pas", len(e["cas"]) == 1)

# 6. toutes les combinaisons se calculent
fautes = []
for typ, fix, meth in itertools.product(TY.TYPES, ("platine", "laterale", "soudee", "scellee"), ("els", "eurocode")):
    e = G.nouvel_etat()
    G.modifier(e, ["type"], typ)
    G.modifier(e, ["fixation", "type"], fix)
    G.modifier(e, ["methode", "mode"], meth)
    out = json.loads(R.traiter(json.dumps({"module": "garde_corps", "action": "calculer", "etat": e})))
    if not out["ok"]:
        fautes.append((typ, fix, meth, out.get("erreur")))
chk(f"les {len(TY.TYPES) * 8} combinaisons type × fixation × méthode se calculent", not fautes, fautes[:3])

# 7. l'échappement, les erreurs
e = copy.deepcopy(etat)
G.modifier(e, ["nom"], '<script>alert("x")</script>')
rr = req(module="garde_corps", action="calculer", etat=e)
h = rr["donnees"] + rr["resultat"]
chk("un nom saisi est échappé dans le HTML (la ligne de l'élément, la tête des résultats)", "<script>" not in h and h.count("&lt;script&gt;") >= 2)
x = req(module="inconnu", action="calculer")
chk("un module inconnu rend une erreur lisible", x["ok"] is False and "inconnu" in x["erreur"], x)
x = json.loads(R.traiter("pas du json"))
chk("une requête illisible rend une erreur, pas une exception", x["ok"] is False)

# 8. l'écran REFAIT (25/12/2026 — « plus de gros pourcentage, pas trop de texte, tout aligné ») : la colonne de gauche, la tête et
# son verdict en un mot, le tableau aligné, les fenêtres, les vues. (Le harnais SUIT : ces contrôles décrivaient l'établi compact
# du 11/11/2026 — six rubriques, deux blocs à état, la comparaison et son cas de charge sur une ligne, l'en-tête technique des vues.)
d, res_h = r["donnees"], r["resultat"]
chk("à gauche : la colonne compacte — la ligne du garde-corps (son nom s'y modifie, à cet endroit seulement), cinq rubriques (Géométrie, "
    "Profilés, Charges, Fixation, Hypothèses), la dernière secondaire ; plus de bloc « Dans cette note », plus de phrase au-dessus du dessin",
    'class="et-arbre et-arbre-c" data-gardecorps="0"' in d and d.count('data-chemin="nom"') == 1 and len(re.findall(r'<div class="sec( open)?" data-sec=', d)) == 5
    and re.findall(r'data-sec="(\w+)"( data-secondaire="1")?', d) == [("gc", ""), ("pf", ""), ("ch", ""), ("fx", ""), ("me", ' data-secondaire="1"')]
    and r["elements"] == "" and r["phrase"] == "", re.findall(r'data-sec="(\w+)"( data-secondaire="1")?', d))
tete = re.search(r'<div class="et-rp mot redit"><div class="l"><b>([^<]*)</b><span class="vd (\w+)" title="([^"]*)">.*?</i>([^<]+)</span></div>'
                 r'<span title="([^"]*)">([^<]*)</span></div>', res_h, re.S)
chk("à droite : la tête porte le nom et le VERDICT en un mot (son taux au survol seulement — plus de pourcentage en grand), puis le type et la "
    "géométrie en court (la phrase entière du moteur au survol)",
    bool(tete) and tete.group(1) == "G1" and (tete.group(2), tete.group(4)) == ("v", "À vérifier")
    and tete.group(3) == f"{C.pc(C.pct(ref['gouvernant']['taux']))}{C.NBSP}%" and tete.group(5) == C.esc(ref["geometrie"]["phrase"])
    and tete.group(6).startswith(C.esc(ref["type_libelle"]) + " · ") and 'class="chip xl' not in res_h and "<small>η</small>" not in res_h,
    tete and tete.groups())
groupes_h = re.findall(r'<section class="gc-grp" data-theme="(\d)"><div class="gc-gh"><span>([^<]+)</span>(.*?)</section>', res_h, re.S)
par_bloc = {0: [e for e in ref["elements"] if e["cle"] in ET.ROLES], 1: [e for e in ref["elements"] if e["cle"] not in ET.ROLES]}
lignes_h = re.findall(r'<div class="el gcl( gov)?[^"]*"[^>]*><b class="n">([^<]*)</b><span class="s">([^<]*)</span><span class="pct (\w)"[^>]*>([^<]*)</span>'
                      r'<span class="k">([^<]*)</span><span class="c">(.*?)</span><div class="bar"', res_h)
gouv = [l for l in lignes_h if l[0]]
chk("UN tableau, deux groupes : « Profilés » (les pièces qui se choisissent) et « Fixation », autant de lignes que le moteur a d'éléments ; le "
    "verdict n'y est pas redit (il est dit une fois, en tête) ; UNE ligne porte le filet de ce qui gouverne, au taux du moteur",
    # (second audit, 23/12/2026 : la charge ponctuelle en tête n'est pas prise — « À vérifier », jamais « Conforme » : c'est la tête qui le dit)
    [(b[0], b[1]) for b in groupes_h] == [("0", "Profilés"), ("1", "Fixation")]
    and all(b[2].count('class="el gcl') == len(par_bloc[int(b[0])]) for b in groupes_h)
    and not any(m in b[2] for b in groupes_h for m in ("À vérifier", "Conforme")) and len(gouv) == 1
    and gouv[0][4] == f"{C.pc(C.pct(ref['gouvernant']['taux']))}{C.NBSP}%" and gouv[0][4] == tete.group(3), [(b[0], b[1]) for b in groupes_h] + gouv)
dm = ref["elements"][0]["detail"]
chk("chaque ligne est sur la même grille — nom, section, taux ; critère, comparaison, jauge — et dit ce qu'elle compare, en clair : pour le "
    "montant, « Flèche », sa valeur face à sa limite (les nombres du moteur)",
    len(lignes_h) == len(ref["elements"]) and lignes_h[0][5:] == ("Flèche", f"{C.fr(dm['fleche'], 2)} ≤ {C.saisie(dm['fleche_lim'], 0, 1)} mm")
    and lignes_h[1][5] == "Contrainte" and all(" ≤ " in l[6] for l in lignes_h) and all(l[1] and l[2] and l[4].endswith("%") and l[5] for l in lignes_h),
    lignes_h[:2])
fen = re.findall(r'id="ck-(s\d)".*?<tbody>(.*?)</tbody>', r["volets"], re.S)
chk("« tout le calcul » d'un groupe a sa fenêtre (s0, s1) : toutes les vérifications du groupe, une seule gouvernante en tête",
    [f[0] for f in fen] == ["s0", "s1"] and all(f[1].count("<tr") >= len(par_bloc[i]) and f[1].count('class="gov"') == 1
                                                 and f[1].index('class="gov"') < f[1].index("</tr>") for i, f in enumerate(fen))
    and all(f'data-calcul="s{i}"' in res_h for i in (0, 1)),
    [(f[0], f[1].count("<tr")) for f in fen])
# le dessin vit sur la FEUILLE, qui est du papier : blanche dans les deux thèmes. Il y garde donc les couleurs CLAIRES de la charte — huit copies
# NOMMÉES dans la feuille du module (une variable CSS ne sait pas lire « la valeur du thème clair » d'une autre), que ce contrôle LIE à leur source.
_css = lambda *f: re.sub(r"/\*.*?\*/", "", open(os.path.join(RACINE, "site", "web", "css", *f), encoding="utf-8").read(), flags=re.S)  # noqa: E731
_claires = dict(re.findall(r"(--[\w-]+):\s*([^;]+);", re.search(r":root\s*\{(.*?)\}", _css("charte.css"), re.S).group(1)))
_dessin = re.search(r"\.sheet \.draw > svg\.gcd \{([^}]*)\}", _css("modules", "garde_corps.css")).group(1)
_copies = dict(re.findall(r"(--(?!gcd-)[\w-]+):\s*([^;]+);", _dessin))
chk("le dessin garde sur sa feuille blanche les couleurs CLAIRES de la charte, dans les deux thèmes : ses huit copies sont celles de css/charte.css (:root), "
    "et la feuille du module ne porte aucune règle de thème sombre",
    sorted(_copies) == ["--accent", "--accent-line", "--accent-soft", "--ink-2", "--ink-3", "--ink-4", "--nok", "--on-accent"]
    and all(_claires.get(k, "").strip().lower() == v.strip().lower() for k, v in _copies.items()) and 'data-theme="dark"' not in _css("modules", "garde_corps.css"),
    {k: (v, _claires.get(k)) for k, v in _copies.items() if _claires.get(k, "").strip().lower() != v.strip().lower()})
chk("chaque vue d'écran porte son NOM en tête, et rien d'autre : ni le type, ni l'acier, ni les charges n'y sont redits (ils se lisent à gauche "
    "et sur le dessin — une information, un endroit) ; l'élévation seule dit le geste (« touchez une cote ou une pièce »)",
    [v["cle"] for v in r["vues"]] == ["elevation", "coupe", "pied", "section"]
    and all(v["entete"].startswith(f'<div class="l1"><b>{C.esc(v["titre"])}</b>') and C.esc(ref["type_libelle"]) not in v["entete"]
            and "kN" not in v["entete"] and ref["acier"]["nuance"] not in v["entete"] for v in r["vues"])
    and G.GESTE in r["vues"][0]["entete"] and not any(G.GESTE in v["entete"] for v in r["vues"][1:]), [v["entete"] for v in r["vues"]])
e = G.nouvel_etat()
G.modifier(e, ["fixation", "type"], "scellee")
rs = req(module="garde_corps", action="calculer", etat=e)
chk("montant scellé : la fixation n'est pas vérifiée — pas de bloc « Fixation », pas de fenêtre s1, et aucune ligne n'annonce un calcul absent",
    'data-theme="1"' not in rs["resultat"] and 'id="ck-s1"' not in rs["volets"] and 'data-theme="0"' in rs["resultat"]
    and all(f'id="ck-{c}"' in rs["volets"] for c in re.findall(r'data-calcul="([^"]+)"', rs["resultat"])))
e = G.nouvel_etat()
G.gerer_elements(e, "ajouter")
G.gerer_elements(e, "ajouter")
G.gerer_elements(e, "dupliquer", 0)
chk("copier un garde-corps (bouton de sa ligne) : la copie s'insère juste après lui et s'ouvre",
    [c["nom"] for c in e["cas"]] == ["G1", "G1 (copie)", "G2", "G3"] and e["actif"] == 1, [c["nom"] for c in e["cas"]])
G.gerer_elements(e, "supprimer", 3)
G.gerer_elements(e, "ajouter")
chk("un garde-corps neuf porte un nom court, libre dans la note (G1 à l'ouverture, puis G2, G3… : il tient entier dans la ligne de l'élément)",
    G.nouvel_etat()["cas"][0]["nom"] == "G1" and [c["nom"] for c in e["cas"]] == ["G1", "G1 (copie)", "G2", "G4"], [c["nom"] for c in e["cas"]])
rn3 = req(module="garde_corps", action="calculer", etat=e)
chk("une note de plusieurs garde-corps : la liste de la ligne les nomme tous (nom, type, longueur), le statut de la note est dit ; seul, il ne l'est pas",
    rn3["donnees"].count('class="et-elt-i') == 4 and 'data-elements="4"' in rn3["donnees"] and "Barreaudage vertical · 3,60" in rn3["donnees"]
    and rn3["statut_html"] != "" and r["statut_html"] == "")

# ---- lot A, deuxième passe (S6) : à l'écran, la limite commune σ_adm se dit « la plus faible » quand les pièces diffèrent
import contextlib  # noqa: E402


@contextlib.contextmanager
def mutant(obj, nom, valeur):
    """Une mutation : ``obj.nom`` remplacé le temps d'un contrôle, puis remis."""
    ancien = getattr(obj, nom)
    setattr(obj, nom, valeur)
    try:
        yield
    finally:
        setattr(obj, nom, ancien)


def ctl_hypotheses_gc() -> bool:
    """Un montant Plat 80x20 (f_y 225) et une main courante à 235 : la ligne de méthode des hypothèses dit σ_adm = 150 N/mm²
    « (valeur la plus faible ; chaque élément à la sienne) », comme la note ; le garde-corps par défaut ne le dit pas."""
    c = ET.nouveau_cas(None, TY.TYPE_DEFAUT)
    c["montant"] = {**c["montant"], "section": {"nom": "Plat 80x20"}}
    h = " ".join(G._hypotheses(ET.verifier(c)))
    h0 = " ".join(G._hypotheses(ET.verifier(ET.nouveau_cas(None, TY.TYPE_DEFAUT))))
    return "= 150,0 N/mm² (valeur la plus faible ; chaque élément à la sienne)" in h and "valeur la plus faible" not in h0


chk("S6 · écran : σ_adm « (valeur la plus faible ; chaque élément à la sienne) » quand les pièces n'ont pas la même f_y", ctl_hypotheses_gc())
with mutant(ET, "texte_limite_commune", lambda ac: ""):
    chk("mutation « limite commune sans le dire » : le contrôle de l'écran rougit", not ctl_hypotheses_gc())

# ---- (25/12/2026) le MOT du verdict de l'élément ouvert et celui de la NOTE : au téléphone, la barre du haut dit celui de
# la note, toujours à l'écran ; la tête ne le répète pas quand c'est le même (« redit ») ; s'il DIFFÈRE, il reste écrit —
# c'est le seul endroit où il se lit. (Avant : caché à chaque fois — G1 « Conforme », ouvert, sous une barre « À vérifier ».)
from api_web import etabli_compact as EC  # noqa: E402


def ctl_mot_redit():
    """Deux garde-corps : G1 « Conforme » (la charge en tête posée), G2 neuf, « À vérifier ». Pour chacun, ouvert : (son nom,
    la classe de son mot, « redit », le niveau de la note)."""
    e2 = G.nouvel_etat()
    G.modifier(e2, ["charges", "poser_Q"], "1")
    G.gerer_elements(e2, "ajouter")
    vus = {}
    for i in (0, 1):
        G.gerer_elements(e2, "activer", i)
        r2 = G.resultat(e2)
        m = re.search(r'<div class="et-rp mot( redit)?"><div class="l"><b>([^<]*)</b><span class="vd (\w+)"', r2["resultat"])
        vus[i] = m and (m.group(2), m.group(3), bool(m.group(1)), r2["resume"]["niveau"])
    return vus


FEUILLE = re.sub(r"/\*.*?\*/", "", open(os.path.join(RACINE, "site", "web", "css", "etabli.css"), encoding="utf-8").read(), flags=re.S)
vus = ctl_mot_redit()
chk("deux garde-corps aux verdicts différents : la note est « À vérifier » ; G2 ouvert (le même mot) : « redit » — G1 ouvert, « Conforme » : son mot "
    "reste écrit ; la feuille commune ne cache au téléphone QUE le mot redit",
    vus == {0: ("G1", "p", False, "v"), 1: ("G2", "v", True, "v")} and FEUILLE.count(".et-rp.mot.redit .vd { display: none; }") == 1
    and not re.search(r"\.et-rp\.mot \.vd \{[^}]*display: none", FEUILLE), vus)
_tete = EC.tete_resultats
with mutant(EC, "tete_resultats", lambda nom, dims, verdict="", survol="", redit=False: _tete(nom, dims, verdict, survol, True)):
    chk("mutation « le mot toujours caché au téléphone » : le contrôle rougit", ctl_mot_redit() != vus)

# ---- (25/12/2026, charte E27) les HYPOTHÈSES et les limites au pied du résultat : REPLIÉES sous UNE ligne (commun.hypotheses).
# Le propriétaire, 25/12/2026 : « qu'il n'y ait pas trop de texte, d'explications à certains endroits ». MESURÉ avant, sur la
# note neuve, en caractères d'aide écrits sous les blocs : bois 1 521, cornière 1 421, maturité 1 210, taux d'armature 373 ; le
# sol, quatre paragraphes. Après : rien (le bois, la cornière, le taux, le sol), une phrase (la maturité : « Estimation », qui
# change l'usage du résultat et reste donc lue, charte E21).
REPLI = re.compile(r'<details class="et-volet hyps" data-volet="hypotheses"><summary><span class="t">([^<]*)</span><span class="r">(\d+)</span>'
                   r'<svg\b.*?</svg></summary><div class="et-volet-c">(.*?)</div></details>', re.S)
AIDE = re.compile(r'<div class="hint">(.*?)</div>', re.S)
REPLIENT = ("bois", "corniere", "age", "taux", "sol")
HORS_MAX = {"age": 240}        # « Estimation… » : la seule aide restée lue sous les blocs, en caractères


def ctl_repli():
    """Pour chaque module qui replie ses hypothèses, sur sa note neuve : (le titre, le nombre écrit, le nombre de lignes du
    volet, REPLIÉ — aucun attribut « open » —, il finit le corps du résultat, les caractères d'aide restés hors du volet)."""
    vus = {}
    for cle in REPLIENT:
        res = req(module=cle, action="nouveau")["resultat"]
        volets = list(REPLI.finditer(res))
        if len(volets) != 1:
            vus[cle] = f"{len(volets)} volet(s)"
            continue
        m = volets[0]
        hors = sum(len(re.sub(r"<[^>]+>", "", x)) for x in AIDE.findall(REPLI.sub("", res)))
        vus[cle] = (m.group(1), int(m.group(2)), len(AIDE.findall(m.group(3))), "<details open" not in res and " open" not in m.group(0).split(">", 1)[0],
                    res[m.end():].startswith("</div>"), hors)
    return vus


def repli_tenu(vus):
    return all(isinstance(v, tuple) and v[0] == "Hypothèses et limites" and v[1] == v[2] >= 1 and v[3] and v[4] and v[5] <= HORS_MAX.get(k, 0)
               for k, v in vus.items()) and set(vus) == set(REPLIENT)


vus_r = ctl_repli()
chk("hypothèses et limites : REPLIÉES sous une ligne au pied du résultat (le bois, la cornière, la maturité, le taux d'armature, le sol) — "
    "le volet compte ses lignes, est replié, finit le corps ; hors de lui, aucune aide (la maturité : la seule phrase « Estimation »)",
    repli_tenu(vus_r), vus_r)
chk("commun.hypotheses : sans ligne, rien ; une ligne vide ne compte pas ; le titre se choisit ; un <details> natif, sans « open »",
    C.hypotheses([]) == "" and C.hypotheses(["", None]) == ""
    and [(m.group(1), m.group(2), AIDE.findall(m.group(3))) for m in REPLI.finditer(C.hypotheses(["a", "", "<b>b</b>"], "Méthode"))] == [("Méthode", "2", ["a", "<b>b</b>"])]
    and C.hypotheses(["a"]).startswith('<details class="et-volet hyps" data-volet="hypotheses"><summary>'), C.hypotheses(["a", "", "b"], "Méthode"))
_hyp = C.hypotheses
with mutant(C, "hypotheses", lambda lignes, titre="Hypothèses et limites": "".join(C.aide(x) for x in lignes if x)):
    chk("mutation « les hypothèses écrites sous les blocs, sans repli » : le contrôle rougit", not repli_tenu(ctl_repli()))
with mutant(C, "hypotheses", lambda lignes, titre="Hypothèses et limites": _hyp(lignes, titre).replace("<details class", "<details open class")):
    chk("mutation « le volet ouvert d'office » : le contrôle rougit", not repli_tenu(ctl_repli()))
# la feuille et la coquille : la ligne du volet fait 36 px à la souris et 44 px au doigt (la règle au doigt écrite APRÈS l'autre :
# à spécificité égale, la dernière gagne) ; js/etabli.js garde l'état d'un volet du RÉSULTAT comme celui d'un volet des données
ETABLI_JS = open(os.path.join(RACINE, "site", "web", "js", "etabli.js"), encoding="utf-8").read()
r36, r44 = ".et-volet.hyps > summary { min-height: 36px;", "@media (max-width: 1199px) { .et-volet.hyps > summary { min-height: 44px; } }"
chk("la feuille commune : la ligne du volet à 36 px, 44 px au doigt (tablette, téléphone), sans cadre, le nombre écrit même ouvert ; la coquille "
    "repose l'état des volets dans le résultat à chaque calcul et l'y écoute",
    FEUILLE.count(r36) == 1 and FEUILLE.count(r44) == 1 and FEUILLE.index(r36) < FEUILLE.index(r44)
    and ".et-volet.hyps[open] > summary .r { visibility: visible; }" in FEUILLE and ".et-volet.hyps { border: 0;" in FEUILLE
    and ETABLI_JS.count('poserVolets($("#resultat"));') == 1
    and ETABLI_JS.count('["#donnees", "#resultat"].forEach((z) => $(z).addEventListener("toggle", garderVolet, { capture: true, signal }));') == 1,
    (FEUILLE.count(r36), FEUILLE.count(r44)))

print(f"\nRÉSULTAT : {len(OK)} OK, {len(KO)} échec(s)")
for nom, info in KO:
    print("   -", nom, "|", str(info)[:200])
sys.exit(1 if KO else 0)
