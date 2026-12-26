# -*- coding: utf-8 -*-
"""LES MOTS de la note A3 des soudures que l'écran partage (spécification de l'écran § 17 ; cahier § 5) — depuis le cas et
son résultat (``etat.verifier``) : le titre (LA PHRASE de l'écran, ``api_web/soudures_phrase.texte``), le statut de la
pastille, les actions, les cordons tels que l'utilisateur les nomme, la raison d'un verdict interrompu, une réserve
ouverte en une ligne (sa référence une fois), les quatre lectures. Il n'y a rien à calculer ici (R3) : chaque nombre est
celui du moteur ; le développement des formules est écrit par le moteur (``developpement.py``), la page est composée par
``note_a3_textes.py``.

Les mots et les écritures sont ceux de l'écran, repris tels quels (R2) : le point gouvernant et ses ex æquo, les
propositions d'un verdict interrompu, les efforts écrits sont ceux de la carte (``api_web/soudures_carte``) ; un nombre a
la virgule, l'espace fine des milliers et le vrai signe moins « − ».

NA4 4/7 (13/12/2026) : les blocs de la note A4 d'avant (le groupe, le transport, le point critique, la projection, la
vérification, la conclusion, les annexes A1, A2, A4) sont retirés avec elle — leurs contrôles lisent la note A3.
"""
import html
import re
from typing import Dict, List, Optional, Tuple

from . import controles as CT
from . import criteres as K


def site():
    """Les compositions de l'ÉCRAN que la note reprend (R2) : ``soudures_phrase`` (la phrase, les nombres écrits) et
    ``soudures_carte`` (le point et ses ex æquo, le transport, les propositions). Importées à l'appel : le moteur des
    soudures se charge sans le site ; la note, elle, est un peintre du site comme l'écran."""
    from api_web import soudures_carte as CA
    from api_web import soudures_phrase as SP
    return SP, CA


# le statut du moteur (``controles``) dans la pastille et la conclusion ; sa couleur dans la palette du kit
STATUTS = {CT.CONFORME: ("CONFORME", "ok"), CT.NON_CONFORME: ("NON CONFORME", "ko"), CT.A_VERIFIER: ("À VÉRIFIER", "att"),
           CT.A_CORRIGER: ("À CORRIGER", "att"), CT.IMPOSSIBLE: ("CALCUL IMPOSSIBLE", "mut")}
SANS_CHARGE = ("CHARGE À POSER", "mut")
PIECE_A_CHOISIR = ("PIÈCE À CHOISIR", "mut")
LECTURES = (("directionnelle", "EC3 directionnelle"), ("simplifiee", "EC3 simplifiée"), ("bureau", "Bureau k {k} (service)"),
            ("bureau_equiv", "fvw,d/γF (indicatif)"))


_BALISE = re.compile(r"</?[a-zA-Z][^>]*>")


def _sans_html(t: str) -> str:
    """Un texte de l'ÉCRAN écrit comme la note : ses balises retirées, puis ses entités dites — dans cet ordre, pour qu'un
    « < » du texte ne soit jamais pris pour une balise. La note écrit ses symboles en ligne (« Vy ») : l'indice de l'écran
    (« V<sub>y</sub> », étape 5) s'imprimait tel quel dans le bandeau des deux plats symétriques (réunion du 26/12/2026)."""
    return html.unescape(_BALISE.sub("", t))


def calcule(res: Dict) -> bool:
    return res.get("statut") in (CT.CONFORME, CT.NON_CONFORME, CT.A_VERIFIER) and res.get("gouvernant") is not None


# ------------------------------------------------------------------ le bandeau
def titre(cas: Dict, res: Dict) -> str:
    """Le titre de la feuille : « S1 — <la phrase> » — la phrase de l'écran, composée à un seul endroit (R2). Un cas qui
    porte le nom par défaut de son gabarit (« C3 · Console fléchie », une note de l'écran Streamlit) : la phrase seule,
    qui le dit déjà (« Console fléchie C3 · … »)."""
    from . import configurations as CF
    SP, _ = site()
    nom = str(cas.get("nom") or "")
    phrase = SP.texte(cas, res, nom)
    cfg = cas.get("config")
    if not nom or (cfg in CF.CONFIGS and nom == f"{cfg} · {CF.CONFIGS[cfg]['libelle']}"):
        return phrase
    return f"{nom} — {phrase}"


def charge_posee(cas: Dict) -> bool:
    """Une charge est posée (une charge nulle aussi) ; « charge ? » de l'écran : pas encore — aucun taux n'est écrit."""
    SP, _ = site()
    return SP.sorte(cas) != "neuf" and not SP.charge_absente(cas)


def statut(cas: Dict, res: Dict) -> Tuple[str, Optional[str], str]:
    """(le mot du statut, le taux écrit ou None, sa couleur) : la pastille ET la conclusion — un seul ``statut``."""
    SP, _ = site()
    if SP.sorte(cas) == "neuf":
        return PIECE_A_CHOISIR[0], None, PIECE_A_CHOISIR[1]
    if SP.charge_absente(cas) and res.get("statut") not in (CT.IMPOSSIBLE, CT.A_CORRIGER):
        return SANS_CHARGE[0], None, SANS_CHARGE[1]
    mot, coul = STATUTS.get(res.get("statut"), ("CALCUL IMPOSSIBLE", "mut"))
    return mot, (res.get("taux_texte") if calcule(res) else None), coul


def _efforts_kn(e: Dict) -> str:
    _, CA = site()
    return _sans_html(CA._efforts(e))


def actions(cas: Dict, res: Dict) -> str:
    """D'où viennent les efforts (cahier § 5, « les exports indiquent si les actions sont données pour le groupe entier ou
    un seul plat ») : « actions de calcul du groupe entier », « ½ par plat (symétrie établie) · charge totale … · par
    plat … », « actions de chaque plat » ; en méthode du bureau, des efforts de SERVICE."""
    m = res.get("methode")
    nature = "efforts de service" if (m is not None and m.mode == K.ELS) else "actions de calcul"
    dp = res.get("deux_plats") or {}
    if dp.get("mode") == "symetrie" and not dp.get("refus"):
        tot = (dp.get("total") or {}).get("efforts") or {}
        pp = ((dp.get("par_plat") or [{}])[0]).get("efforts") or {}
        return f"½ par plat (symétrie établie) · charge totale {_efforts_kn(tot)} · par plat {_efforts_kn(pp)}"
    if dp.get("mode") == "par_plat":
        return f"{nature} de chaque plat"
    if dp.get("mode") == "symetrie":
        return f"{nature} du groupe entier · partage ½ refusé"
    return f"{nature} du groupe entier"


# ------------------------------------------------------------------ 2 · les cordons
def cordons(cas: Dict, res: Dict) -> Tuple[List[Tuple], Optional[Tuple]]:
    """Le tableau des cordons tels que l'utilisateur les nomme : (cordon, L déposée, Leff, a, passe, taux ou None, mot) et la
    ligne Σ. Les cordons libres (un préréglage, « Personnaliser ») : un par élément soudé, sa passe ; un gabarit : ses
    soudures. Un verdict INTERROMPU n'a pas de taux : ses cordons saisis, et « doublon » sur ceux qui se recouvrent (avant,
    la note écrivait « aucun cordon utile »)."""
    SP, _ = site()
    rows: List[Tuple] = []
    sans_taux = not charge_posee(cas)              # (« charge ? » : la géométrie, aucun taux)
    passes = res.get("passes") or []
    num = {}
    for k, p in enumerate(passes):
        for i in p.get("elements") or []:
            num[i] = k + 1
    doubles = {i for d in res.get("doublons") or [] if d.get("nature") != "admis" for i in (d.get("elements") or [])}
    els = res.get("elements")
    if els:
        for el in els:
            if not el.get("actif", True) or not el.get("cordons"):
                continue
            rows.append((el.get("ensemble") or el.get("nom") or f"cordon {el['index'] + 1}", el.get("l_depose"), el.get("l_eff"), el.get("a"),
                         num.get(el["index"]), None if sans_taux else el.get("taux"), "doublon" if el["index"] in doubles else ""))
    elif res.get("chaines"):
        for ch in res["chaines"]:
            rows.append((ch["nom"], ch.get("l"), ch.get("l_eff"), ch.get("a"), None, None if sans_taux else ch.get("taux"), ""))
    else:
        vus: Dict[str, List] = {}
        for r in res.get("cordons_saisis") or []:
            if r.get("ligne_bande") and r.get("ligne_bande") != "face":
                continue
            nom = r.get("chaine") or r["nom"]
            el_i = r.get("element", -1)
            if nom not in vus:
                vus[nom] = [nom, 0.0, 0.0, r.get("a"), num.get(el_i), None, "doublon" if el_i in doubles else ""]
            vus[nom][1] += float(r.get("l") or 0.0)
            vus[nom][2] += float(r.get("l_eff") or 0.0)
        rows = [tuple(v) for v in vus.values()]
    if not rows:
        return [], None
    tot = ("Σ", sum(float(r[1] or 0.0) for r in rows), sum(float(r[2] or 0.0) for r in rows), None, None, None, "")
    return rows, tot


def par_cordon(rows: List[Tuple]) -> List[Tuple]:
    """Les lignes de ``cordons``, les tronçons d'un même cordon réunis (« cordon 1 · 30 tronçons ») : leurs longueurs additionnées,
    leur gorge, le plus grand de leurs taux — le tableau d'une note que ses tronçons feraient déborder (``Resultat.forme``)."""
    siens: Dict[str, List[Tuple]] = {}
    for r in rows:
        siens.setdefault(str(r[0]).split(" · tronçon ")[0], []).append(r)
    out = []
    for nom, rs in siens.items():
        taux = [r[5] for r in rs if r[5] is not None]
        out.append(rs[0] if len(rs) == 1 else (f"{nom} · {len(rs)} tronçons", sum(float(r[1] or 0.0) for r in rs), sum(float(r[2] or 0.0) for r in rs),
                                               rs[0][3], rs[0][4], max(taux) if taux else None, rs[0][6]))
    return out


def reunir(controles: List[Dict]) -> List[Dict]:
    """Les contrôles qui ne diffèrent que par le nom de leur cordon, en un seul (« cordon 1, cordon 2 : soudure bout à bout
    discontinue … ») : la forme la plus courte de la note (``Resultat.forme``)."""
    groupes: Dict[Tuple, List[Tuple[Dict, str]]] = {}
    for c in controles:
        tete, _, nom = c["cle"].partition(":")
        motif = tuple(c[k].replace(nom, "\0") for k in ("texte", "court")) if nom else ("",)
        groupes.setdefault((tete, c["etat"], c["ref"]) + motif if all("\0" in x for x in motif) else (c["cle"], len(groupes)), []).append((c, nom))
    out = []
    for siens in groupes.values():
        c, nom = siens[0]
        noms = ", ".join(n for _, n in siens)
        out.append(c if len(siens) == 1 else dict(c, **{k: c[k].replace(nom, noms) for k in ("texte", "court")}))
    return out


_INDICE = re.compile(r"(?<=[^\W\d_])_(?=[^\W_])")
# un symbole du moteur écrit avec son indice, « M_x », « l_eff », « f_vw,d » (l'écran le compose, Mₓ :
# ``api_web/soudures._texte_indices``) : la note l'écrit EN LIGNE, « Mx », « fvw,d », comme tous ses symboles (« Mz,G »,
# « My,R ») — lot DH, étape 4, P8 (reliquat 40 : les moments), puis étape 5 (S3 point 5 : tous). Un symbole d'une lettre
# seulement : un nom saisi (« plat_A ») reste tel quel.
_SYMBOLE = re.compile(r"(?<!\w)([^\W\d_])_([^\W_]+(?:,[^\W_]+)*)")
# la longueur d'un cordon est « L » et « Leff » dans la note (son tableau des cordons, « Leff = L − 2a ») ; le moteur et
# l'écran la nomment l et l_eff : un seul nom par document
_LONGUEUR = re.compile(r"(?<!\w)l(_eff)?(?= (?:[=<>≤≥]|− 2a))")


def ecrire(texte: str) -> str:
    """Un texte du moteur tel que la note l'écrit : ses symboles en ligne (« M_x » → « Mx », « f_vw,d » → « fvw,d »), la
    longueur d'un cordon par ses noms de la note (« l = 500 mm, l_eff = 480 mm » → « L = 500 mm, Leff = 480 mm »)."""
    t = _LONGUEUR.sub(lambda m: "Leff" if m.group(1) else "L", texte)
    return _SYMBOLE.sub(r"\1\2", t)


# ------------------------------------------------------------------ la conclusion
def raison(res: Dict) -> str:
    """Pourquoi la note ne conclut pas sur un taux : ce qui interrompt le verdict (« à corriger » : le contrôle « données »
    dépassé — un doublon, deux faces à déclarer, un partage refusé), ou le refus du moteur (son premier message)."""
    if res.get("statut") != CT.IMPOSSIBLE:
        c = next((c for c in res.get("controles", []) if c["famille"] == CT.DONNEES and c["etat"] == CT.DEPASSE), None)
        if c:
            return c["texte"]
    return (res.get("messages") or ["Calcul impossible."])[0]


# la référence qu'un texte de contrôle écrit déjà à sa fin : « … à confirmer (§4.3.2.2(1)) » — une parenthèse imbriquée
# comprise (NA4 4/7 : « (§4.3.2.2(1)) » échappait à l'expression d'avant, et la référence s'écrivait deux fois)
_REF_FIN = re.compile(r"\s*\((?:§|EN )(?:[^()]|\([^()]*\))*\)\s*$")


def avec_ref(c: Dict) -> str:
    """Le texte court d'un contrôle, puis sa référence UNE fois (celle que le texte écrit à sa fin laisse la place à celle
    du contrôle)."""
    txt = c.get("court") or c["texte"]
    return _REF_FIN.sub("", txt) + f" ({c['ref']})" if c.get("ref") else txt


def ligne_reserve(c: Dict) -> str:
    """Une réserve ouverte en une ligne : son texte court, puis sa référence UNE fois. (07/12/2026, relecture : « À vérifier :
    soudure partielle sur tube : détail à vérifier (§4.3.2.2, §4.12) (EN 1993-1-8 §4.3.2.2, §4.12) » — l'état dit deux fois,
    la référence deux fois.)"""
    txt = c.get("court") or c["texte"]
    if c.get("ref"):
        txt = _REF_FIN.sub("", txt)
    pre = "Non conforme" if c["etat"] == CT.DEPASSE else "À vérifier"
    ligne = txt[:1].upper() + txt[1:] if pre.lower() in txt.lower() else f"{pre} : {txt}"
    return ligne + (f" ({c['ref']})" if c.get("ref") else "")


# ------------------------------------------------------------------ annexes
def a3_lectures(cas: Dict, res: Dict) -> List[Tuple[str, Optional[float], str, bool]]:
    """A3 · les quatre lectures de la même soudure sous les mêmes efforts, chacune à SON point (le plus grand des points
    que le moteur a vérifiés) ; la méthode choisie marquée."""
    SP, _ = site()
    pts = res.get("points") or []
    comp = res.get("comparaison") or {}
    if not pts or not comp or res.get("pleine"):
        return []
    m = res["methode"]
    choisie = "bureau" if m.mode == K.ELS else ("simplifiee" if m.ec == K.SIMPLIFIEE else "directionnelle")
    out = []
    for cle, lib in LECTURES:
        if comp.get(cle) is None:
            continue
        p = max(pts, key=lambda q: q.get(f"taux_{cle}", -1.0))
        out.append((lib.format(k=SP.nb(m.k)), comp[cle], f"{p['cordon']}, {p['position']}", cle == choisie))
    return out
