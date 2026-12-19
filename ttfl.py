#!/usr/bin/env python3
"""
TTFL Assistant - aide au choix quotidien pour la TTFL (fantasy NBA).

Commandes :
  python ttfl.py update                 # telecharge/actualise les box scores, le calendrier, les blessures
  python ttfl.py report                 # genere ttfl_dashboard.html pour ce soir (date US/Eastern)
  python ttfl.py report --date 2026-11-03
  python ttfl.py pick "Nikola Jokic"    # enregistre ton pick du jour (verrou 30 jours)
  python ttfl.py unpick --date 2026-11-03
  python ttfl.py picks                  # liste tes picks
  python ttfl.py demo                   # genere un jeu de donnees fictif pour tester l'outil

Score TTFL = PTS + REB + AST + STL + BLK + TIRS REUSSIS + 3PTS REUSSIS + LF REUSSIS
             - (BALLES PERDUES + TIRS RATES + 3PTS RATES + LF RATES)
"""
from __future__ import annotations

import argparse
import contextlib
import datetime as dt
import difflib
import io
import json
import re
import sys
import time
import unicodedata
import webbrowser
import zlib
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
DATA = HERE / "data"
ET = ZoneInfo("America/New_York")
PARIS = ZoneInfo("Europe/Paris")
NEW_YORK = ZoneInfo("America/New_York")
AUTO_START_HOUR = 9          # mise a jour automatique (commande auto, lancee chaque heure par le planificateur) : rien avant 9 h (heure de Paris)
AUTO_MANDATORY_HOURS = (9, 17)   # passages obligatoires : au moins la mise a jour legere, meme jour sans match ou apres le 1er match
AUTO_DOWNLOAD_NAME = "TTFL.html"   # copie de la page dans Telechargements, toujours sous le meme nom (a mettre en favori)

# --------------------------------------------------------------------------
# Reglages (modifie-les a ta guise)
# --------------------------------------------------------------------------
W_L10, W_L30, W_SEASON = 1 / 3, 1 / 3, 1 / 3   # poids de la projection de base (backtest 2025-26 : 40/30/30 est nettement moins precis, dans les deux periodes)
# --- Correction du petit echantillon (debut de saison) ---
MIN_GAMES_CURRENT = 3   # en dessous, la nouvelle saison est ignoree (1-2 matchs = du bruit)
MIN_L10_GAMES, MIN_L30_GAMES = 2, 3   # une fenetre 10 j / 30 j n'entre dans la base qu'avec au moins ce nombre de matchs (1 match = un coup de chaud)
SPLIT_K = 100.0         # domicile / repos : on applique la fraction n / (n + K) de l'ecart observe. Retenu apres backtest 2025-26 : toute valeur K >= 160 equivaut a 'aucun ajustement' (ecart de RMSE < 0,01), K < 80 degrade nettement
FULL_TRUST_GAMES = 12   # a partir de 12 matchs, la saison en cours compte a 100 % (avant : n / 12)
# --- Best pick de l'equipe (simulation) ---
N_SIM = 4000            # nombre de soirees simulees par equipe
MOVER_SPREAD = 1.15     # incertitude elargie pour un joueur arrive d'une autre equipe (tant qu'il a < 12 matchs)
# Regles de l'utilisateur : Doubtful = Out ; Questionable = 1 chance sur 2 ; Probable = joue.
# "DTD" (Day-To-Day) est le statut vague d'ESPN : traite comme Questionable, par prudence.
P_PLAY = {"OUT": 0.0, "DOUBTFUL": 0.0, "QUESTIONABLE": 0.5, "DTD": 0.5, "PROBABLE": 0.97, "AVAILABLE": 0.97}
PROJ_UNCERTAINTY = 5.0  # incertitude (en points TTFL) sur la projection elle-meme, ajoutee a chaque tirage
TOP_KAPPA = 0.15        # TOP 10 DU SOIR (profil equilibre) : penalite de risque = TOP_KAPPA x (ecart-type des scores du joueur - ecart-type median du jour)
TOP_BEST_W = 0.04       # TOP 10 : bonus « plafond » = TOP_BEST_W x (% de chances d'avoir le meilleur score de son equipe - mediane du jour), borne a +- TOP_BEST_CAP points
TOP_BEST_CAP = 1.5      # (reglages prudents, non valides sur donnees reelles : section 7 du backtest)
P_PLAY_DEFAULT = 0.95   # joueur sans statut : 5 % de risque de ne pas jouer (repos, malaise de derniere minute...)
# --- Redistribution quand un joueur cle est absent (mesuree sur les box scores) ---
USE_REDISTRIBUTION = True
REDIS_MIN_MPG = 20       # joueur "cle" : au moins 20 minutes de moyenne
REDIS_STARTER_MPG = 26   # un recepteur est "titulaire" a partir de 26 minutes de moyenne, sinon "rotation"
REDIS_BETA_MAX = 0.6     # un coequipier ne recupere jamais plus de 60 % des points TTFL d'un absent
REDIS_PRIOR_ROWS = 300   # poids (en lignes) du taux general quand on estime un role precis
K_PAIR = 15              # poids (en matchs sans la star) de la regle generale face a la mesure "avec / sans" d'un duo (bruitee)
REDIS_MODEL = "equipe"   # "equipe" : chaque joueur cle absent ajoute REDIS_GAMMA points a tous ses coequipiers (1 parametre).
                         # "joueur" : gain par poste / role / duo (ancien modele, non demontre par le backtest 2025-26)
REDIS_GAMMA = 1.5        # points TTFL gagnes par chaque coequipier pour chaque joueur cle absent (lu sur le backtest 2025-26 :
                         # ecart reel de -1,6 a 0 absent, -0,7 a 1, +0,9 a 2, +2,3 a 3 et plus)
REDIS_STRENGTH = 0.25    # MODELE "joueur" UNIQUEMENT (sans effet avec REDIS_MODEL = "equipe", le modele retenu) : multiplie les gains par poste/role
GAMMA_BY_MINUTES = False  # False : REDIS_GAMMA pour tous les coequipiers. True : le gain depend des minutes du coequipier (forme mesuree sur les box scores 2025-26,
                          # a n'activer qu'apres validation par le backtest, section 5)
GAMMA_SHAPE = ((0, 12, 0.97), (12, 18, 1.33), (18, 24, 1.07), (24, 30, 0.83), (30, 99, 0.80))   # multiplicateur de REDIS_GAMMA selon les minutes du coequipier
REDIS_UNANNOUNCED = 0.0  # risque (par joueur cle SANS statut) d'absence imprevue pris en compte dans l'AJUSTEMENT. 0 = on ne modelise que les absents annonces ; ex. 0.05 pour 5 %
REDIS_EMB_FACTOR = 1.0   # multiplie le RETRAIT de l'effet d'absences passees deja present dans les moyennes (1 = meme valeur que les gains)
KEY_MIN_CUR = 5          # joueur cle : au moins 5 matchs AVEC SON EQUIPE ACTUELLE cette saison pour juger ses minutes...
KEY_MIN_PREV = 10        # ... sinon au moins 10 matchs avec cette equipe la saison precedente (jamais l'historique d'une autre equipe)
REDIS_CAP_PTS = 10.0     # gain maximal ajoute a un joueur par les absences, en points TTFL
HISTORY_DAYS = 3         # jours passes gardes dans la page (score reel vs projection annoncee)
HISTORY_PREV_BELOW = 3  # historique : on affiche aussi la saison precedente tant que le joueur a moins de matchs
K_OPP = 45            # lissage du matchup poste vs equipe CORRIGE du niveau des joueurs : ecart x n / (n + K), ou n est l'effectif (voir OPP_SHRINK_EFFECTIVE). Optimum statistique mesure ~57-70 (python ttfl.py fiabilite) ; 45 volontairement moins bride (cout < 0,1 point2)
K_OPP_RAW = 90        # idem pour la mesure BRUTE (OPP_ADJUST_PLAYERS = False) : sigma2/tau2 mesure le 7 nov. 2026
OPP_ADJUST_PLAYERS = True      # True : on mesure ce que l'equipe concede PAR RAPPORT AU NIVEAU HABITUEL des joueurs qui l'ont affrontee (corrige les adversaires deja rencontres) ; False : score brut
OPP_SHRINK_EFFECTIVE = True    # True : n = effectif PONDERE (matchs de la saison en cours + OPP_PRIOR_WEIGHT x matchs de la precedente) ; False : nombre brut des deux saisons (ancien calcul)
OPP_WEIGHT = 1.0      # influence du matchup poste vs equipe dans la projection
MIN_ROTATION = 18     # minutes mini pour compter dans les moyennes "poste vs equipe" (un quart-temps et demi ; 20 avant : trop peu de pivots, 0,7 performance par match). Ne concerne PAS le joueur "cle" des absences (REDIS_MIN_MPG)
MIN_MPG = 12          # minutes moyennes mini pour apparaitre dans la liste
OPP_PRIOR_WEIGHT = 0.0    # poids d'UN match de la saison precedente dans les moyennes "poste vs equipe" (1 = un match de la saison en cours ; 0 = saison en cours SEULE).
                          # 0 : decision de l'utilisateur (7 nov. 2026) - les effectifs ont beaucoup change (transferts), la saison passee ne dit rien de la defense actuelle d'une equipe.
                          # Mesure (python ttfl.py fiabilite) : bruit d'un score 13,8 ; ecart reel entre equipes 1,45 -> avec une seule source, le lissage optimal est K = sigma2/tau2 ~ 90.
OPP_ALTS = ()             # alternatives de OPP_PRIOR_WEIGHT evaluees par le backtest (renseigne seulement par la commande backtest)
PREV_SEASON_WEIGHT = 0.5   # poids de la saison precedente dans les splits (utile en debut de saison)
LOCK_DAYS = 30        # un joueur pick est indisponible les 30 jours suivants

# Filtre "exo" : joueurs retires de la liste quand on coche le filtre (comparaison sans accents ni majuscules)
EXO_PLAYERS = [
    "Damian Lillard",
    "Deni Avdija",
    "Ja Morant",
    "Donovan Clingan",
    "Brandon Ingram",
    "Darius Garland",
    "Jaren Jackson Jr.",
    "Lauri Markkanen",
    "Keyonte George",
    "Jusuf Nurkic",
    "Domantas Sabonis",
    "Luka Doncic",
    "Austin Reaves",
    "Walker Kessler",
    "Kyrie Irving",
    "Cooper Flagg",
    "Nikola Jokic",
    "Jamal Murray",
    "DeMar DeRozan",
    "Aaron Gordon",
    "Zion Williamson",
    "Dejounte Murray",
    "Trey Murphy III",
    "Saddiq Bey",
    "Kevin Durant",
    "Alperen Sengun",
    "Amen Thompson",
    "Victor Wembanyama",
    "De'Aaron Fox",
    "Stephon Castle",
    "Devin Booker",
    "Mark Williams",
    "Miles Bridges",
    "Shai Gilgeous-Alexander",
    "Jalen Williams",
    "Chet Holmgren",
    "Anthony Edwards",
    "LaMelo Ball",
    "Rudy Gobert",
    "Stephen Curry",
    "Jimmy Butler",
    "James Harden",
    "Kristaps Porzingis",
    "Tyler Herro",
    "Kevin Porter Jr.",
    "Ryan Rollins",
    "Josh Giddey",
    "Norman Powell",
    "Tre Jones",
    "Donovan Mitchell",
    "Jarrett Allen",
    "Evan Mobley",
    "Jayson Tatum",
    "Paul George",
    "Jalen Johnson",
    "Onyeka Okongwu",
    "Nickeil Alexander-Walker",
    "Giannis Antetokounmpo",
    "Bam Adebayo",
    "Brandon Miller",
    "Kon Knueppel",
    "Jalen Brunson",
    "OG Anunoby",
    "Karl-Anthony Towns",
    "Paolo Banchero",
    "Franz Wagner",
    "Desmond Bane",
    "Nikola Vucevic",
    "Michael Porter Jr.",
    "Julius Randle",
    "Tyrese Haliburton",
    "Pascal Siakam",
    "Ivica Zubac",
    "Andrew Nembhard",
    "Cade Cunningham",
    "Jalen Duren",
    "Scottie Barnes",
    "Kawhi Leonard",
    "RJ Barrett",
    "Immanuel Quickley",
    "Joel Embiid",
    "Tyrese Maxey",
    "LeBron James",
    "Jaylen Brown",
    "Trae Young",
    "Anthony Davis",
    "Alex Sarr",
    "Deandre Ayton",
]

UA = {"User-Agent": "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 Chrome/124 Safari/537.36"}
SCHED_URL = "https://cdn.nba.com/static/json/staticData/scheduleLeagueV2.json"
ESPN_INJ_URL = "https://site.api.espn.com/apis/site/v2/sports/basketball/nba/injuries"

LOG_COLS = ["PLAYER_ID", "PLAYER_NAME", "TEAM_ID", "TEAM_ABBREVIATION", "GAME_ID", "GAME_DATE",
            "MATCHUP", "MIN", "FGM", "FGA", "FG3M", "FG3A", "FTM", "FTA", "REB", "AST", "TOV",
            "STL", "BLK", "PTS", "SEASON_YEAR"]

TEAMS = ("ATL BOS BKN CHA CHI CLE DAL DEN DET GSW HOU IND LAC LAL MEM MIA MIL MIN NOP NYK OKC "
         "ORL PHI PHX POR SAC SAS TOR UTA WAS").split()
CONF = {t: "Est" for t in "ATL BOS BKN CHA CHI CLE DET IND MIA MIL NYK ORL PHI TOR WAS".split()}
CONF.update({t: "Ouest" for t in "DAL DEN GSW HOU LAC LAL MEM MIN NOP OKC PHX POR SAC SAS UTA".split()})

# Ligue Exo TTFL : "nuits a themes" (dates = journees TTFL, c'est-a-dire la date US). filter=True : il faut picker parmi une categorie de joueurs.
# Aucun theme ne modifie un score TTFL : les moyennes et les stats restent calculees sur les vrais scores.
THEME_NIGHTS = {
    "2026-12-02": dict(kind="ouest", short="Ouest", title="Soirée Ouest", text="Ne pick que des joueurs de l'Ouest.", filter=True),
    "2026-12-25": dict(kind="x2", short="Noël ×2", title="Cadeau de Noël", text="Les points sont doublés.", filter=False),
    "2027-01-07": dict(kind="est", short="Est", title="Soirée Est", text="Ne pick que des joueurs de l'Est.", filter=True),
    "2027-01-22": dict(kind="top3", short="Top 3", title="Les trois meilleures franchises",
                       text="Ne pick que des joueurs des trois meilleures franchises au bilan de chaque conférence.", filter=True),
    "2027-02-18": dict(kind="x2", short="×2", title="Soirée ×2", text="Tous les points sont doublés.", filter=False),
    "2027-02-19": dict(kind="moins20", short="< 20 = 0", title="Soirée < 20", text="Tous les points en dessous de 20 valent 0.", filter=False),
    "2027-03-20": dict(kind="rookies", short="Rookies", title="La nuit des rookies", text="La nuit des rookies : ne pick que des rookies.", filter=True),
}
THEME_NIGHTS_REAL = dict(THEME_NIGHTS)     # copie : la demo remplace THEME_NIGHTS par des dates fictives, sans toucher au calendrier reel


# --------------------------------------------------------------------------
# Utilitaires
# --------------------------------------------------------------------------
def today_et() -> dt.date:
    return dt.datetime.now(ET).date()


def season_of(d) -> str:
    y = d.year if d.month >= 9 else d.year - 1
    return f"{y}-{(y + 1) % 100:02d}"


def prev_season(s: str) -> str:
    y = int(s[:4]) - 1
    return f"{y}-{(y + 1) % 100:02d}"


def norm(name: str) -> str:
    """Normalise un nom pour rapprocher NBA / ESPN / saisie manuelle."""
    n = unicodedata.normalize("NFKD", str(name)).encode("ascii", "ignore").decode().lower()
    n = n.replace(".", "").replace("'", "").replace("’", "")
    n = re.sub(r"[^a-z ]", " ", n)
    return " ".join(t for t in n.split() if t not in {"jr", "sr", "ii", "iii", "iv"})


def norm_status(s: str) -> str:
    s = str(s).lower()
    if "out" in s:
        return "OUT"
    if "doubt" in s:
        return "DOUBTFUL"
    if "question" in s:
        return "QUESTIONABLE"
    if "probable" in s:
        return "PROBABLE"
    if "day" in s:
        return "DTD"
    return s.upper()


def r1(x):
    try:
        if x is None or pd.isna(x):
            return None
        return round(float(x), 1)
    except (TypeError, ValueError):
        return None


def wmean(x, w) -> float:
    return float(np.average(x, weights=w)) if len(x) else float("nan")


def add_ttfl(df: pd.DataFrame) -> pd.DataFrame:
    df["ttfl"] = (df.PTS + df.REB + df.AST + df.STL + df.BLK + df.FGM + df.FG3M + df.FTM
                  - df.TOV - (df.FGA - df.FGM) - (df.FG3A - df.FG3M) - (df.FTA - df.FTM))
    return df


def retry(fn, tries=3, wait=6):
    for i in range(tries):
        try:
            return fn()
        except Exception as e:  # noqa: BLE001
            print(f"   ! {type(e).__name__}: {str(e)[:150]}")
            if i == tries - 1:
                raise
            time.sleep(wait * (i + 1))


def load_logs() -> pd.DataFrame:
    p = DATA / "logs.csv"
    return pd.read_csv(p, dtype={"GAME_ID": str}) if p.exists() else pd.DataFrame()


POS_OVERRIDES: dict[str, str] = {        # corrections PERMANENTES de poste (G, F ou C), fournies par l'utilisateur le 7 nov. 2026 (+ 23 le 22 nov.). Complete par data/postes_override.csv (colonnes : name,pos)
    # -> pivots (C)
    "Onyeka Okongwu": "C", "Moritz Wagner": "C", "Danny Wolf": "C", "Moussa Diabaté": "C", "Jalen Smith": "C", "Zach Collins": "C", "Tobe Awaka": "C",
    "Morez Johnson Jr.": "C", "Marvin Bagley III": "C", "Daron Holmes II": "C", "Paul Reed": "C", "Tolu Smith": "C", "Draymond Green": "C", "Charles Bassey": "C",
    "Graham Ike": "C", "Isaiah Jackson": "C", "Baba Miller": "C", "Kevon Looney": "C", "Isaiah Stewart": "C", "Olivier-Maxence Prosper": "C", "Taylor Hendricks": "C",
    "Joan Beringer": "C", "Adem Bona": "C", "Oso Ighodaro": "C", "Domantas Sabonis": "C", "Victor Wembanyama": "C", "Trayce Jackson-Davis": "C",
    "Jaren Jackson Jr.": "C", "Josh Minott": "C", "Daniel Gafford": "C",
    # -> ailiers (F)
    "Kobe Sanders": "F", "Max Strus": "F", "Gradey Dick": "F", "Jaime Jaquez Jr.": "F", "Jalen Williams": "F", "Kenrich Williams": "F",
    "Jaylen Brown": "F", "Dillon Brooks": "F", "Jordan Goodwin": "F", "Micah Potter": "F", "Devin Vassell": "F", "Josh Okogie": "F", "Bilal Coulibaly": "F",
    "Dyson Daniels": "F", "Luguentz Dort": "F", "Naz Reid": "F", "Sion James": "F", "Evan Mobley": "F", "Peyton Watson": "F",
    "Jaylon Tyson": "F", "DeMar DeRozan": "F", "Aaron Nesmith": "F",
    # -> arrieres (G)
    "Luka Dončić": "G",
    # 22 nov. 2026 : poste joue comme titulaire depuis le debut de saison (python ttfl.py postes-check), valide par l'utilisateur
    "Matisse Thybulle": "F", "Ausar Thompson": "F", "Kyshawn George": "F", "Stephon Castle": "F", "AJ Dybantsa": "G",
    "Josh Hart": "F", "Mikal Bridges": "G", "Jordan Walsh": "G", "Cooper Flagg": "G", "Herbert Jones": "G", "Caleb Martin": "F",
    "Ajay Mitchell": "F", "Josh Green": "F", "Karlo Matković": "C", "Anthony Black": "F", "Sidy Cissoko": "F",
    "Aday Mara": "F", "Tyrese Proctor": "F", "Chet Holmgren": "F", "Pelle Larsson": "F", "Kevin Huerter": "F",
    # 16 dec. 2026 : demande de l'utilisateur
    "Brandon Miller": "F", "Duncan Robinson": "F", "Jaylin Williams": "C", "Sandro Mamukelashvili": "C", "Collin Murray-Boyles": "C",
}
POS_ALIASES = {"G": "G", "PG": "G", "SG": "G", "GUARD": "G", "ARRIERE": "G", "F": "F", "SF": "F", "PF": "F", "FORWARD": "F", "AILIER": "F", "C": "C", "CENTER": "C", "PIVOT": "C"}
POS_OVERRIDE_INFO: dict = {"asked": 0, "matched": 0, "changed": 0, "unmatched": [], "bad": []}
TRADE_INFO: dict = {"moved": [], "espn": 0}


def load_pos_overrides() -> dict[str, str]:
    """{nom normalise : poste G/F/C} : constante POS_OVERRIDES + fichier data/postes_override.csv (le fichier l'emporte)."""
    raw = dict(POS_OVERRIDES)
    f = DATA / "postes_override.csv"
    bad = []
    if f.exists():
        try:
            for _, r in pd.read_csv(f, dtype=str).iterrows():
                if isinstance(r.get("name"), str) and isinstance(r.get("pos"), str):
                    raw[r["name"].strip()] = r["pos"]
        except Exception as e:
            bad.append(f"postes_override.csv illisible ({type(e).__name__})")
    out = {}
    for name, pos in raw.items():
        code = POS_ALIASES.get(str(pos).strip().upper())
        if code:
            out[norm(name)] = code
        else:
            bad.append(f"{name} : poste '{pos}' inconnu (G, F ou C)")
    POS_OVERRIDE_INFO["bad"] = bad
    return out


def load_players() -> pd.DataFrame:
    p = DATA / "players.csv"
    df = pd.read_csv(p) if p.exists() else pd.DataFrame(columns=["PLAYER_ID", "NAME", "TEAM", "POS"])
    ov = load_pos_overrides()
    POS_OVERRIDE_INFO.update(asked=len(ov), matched=0, changed=0, unmatched=[])
    df["POS_SRC"] = "nba"
    if ov and len(df):
        key = df.NAME.map(norm)
        hit = key.isin(ov)
        new = key.map(ov)
        POS_OVERRIDE_INFO.update(matched=int(key[hit].nunique()), changed=int((hit & (df.POS != new)).sum()),
                                 unmatched=sorted(k for k in ov if k not in set(key)))
        df.loc[hit, "POS"] = new[hit]
        df.loc[hit, "POS_SRC"] = "manuel"
    return df


ESPN_TEAMS_URL = "https://site.api.espn.com/apis/site/v2/sports/basketball/nba/teams"


def refresh_espn_rosters(max_age_h: float = 0, verbose: bool = True) -> int:
    """Effectifs actuels des 30 equipes sur ESPN -> data/rosters_espn.json [{name, team, pos}].
    Sert a suivre les transferts (trades, signatures, joueurs coupes) sans stats.nba.com. Ne reecrit le fichier que si
    au moins 28 equipes ont repondu. max_age_h : ne rien faire si le fichier a moins de max_age_h heures. Renvoie le nombre de joueurs."""
    import requests
    path = DATA / "rosters_espn.json"
    if max_age_h and path.exists() and (time.time() - path.stat().st_mtime) < max_age_h * 3600:
        return 0
    teams = requests.get(ESPN_TEAMS_URL, headers=UA, timeout=20).json()["sports"][0]["leagues"][0]["teams"]
    out, ok = [], 0
    for t in teams:
        tid = t["team"]["id"]
        try:
            js = requests.get(f"{ESPN_TEAMS_URL}/{tid}/roster", headers=UA, timeout=20).json()
        except Exception:  # noqa: BLE001
            continue
        abbr = ((js.get("team") or {}).get("abbreviation") or t["team"]["abbreviation"])
        abbr = ESPN_FIX.get(abbr, abbr)
        ath = js.get("athletes") or []
        if ath and isinstance(ath[0], dict) and "items" in ath[0]:      # format groupe par poste
            ath = [x for g in ath for x in g.get("items", [])]
        for a in ath:
            if a.get("displayName"):
                out.append({"name": a["displayName"], "team": abbr, "pos": ((a.get("position") or {}).get("abbreviation") or "")})
        ok += 1
        time.sleep(0.1)
    if ok >= 28:
        path.write_text(json.dumps({"date": dt.datetime.now(PARIS).strftime("%Y-%m-%d %H:%M"), "teams": ok, "players": out}, ensure_ascii=False))
        if verbose:
            print(f"   effectifs ESPN : {ok} equipes, {len(out)} joueurs")
        return len(out)
    if verbose:
        print(f"   ! effectifs ESPN incomplets ({ok} equipes) : fichier precedent garde")
    return 0


def load_espn_rosters() -> dict:
    """{nom normalise : equipe} d'apres le dernier releve ESPN ({} s'il n'existe pas)."""
    p = DATA / "rosters_espn.json"
    if not p.exists():
        return {}
    try:
        js = json.loads(p.read_text())
    except Exception:  # noqa: BLE001
        return {}
    out = {}
    for r in js.get("players", []):
        out.setdefault(norm(r["name"]), r["team"])
    return out


def load_schedule() -> pd.DataFrame:
    frames = []
    for name in ("schedule.json", "schedule_espn.json"):
        p = DATA / name
        if p.exists():
            frames.append(pd.DataFrame(json.loads(p.read_text())))
    if not frames:
        return pd.DataFrame(columns=["id", "date", "utc", "home", "away"])
    df = pd.concat(frames, ignore_index=True)
    df["date"] = pd.to_datetime(df["date"])
    # si le calendrier NBA couvre un jour, on ignore la version ESPN de ce jour
    nba_days = set(df[~df.id.astype(str).str.startswith("espn")].date)
    df = df[~(df.id.astype(str).str.startswith("espn") & df.date.isin(nba_days))]
    return df.drop_duplicates("id").reset_index(drop=True)


def load_picks() -> dict:
    p = DATA / "picks.json"
    return json.loads(p.read_text()) if p.exists() else {}


def save_picks(picks: dict):
    DATA.mkdir(parents=True, exist_ok=True)
    (DATA / "picks.json").write_text(json.dumps(dict(sorted(picks.items())), indent=2, ensure_ascii=False))


# --------------------------------------------------------------------------
# Recuperation des donnees
# --------------------------------------------------------------------------
ESPN_SB_URL = "https://site.api.espn.com/apis/site/v2/sports/basketball/nba/scoreboard"
ESPN_SUM_URL = "https://site.api.espn.com/apis/site/v2/sports/basketball/nba/summary"
ODDS_START = "2025-12-17"   # premiere date ou ESPN garde les cotes des matchs termines (verifie le 13/11/2026)
ODDS_ROLES = ((28, "titulaires (28 min et +)"), (20, "rotation (20 a 28 min)"), (0, "banc (moins de 20 min)"))
ODDS_SPREAD_BINS = [(0, 3.5, "0 a 3"), (3.5, 7, "3,5 a 6,5"), (7, 10, "7 a 9,5"), (10, 14, "10 a 13,5"), (14, 99, "14 et +")]
ODDS_TOTAL_BINS = [(0, 220, "moins de 220"), (220, 230, "220 a 229,5"), (230, 240, "230 a 239,5"), (240, 999, "240 et +")]
ODDS_CHECK_DATES = ["2025-10-29", "2025-11-19", "2025-12-17", "2026-01-21", "2026-02-11", "2026-03-11", "2026-04-08", "2026-11-04", "2026-11-11"]
ESPN_FIX = {"GS": "GSW", "NY": "NYK", "SA": "SAS", "NO": "NOP", "UTAH": "UTA", "WSH": "WAS", "PHO": "PHX"}


def fetch_day_espn(target) -> list[dict]:
    """Matchs d'un jour donne via ESPN (solution de secours si le calendrier NBA est inaccessible)."""
    import requests
    r = requests.get(ESPN_SB_URL, params={"dates": target.strftime("%Y%m%d")}, headers=UA, timeout=20)
    r.raise_for_status()
    rows = []
    for ev in r.json().get("events", []):
        if (ev.get("season") or {}).get("type") not in (None, 2, 3, 5):
            continue  # pre-saison
        comp = ev["competitions"][0]
        t = {c["homeAway"]: ESPN_FIX.get(c["team"]["abbreviation"], c["team"]["abbreviation"])
             for c in comp["competitors"]}
        rows.append(dict(id="espn" + str(ev["id"]), date=target.strftime("%Y-%m-%d"), utc=ev.get("date", ""),
                         home=t["home"], away=t["away"], label=""))
    return rows


def fetch_schedule() -> list[dict]:
    import requests
    hdr = dict(UA, Referer="https://www.nba.com/", Origin="https://www.nba.com", Accept="application/json")
    r = requests.get(SCHED_URL, headers=hdr, timeout=30)
    r.raise_for_status()
    out = []
    for gd in r.json()["leagueSchedule"]["gameDates"]:
        for g in gd["games"]:
            h, a = g["homeTeam"].get("teamTricode"), g["awayTeam"].get("teamTricode")
            if not h or not a:
                continue
            out.append(dict(id=g["gameId"], date=g["gameDateEst"][:10], utc=g.get("gameDateTimeUTC", ""),
                            home=h, away=a, label=g.get("gameLabel", "")))
    return out


def fetch_injuries() -> list[dict]:
    import requests
    r = requests.get(ESPN_INJ_URL, headers=UA, timeout=20)
    r.raise_for_status()
    out = []
    for team in r.json().get("injuries", []):
        for i in team.get("injuries", []):
            name = (i.get("athlete") or {}).get("displayName")
            if not name:
                continue
            out.append(dict(name=name, status=i.get("status", ""), note=i.get("shortComment", ""),
                            team=team.get("displayName", "")))
    return out


OFFICIAL_INJ_URL = "https://ak-static.cms.nba.com/referee/injury/Injury-Report_{name}.pdf"
OFFICIAL_INJ_PAGE = "https://official.nba.com/nba-injury-report-{season}-season/"
RE_REPORT_NAME = re.compile(r"Injury-Report_(\d{4}-\d{2}-\d{2})_(\d{2})_(\d{2})([AP]M)\.pdf")
STATUS_RE = r"(?:Out|Doubtful|Questionable|Probable|Available)"
TEAM_FULL = {
    "Atlanta Hawks": "ATL", "Boston Celtics": "BOS", "Brooklyn Nets": "BKN", "Charlotte Hornets": "CHA",
    "Chicago Bulls": "CHI", "Cleveland Cavaliers": "CLE", "Dallas Mavericks": "DAL", "Denver Nuggets": "DEN",
    "Detroit Pistons": "DET", "Golden State Warriors": "GSW", "Houston Rockets": "HOU", "Indiana Pacers": "IND",
    "LA Clippers": "LAC", "Los Angeles Clippers": "LAC", "Los Angeles Lakers": "LAL", "Memphis Grizzlies": "MEM",
    "Miami Heat": "MIA", "Milwaukee Bucks": "MIL", "Minnesota Timberwolves": "MIN", "New Orleans Pelicans": "NOP",
    "New York Knicks": "NYK", "Oklahoma City Thunder": "OKC", "Orlando Magic": "ORL", "Philadelphia 76ers": "PHI",
    "Phoenix Suns": "PHX", "Portland Trail Blazers": "POR", "Sacramento Kings": "SAC", "San Antonio Spurs": "SAS",
    "Toronto Raptors": "TOR", "Utah Jazz": "UTA", "Washington Wizards": "WAS"}


def pdf_to_text(pdf: bytes) -> str:
    """Texte du PDF en gardant la mise en page (une ligne = une ligne du tableau)."""
    import shutil
    import subprocess
    if shutil.which("pdftotext"):
        r = subprocess.run(["pdftotext", "-layout", "-", "-"], input=pdf, capture_output=True, timeout=60)
        if r.returncode == 0 and r.stdout.strip():
            return r.stdout.decode("utf-8", "ignore")
    import io
    from pypdf import PdfReader
    pages = []
    for pg in PdfReader(io.BytesIO(pdf)).pages:
        try:
            pages.append(pg.extract_text(extraction_mode="layout"))
        except TypeError:
            pages.append(pg.extract_text())
    return "\n".join(pages)


def parse_official_text(text: str) -> dict:
    """{date ISO: {"players": {nom normalise: [statut, raison, nom affiche, equipe]}, "missing": [equipes sans rapport]}}
    Texte de pdftotext -layout : une ligne vide separe deux joueurs ; quand la raison tient sur plusieurs lignes, son debut est
    AU-DESSUS de la ligne du joueur et sa fin EN DESSOUS (texte centre verticalement dans la case). On lit donc bloc par bloc."""
    re_date = re.compile(r"\b(\d{1,2})/(\d{1,2})/(\d{4})\b")
    re_time = re.compile(r"\b\d{1,2}:\d{2}\s*\([A-Za-z]{2,}\)")
    re_match = re.compile(r"\b[A-Z]{2,4}@[A-Z]{2,4}\b")
    re_row = re.compile(r"^(?P<name>.+?,\s*\S+(?:\s+\S+)?)\s+(?P<st>" + STATUS_RE + r")\b(?P<reason>.*)$")
    re_team = [(re.compile(r"\s+".join(map(re.escape, full.split()))), tri) for full, tri in TEAM_FULL.items()]
    days, cur_date, cur_team, last = {}, None, None, None
    blocks, blk = [], []
    for raw in text.splitlines() + [""]:
        line = raw.strip()
        if line.startswith("Page ") or "Game Date" in line or line.startswith("Injury Report"):
            continue                      # en-tetes et pieds de page : n'interrompent pas un bloc coupe par un saut de page
        if not line:
            if blk:
                blocks.append(blk)
                blk = []
            continue
        blk.append(line)
    for blk in blocks:
        rows = []                         # (statut, nom, raison sur la ligne du joueur, equipe) ou ("", texte)
        for line in blk:
            m = re_date.search(line)
            if m:
                cur_date = f"{m.group(3)}-{int(m.group(1)):02d}-{int(m.group(2)):02d}"
            for rx, tri in re_team:
                if rx.search(line):
                    cur_team = tri
                    line = rx.sub("  ", line, count=1)
                    break
            line = re_match.sub("  ", re_time.sub("  ", re_date.sub("  ", line))).strip()
            if cur_date is None or not line:
                continue
            day = days.setdefault(cur_date, {"players": {}, "missing": []})
            if "NOT YET SUBMITTED" in line.upper():
                if cur_team and cur_team not in day["missing"]:
                    day["missing"].append(cur_team)
                continue
            r = re_row.match(line)
            rows.append(("row", r, cur_date, cur_team) if r else ("txt", line))
        idx = [k for k, x in enumerate(rows) if x[0] == "row"]
        if not idx:                       # bloc sans joueur : suite d'une raison coupee par un saut de page
            if last:
                d0, k0 = last
                days[d0]["players"][k0][1] = (days[d0]["players"][k0][1] + " " + " ".join(x[1] for x in rows)).strip()
            continue
        for n, k in enumerate(idx):       # en principe un joueur par bloc ; s'il y en a plusieurs, chaque texte va au joueur le plus proche au-dessus
            _, r, d0, team = rows[k]
            before = [x[1] for x in rows[:k] if x[0] == "txt"] if n == 0 else []
            after = [x[1] for x in rows[k + 1:(idx[n + 1] if n + 1 < len(idx) else len(rows))] if x[0] == "txt"]
            last_name, first = [x.strip() for x in r.group("name").split(",", 1)]
            key = norm(f"{first} {last_name}")
            reason = " ".join(before + [r.group("reason").strip()] + after)
            days[d0]["players"][key] = [r.group("st"), re.sub(r"\s+", " ", reason).strip(), f"{first} {last_name}", team]
            last = (d0, key)
    return days


def report_name(t: dt.datetime) -> str:
    """Nom de fichier d'un rapport, ex. 2026-10-21_03_00PM (heure de l'Est, un rapport toutes les 15 minutes)."""
    return f"{t:%Y-%m-%d}_{(t.hour % 12) or 12:02d}_{t.minute:02d}{'AM' if t.hour < 12 else 'PM'}"


def report_time(name: str) -> dt.datetime:
    d, h, m, ap = re.match(r"(\d{4}-\d{2}-\d{2})_(\d{2})_(\d{2})([AP]M)", name).groups()
    return dt.datetime.strptime(d, "%Y-%m-%d") + dt.timedelta(hours=int(h) % 12 + (12 if ap == "PM" else 0), minutes=int(m))


def fetch_official_injuries() -> tuple[dict, str]:
    """Dernier rapport officiel NBA (PDF, un toutes les 15 min).
    1) on lit la liste des rapports sur la page officielle ; 2) sinon on devine l'adresse en remontant par pas de 15 min."""
    import requests
    t0, fails = time.time(), 0
    names = []
    try:
        html = requests.get(OFFICIAL_INJ_PAGE.format(season=season_of(today_et())), headers=UA, timeout=20).text
        found = {m.group(0)[len("Injury-Report_"):-4] for m in RE_REPORT_NAME.finditer(html)}
        names = sorted(found, key=report_time, reverse=True)[:4]
    except requests.RequestException as e:
        print(f"  (page des rapports illisible : {type(e).__name__} - essai par adresses directes)")
    now = dt.datetime.now(ET)
    slot = now.replace(minute=now.minute // 15 * 15, second=0, microsecond=0)
    guessed = [report_name(slot - dt.timedelta(minutes=15 * i)) for i in range(96)]   # ~24 h en arriere
    for name in dict.fromkeys(names + guessed):
        if time.time() - t0 > 45:
            raise RuntimeError("recherche trop longue (reseau lent ou bloque)")
        try:
            r = requests.get(OFFICIAL_INJ_URL.format(name=name), headers=UA, timeout=12)
            fails = 0
        except requests.RequestException as e:
            fails += 1
            if fails >= 3:
                raise RuntimeError(f"site NBA inaccessible ({type(e).__name__})") from e
            continue
        if r.status_code == 200 and r.content[:4] == b"%PDF":
            text = pdf_to_text(r.content)
            days = parse_official_text(text)
            if not any(d["players"] or d["missing"] for d in days.values()):
                DATA.mkdir(parents=True, exist_ok=True)
                (DATA / "injuries_official_debug.txt").write_text(text[:6000], encoding="utf-8")
                raise RuntimeError("PDF trouve mais lecture impossible (debut du texte sauvegarde dans data/injuries_official_debug.txt)")
            return days, name
    raise RuntimeError("aucun rapport officiel publie dans les dernieres 24 h")


def get_injuries(offline: bool) -> dict:
    """Blessures : rapport officiel NBA (par jour) > ESPN > saisie manuelle (prioritaire)."""
    DATA.mkdir(parents=True, exist_ok=True)
    srcs = []
    official, ocache = {}, DATA / "injuries_official.json"
    if not offline:
        try:
            days, name = fetch_official_injuries()
            official = days
            ocache.write_text(json.dumps({"report": name, "days": days}))
            srcs.append(f"NBA officiel ({name.replace('_', ' ')})")
        except Exception as e:  # noqa: BLE001
            print(f"  ! Rapport officiel NBA indisponible : {str(e)[:110]}")
    if not official and ocache.exists() and time.time() - ocache.stat().st_mtime < 12 * 3600:
        c = json.loads(ocache.read_text())
        official = c["days"]
        srcs.append(f"NBA officiel (cache, {c['report'].replace('_', ' ')})")
    espn, data = {}, None
    if not offline:
        try:
            data = fetch_injuries()
            (DATA / "injuries.json").write_text(json.dumps(data, ensure_ascii=False))
            srcs.append("ESPN")
        except Exception as e:  # noqa: BLE001
            print(f"  ! Blessures ESPN indisponibles ({type(e).__name__}) - utilisation du cache.")
    if data is None and (DATA / "injuries.json").exists():
        data = json.loads((DATA / "injuries.json").read_text())
        srcs.append("ESPN (cache)")
    for x in data or []:
        espn[norm(x["name"])] = (norm_status(x["status"]), x.get("note", ""), "ESPN")
    manual = {}
    man = DATA / "injuries_manual.csv"
    if man.exists():
        for r in pd.read_csv(man).itertuples():
            note = "" if pd.isna(getattr(r, "note", "")) else str(r.note)
            manual[norm(r.name)] = (norm_status(r.status), note, "manuel")
        srcs.append("manuel")
    manual_list = []
    if man.exists():
        manual_list = [(str(r.name), norm_status(r.status), "" if pd.isna(getattr(r, "note", "")) else str(r.note)) for r in pd.read_csv(man).itertuples()]
    return {"official": official, "espn": espn, "manual": manual, "src": " + ".join(srcs) or "aucune",
            "espn_list": data or [], "manual_list": manual_list}


STATUS_ORDER = {"OUT": 0, "DOUBTFUL": 1, "QUESTIONABLE": 2, "DTD": 3, "PROBABLE": 4, "AVAILABLE": 5}


def build_injury_report(inj: dict, names: dict, cur_team: dict, today: str) -> dict:
    """Page Injury Report : pour chaque equipe, les joueurs du rapport avec statut et raison.

    Par equipe : le rapport officiel NBA du prochain match couvert (date >= aujourd'hui) s'il a ete remis ; sinon ESPN. La saisie manuelle
    (data/injuries_manual.csv) s'ajoute et prime sur les deux. Un joueur qui n'est pas dans le rapport officiel d'une equipe qui l'a remis est en bonne sante."""
    by_key = {norm(n): n for n in names.values()}                       # nom d'affichage de l'effectif (avec accents)
    team_of = {norm(names[p]): t for p, t in cur_team.items() if p in names}
    tri_name = {}
    for full, tri in TEAM_FULL.items():
        tri_name.setdefault(tri, full)                                 # "LA Clippers" avant "Los Angeles Clippers"
    official = inj.get("official") or {}
    has_team = all(len(e) >= 4 for d in official.values() for e in d["players"].values())   # ancien cache sans equipe : on l'ignore ici
    espn_by = {}
    for x in inj.get("espn_list") or []:
        tri = TEAM_FULL.get(x.get("team", ""))
        if tri and x.get("name"):
            espn_by.setdefault(tri, []).append(x)
    manual_by = {}
    for name, st, note in inj.get("manual_list") or []:
        tri = team_of.get(norm(name))
        if tri:
            manual_by.setdefault(tri, []).append((name, st, note))
    teams = []
    for tri in sorted(set(TEAM_FULL.values()), key=lambda t: tri_name[t].lower()):
        date = next((d for d in sorted(official) if d >= today and has_team and (tri in official[d]["missing"]
                     or any(e[3] == tri for e in official[d]["players"].values()))), None)
        missing = bool(date and tri in official[date]["missing"])
        rows = {}
        if date and not missing:
            source = "NBA officiel"
            for key, e in official[date]["players"].items():
                if e[3] == tri:
                    rows[key] = {"name": by_key.get(key) or e[2], "status": norm_status(e[0]), "reason": e[1], "src": "NBA officiel"}
        else:
            source = "ESPN" if (inj.get("espn_list") or espn_by) else "aucune"
            for x in espn_by.get(tri, []):
                key = norm(x["name"])
                rows[key] = {"name": by_key.get(key) or x["name"], "status": norm_status(x.get("status", "")), "reason": x.get("note", ""), "src": "ESPN"}
        for name, st, note in manual_by.get(tri, []):
            rows[norm(name)] = {"name": by_key.get(norm(name)) or name, "status": st, "reason": note, "src": "manuel"}
        players = sorted(rows.values(), key=lambda r: (STATUS_ORDER.get(r["status"], 6), r["name"].lower()))
        teams.append({"team": tri, "name": tri_name[tri], "date": date if source == "NBA officiel" else None, "missing": missing,
                      "source": source, "players": players})
    return {"src": inj["src"], "teams": teams, "n": sum(len(t["players"]) for t in teams)}


def injury_status(inj: dict, name: str, team: str, iso: str):
    """(statut, note, source) d'un joueur pour un jour donne."""
    k = norm(name)
    if k in inj["manual"]:
        return inj["manual"][k]
    off = inj["official"].get(iso)
    if off and team not in off["missing"]:     # le rapport officiel couvre ce jour et cette equipe
        e = off["players"].get(k)
        return (norm_status(e[0]), e[1], "NBA officiel") if e else (None, "", "")
    return inj["espn"].get(k, (None, "", ""))


V3_FIELDS = {"PTS": "points", "REB": "reboundsTotal", "AST": "assists", "STL": "steals", "BLK": "blocks",
             "TOV": "turnovers", "FGM": "fieldGoalsMade", "FGA": "fieldGoalsAttempted", "FG3M": "threePointersMade",
             "FG3A": "threePointersAttempted", "FTM": "freeThrowsMade", "FTA": "freeThrowsAttempted"}


def box_source() -> str:
    """'espn' : box scores lus sur ESPN (GitHub, dont la NBA bloque les serveurs) ; sinon 'stats' (stats.nba.com, telephone)."""
    return "espn" if __import__("os").environ.get("TTFL_BOX_SOURCE", "").lower() in ("espn", "cdn") else "stats"


ESPN_LABELS = {"MIN": "MIN", "PTS": "PTS", "FG": ("FGM", "FGA"), "3PT": ("FG3M", "FG3A"), "FT": ("FTM", "FTA"),
               "REB": "REB", "AST": "AST", "TO": "TOV", "STL": "STL", "BLK": "BLK"}


def espn_box_rows(summary: dict) -> list[dict]:
    """Resume de match ESPN -> lignes brutes (identifiants ESPN), une par joueur entre en jeu."""
    rows = []
    for tm in (summary.get("boxscore") or {}).get("players", []):
        abbr = tm["team"]["abbreviation"]
        abbr = ESPN_FIX.get(abbr, abbr)
        for blk in tm.get("statistics", []):
            labels = blk.get("labels") or []
            for a in blk.get("athletes", []):
                vals = a.get("stats") or []
                if a.get("didNotPlay") or len(vals) != len(labels):
                    continue
                r = dict(espn_id=str(a["athlete"]["id"]), name=a["athlete"].get("displayName", ""), team=abbr)
                for lab, v in zip(labels, vals):
                    tgt = ESPN_LABELS.get(lab)
                    if tgt is None:
                        continue
                    if isinstance(tgt, tuple):
                        mk, at = (str(v).split("-") + ["0"])[:2]
                        r[tgt[0]], r[tgt[1]] = int(mk or 0), int(at or 0)
                    elif tgt == "MIN":
                        r["MIN"] = parse_minutes(v)
                    else:
                        r[tgt] = int(float(v or 0))
                if r.get("MIN", 0) > 0 and all(k in r for k in ("PTS", "FGM", "FTM", "REB", "AST", "TOV", "STL", "BLK")):
                    rows.append(r)
    return rows


def update_from_espn(old: pd.DataFrame, playoffs: bool = False) -> tuple[pd.DataFrame, set]:
    """Box scores des matchs termines depuis la derniere date connue (moins 2 jours), lus sur ESPN, au format de logs.csv.
    Les joueurs sont retrouves par leur nom (et leur equipe) parmi ceux deja connus, pour garder les identifiants NBA ;
    un inconnu recoit un identifiant provisoire (negatif), remplace des que le telephone envoie ses donnees.
    Renvoie (nouvelles lignes, matchs relus) ; les matchs relus remplacent leur ancienne version dans logs.csv."""
    import requests
    cur = season_of(today_et())
    have = old[old.SEASON_YEAR == cur] if len(old) else old
    d0 = ((pd.to_datetime(have.GAME_DATE).max() - pd.Timedelta(days=2)).date() if len(have) else dt.date(int(cur[:4]), 10, 1))
    d1 = today_et() - dt.timedelta(days=1)
    print(f"-> box scores {cur} sur ESPN du {d0:%d/%m} au {d1:%d/%m}")
    # identifiants NBA connus : (nom, equipe) puis nom seul s'il est unique
    ref = old[["PLAYER_ID", "PLAYER_NAME", "TEAM_ABBREVIATION", "GAME_DATE"]].sort_values("GAME_DATE") if len(old) else pd.DataFrame(columns=["PLAYER_ID", "PLAYER_NAME", "TEAM_ABBREVIATION", "GAME_DATE"])
    pl = load_players()
    by_team = {(norm(n), t): int(i) for i, n, t in zip(ref.PLAYER_ID, ref.PLAYER_NAME, ref.TEAM_ABBREVIATION)}
    names = pd.concat([ref[["PLAYER_ID", "PLAYER_NAME"]].rename(columns={"PLAYER_NAME": "NAME"}), pl[["PLAYER_ID", "NAME"]]]).drop_duplicates()
    names["k"] = names.NAME.map(norm)
    uniq = names.drop_duplicates(["k", "PLAYER_ID"]).groupby("k").PLAYER_ID.agg(list)
    by_name = {k: int(v[0]) for k, v in uniq.items() if len(v) == 1}
    team_id = dict(zip(old.TEAM_ABBREVIATION, old.TEAM_ID)) if len(old) else {}
    name_of = dict(zip(names.PLAYER_ID, names.NAME))   # on garde l'orthographe NBA du nom (accents) pour les joueurs reconnus
    gid_of = {}                                        # (date, domicile, exterieur) -> identifiant NBA du match, s'il est connu
    if len(old):
        h = old[old.MATCHUP.astype(str).str.contains("vs.", regex=False)]
        gid_of.update({(d, t, m.split()[-1]): str(g) for d, t, m, g in zip(h.GAME_DATE, h.TEAM_ABBREVIATION, h.MATCHUP, h.GAME_ID)})
    sch = load_schedule()
    for _, g in sch[~sch.id.astype(str).str.startswith("espn")].iterrows():
        gid_of.setdefault((g.date.strftime("%Y-%m-%d"), g.home, g.away), str(g.id))
    types = {2: "Regular Season", 3: "Playoffs"} if playoffs else {2: "Regular Season"}
    rows, games, unknown, failed, n_ok = [], set(), [], 0, 0
    day = d0
    while day <= d1:
        try:
            r = requests.get(ESPN_SB_URL, params={"dates": day.strftime("%Y%m%d")}, headers=UA, timeout=20)
            r.raise_for_status()
            evs = r.json().get("events", [])
        except Exception as e:  # noqa: BLE001
            failed += 1
            print(f"   ! {day:%d/%m} : {type(e).__name__} {str(e)[:100]}")
            evs = []
        iso = day.strftime("%Y-%m-%d")
        for ev in evs:
            stype = (ev.get("season") or {}).get("type")
            comp = (ev.get("competitions") or [{}])[0]
            if stype not in types or not (((ev.get("status") or {}).get("type") or {}).get("completed")):
                continue
            t = {c.get("homeAway"): ESPN_FIX.get(c["team"]["abbreviation"], c["team"]["abbreviation"]) for c in comp.get("competitors", [])}
            if "home" not in t or "away" not in t:
                continue
            try:
                js = requests.get(ESPN_SUM_URL, params={"event": ev["id"]}, headers=UA, timeout=20).json()
                raw = espn_box_rows(js)
            except Exception as e:  # noqa: BLE001
                failed += 1
                print(f"   ! {iso} {t['away']}@{t['home']} : {type(e).__name__} {str(e)[:100]}")
                continue
            if not raw:
                continue
            gid = gid_of.get((iso, t["home"], t["away"]), f"espn{ev['id']}")
            games.add((iso, t["home"], t["away"]))
            n_ok += 1
            for x in raw:
                k = norm(x["name"])
                pid = by_team.get((k, x["team"])) or by_name.get(k)
                if pid is None:
                    pid = -int(x["espn_id"])
                    unknown.append(f"{x['name']} ({x['team']})")
                opp = t["away"] if x["team"] == t["home"] else t["home"]
                rows.append(dict(PLAYER_ID=pid, PLAYER_NAME=name_of.get(pid, x["name"]), TEAM_ID=team_id.get(x["team"], 0), TEAM_ABBREVIATION=x["team"],
                                 GAME_ID=gid, GAME_DATE=iso,
                                 MATCHUP=f"{x['team']} vs. {opp}" if x["team"] == t["home"] else f"{x['team']} @ {opp}",
                                 MIN=round(x["MIN"], 1), **{c: x[c] for c in ("FGM", "FGA", "FG3M", "FG3A", "FTM", "FTA", "REB", "AST", "TOV", "STL", "BLK", "PTS")},
                                 SEASON_YEAR=cur, SEASON_TYPE=types[stype]))
            time.sleep(0.2)
        day += dt.timedelta(days=1)
    print(f"   {n_ok} matchs termines lus ({len(rows)} lignes)" + (f", {failed} erreurs" if failed else ""))
    if unknown:
        print(f"   {len(unknown)} joueur(s) inconnu(s), identifiant provisoire : " + ", ".join(sorted(set(unknown))[:8]))
    if failed and not n_ok:
        raise RuntimeError("ESPN injoignable")
    new = pd.DataFrame(rows, columns=LOG_COLS + ["SEASON_TYPE"])
    if len(old) and len(new):              # controle : les lignes deja connues (stats.nba.com) sont-elles identiques ?
        cols = ["FGM", "FGA", "FG3M", "FG3A", "FTM", "FTA", "REB", "AST", "TOV", "STL", "BLK", "PTS"]
        m = new.merge(old[["PLAYER_ID", "GAME_DATE"] + cols], on=["PLAYER_ID", "GAME_DATE"], suffixes=("", "_o"))
        if len(m):
            same = (m[cols].to_numpy() == m[[c + "_o" for c in cols]].to_numpy()).all(axis=1)
            print(f"   controle : {int(same.sum())}/{len(m)} lignes deja connues identiques a stats.nba.com")
            for _, x in m[~same].head(5).iterrows():
                print(f"     {x.GAME_DATE} {x.PLAYER_NAME} : TTFL {_ttfl_row({c: x[c + '_o'] for c in cols})} -> {_ttfl_row(x)}")
    return new, games


def parse_minutes(v) -> float:
    """'33:11' ou 'PT33M11.00S' ou 33.2 -> minutes (float)."""
    if v is None or (isinstance(v, float) and pd.isna(v)):
        return 0.0
    t = str(v).strip()
    m = re.match(r"PT(\d+)M([\d.]+)S", t)
    if m:
        return int(m.group(1)) + float(m.group(2)) / 60
    m = re.match(r"(\d+):(\d+)", t)
    if m:
        return int(m.group(1)) + int(m.group(2)) / 60
    try:
        return float(t)
    except ValueError:
        return 0.0


def _ttfl_row(r) -> int:
    return int(r["PTS"] + r["REB"] + r["AST"] + r["STL"] + r["BLK"] + r["FGM"] + r["FG3M"] + r["FTM"]
               - r["TOV"] - (r["FGA"] - r["FGM"]) - (r["FG3A"] - r["FG3M"]) - (r["FTA"] - r["FTM"]))


def reconcile_recent(logs: pd.DataFrame, days: int = 3, force: bool = False) -> tuple[pd.DataFrame, dict]:
    """Verifie les box scores des derniers jours aupres d'un second service de la NBA (BoxScoreTraditionalV3).

    Le premier telechargement (PlayerGameLogs) peut contenir des statistiques en retard ou incompletes juste
    apres un match. Pour chaque match recent TERMINE (chaque equipe cumule ~240 minutes), on compare ligne par
    ligne et on corrige ce qui differe. Les matchs deja verifies il y a plus d'un jour sont ignores."""
    from nba_api.stats.endpoints import BoxScoreTraditionalV3
    logs = logs.copy()
    logs["GAME_ID"] = logs.GAME_ID.astype(str)
    today = today_et()
    cutoff = (today - dt.timedelta(days=days)).strftime("%Y-%m-%d")
    vfile = DATA / "verified_games.json"
    verified = {} if force or not vfile.exists() else json.loads(vfile.read_text())
    gdate = logs[logs.GAME_DATE >= cutoff].drop_duplicates("GAME_ID").set_index("GAME_ID").GAME_DATE.to_dict()
    todo = [g for g in gdate if g not in verified]
    stats = {"games": len(gdate), "checked": 0, "skipped": 0, "failed": 0, "fixed": 0, "added": 0, "changes": []}
    for gid in todo:
        box = None
        for attempt in range(2):
            try:
                box = BoxScoreTraditionalV3(game_id=gid, timeout=30).get_data_frames()[0]
                break
            except Exception:  # noqa: BLE001
                time.sleep(2)
        if box is None:
            stats["failed"] += 1
            continue
        if box.empty:
            stats["skipped"] += 1
            continue
        box = box.assign(mins=box.minutes.map(parse_minutes))
        if (box.groupby("teamTricode").mins.sum() < 235).any():      # match pas fini (ou donnees incompletes)
            stats["skipped"] += 1
            continue
        stats["checked"] += 1
        sub = logs[logs.GAME_ID == gid]
        idx = dict(zip(sub.PLAYER_ID, sub.index))
        for _, r in box[box.mins > 0].iterrows():
            pid = int(r["personId"])
            new = {k: int(r[v]) for k, v in V3_FIELDS.items()}
            if pid in idx:
                i = idx[pid]
                old = {k: int(logs.at[i, k]) for k in V3_FIELDS}
                if old != new:
                    logs.loc[i, list(new)] = list(new.values())
                    logs.at[i, "MIN"] = round(float(r["mins"]), 1)
                    stats["fixed"] += 1
                    stats["changes"].append((gdate[gid], logs.at[i, "PLAYER_NAME"], logs.at[i, "TEAM_ABBREVIATION"],
                                             _ttfl_row({**old}), _ttfl_row({**new}), old, new))
                elif abs(float(logs.at[i, "MIN"]) - float(r["mins"])) > 1:
                    logs.at[i, "MIN"] = round(float(r["mins"]), 1)
            else:   # joueur absent du premier telechargement : on cree sa ligne a partir d'un coequipier
                mates = sub[sub.TEAM_ABBREVIATION == r["teamTricode"]]
                if mates.empty:
                    continue
                row = mates.iloc[0].copy()
                row["PLAYER_ID"], row["PLAYER_NAME"] = pid, f"{r['firstName']} {r['familyName']}".strip()
                for k, v in new.items():
                    row[k] = v
                row["MIN"] = round(float(r["mins"]), 1)
                logs = pd.concat([logs, row.to_frame().T], ignore_index=True)
                for k in list(V3_FIELDS) + ["MIN", "PLAYER_ID", "TEAM_ID"]:
                    logs[k] = pd.to_numeric(logs[k], errors="coerce")
                stats["added"] += 1
                stats["changes"].append((gdate[gid], row["PLAYER_NAME"], r["teamTricode"], None, _ttfl_row(new), None, new))
        age = (pd.Timestamp(today) - pd.Timestamp(gdate[gid])).days
        if age >= 1:        # au moins un jour apres le match : on ne le reverifie plus
            verified[gid] = gdate[gid]
        time.sleep(0.3)
    DATA.mkdir(parents=True, exist_ok=True)
    vfile.write_text(json.dumps({g: d for g, d in verified.items() if d >= cutoff}))
    if stats["changes"]:
        with open(DATA / "corrections.log", "a", encoding="utf-8") as f:
            for d, name, tm, o, n, os_, ns in stats["changes"]:
                f.write(f"{dt.datetime.now(PARIS):%Y-%m-%d %H:%M} | {d} {tm} {name} : "
                        f"{'ligne ajoutee' if o is None else f'TTFL {o} -> {n}'} | avant {os_} | apres {ns}\n")
    return logs, stats


def print_reconcile(stats: dict) -> None:
    print(f"   {stats['checked']} matchs verifies sur {stats['games']} recents"
          + (f", {stats['skipped']} pas termines" if stats["skipped"] else "")
          + (f", {stats['failed']} injoignables" if stats["failed"] else "")
          + f" - {stats['fixed']} lignes corrigees, {stats['added']} ajoutees")
    for d, name, tm, o, n, *_ in sorted(stats["changes"], key=lambda c: -abs((c[4] or 0) - (c[3] or 0)))[:10]:
        print(f"     {d[8:10]}/{d[5:7]} {name} ({tm}) : " + ("ligne ajoutee" if o is None else f"TTFL {o} -> {n}"))


def cmd_verify(a):
    logs = load_logs()
    if logs.empty:
        sys.exit("Pas de donnees. Lance d'abord :  python ttfl.py update")
    print(f"Verification des matchs des {a.days} derniers jours ...")
    try:
        logs, stats = reconcile_recent(logs, days=a.days, force=True)
    except ImportError:
        sys.exit("Installe les dependances :  pip install -r requirements.txt")
    if stats["fixed"] or stats["added"]:
        logs.to_csv(DATA / "logs.csv", index=False)
    print_reconcile(stats)
    if stats["fixed"] or stats["added"]:
        print("logs.csv corrige. Relance maintenant :  python ttfl.py report --days 15 --no-open")
    else:
        print("Aucune difference : les box scores sont identiques sur les deux sources.")


def cmd_update(a):
    try:
        from nba_api.stats.endpoints import PlayerGameLogs, PlayerIndex
    except ImportError:
        sys.exit("Installe les dependances :  pip install -r requirements.txt")
    DATA.mkdir(parents=True, exist_ok=True)
    if getattr(a, "espn", False):
        __import__("os").environ["TTFL_BOX_SOURCE"] = "espn"
    cdn = box_source() == "espn"             # (nom historique de la variable : source hors stats.nba.com)
    if cdn:                                  # calendrier d'abord : il sert a retrouver les identifiants NBA des matchs
        print("-> calendrier")
        try:
            sch = fetch_schedule()
            (DATA / "schedule.json").write_text(json.dumps(sch))
            print(f"   {len(sch)} matchs")
        except Exception as e:  # noqa: BLE001
            print(f"   ! calendrier indisponible ({e}) : on utilise celui en cache")
    cur = season_of(today_et())
    seasons = [cur, prev_season(cur)] + [x for x in (getattr(a, "extra", None) or []) if x not in (cur, prev_season(cur))]   # saisons supplementaires (ex. 2024-25) : telechargees une fois
    old = load_logs()
    frames = [old] if len(old) else []
    types = ["Regular Season"] + (["Playoffs"] if a.playoffs else [])
    for s in ([] if cdn else seasons):      # source ESPN : box scores lus juste apres, match par match
        for st in types:
            kw = dict(season_nullable=s, season_type_nullable=st, timeout=120)
            have = old[(old.SEASON_YEAR == s) & (old.SEASON_TYPE == st)] if len(old) else old
            if len(have):
                if s != cur:
                    continue  # saison passee deja en cache
                d0 = pd.to_datetime(have.GAME_DATE).max() - pd.Timedelta(days=2)
                kw["date_from_nullable"] = d0.strftime("%m/%d/%Y")
            print(f"-> box scores {s} ({st}) {'depuis ' + kw['date_from_nullable'] if 'date_from_nullable' in kw else 'complet'}")
            df = retry(lambda: PlayerGameLogs(**kw).get_data_frames()[0])
            if df is None or df.empty:
                print("   (aucun match)")
                continue
            df = df[[c for c in LOG_COLS if c in df.columns]].copy()
            df["SEASON_TYPE"] = st
            df["GAME_DATE"] = pd.to_datetime(df.GAME_DATE).dt.strftime("%Y-%m-%d")
            print(f"   {len(df)} lignes")
            frames.append(df)
    if cdn:
        df, regames = update_from_espn(old, a.playoffs)   # leve une erreur si ESPN est injoignable : la mise a jour complete echoue proprement
        if len(df) and len(old):                           # un match relu remplace son ancienne version (meme s'il avait un autre identifiant)
            o = old.assign(GAME_ID=old.GAME_ID.astype(str))
            home = np.where(o.MATCHUP.astype(str).str.contains("vs.", regex=False), o.TEAM_ABBREVIATION, o.MATCHUP.astype(str).str.split().str[-1])
            away = np.where(o.MATCHUP.astype(str).str.contains("vs.", regex=False), o.MATCHUP.astype(str).str.split().str[-1], o.TEAM_ABBREVIATION)
            keep = [(d, h, w) not in regames for d, h, w in zip(o.GAME_DATE, home, away)]
            frames = [o[keep]]
        if len(df):
            frames.append(df)
    if not frames:
        sys.exit("Aucune donnee recuperee.")
    if cdn and len(old):
        frames[0] = frames[0].assign(GAME_ID=frames[0].GAME_ID.astype(str))
    logs = pd.concat(frames, ignore_index=True).drop_duplicates(["PLAYER_ID", "GAME_ID"], keep="last")
    if not a.no_verify and not cdn:
        print("-> verification des matchs recents (second service NBA)")
        try:
            logs, vstats = reconcile_recent(logs, days=3)
            print_reconcile(vstats)
        except Exception as e:  # noqa: BLE001
            print(f"   ! verification impossible ({type(e).__name__}: {str(e)[:80]}) - donnees telechargees conservees")
    logs.to_csv(DATA / "logs.csv", index=False)
    print(f"OK logs.csv : {len(logs)} lignes, jusqu'au {logs.GAME_DATE.max()}")

    print("-> effectifs actuels (ESPN : transferts et signatures)")
    try:
        refresh_espn_rosters()
    except Exception as e:  # noqa: BLE001
        print(f"   ! effectifs ESPN indisponibles ({type(e).__name__})")
    print("-> postes / equipes actuelles")
    try:
        if cdn:
            raise LookupError("cdn")
        pi = retry(lambda: PlayerIndex(season=cur, timeout=60).get_data_frames()[0])
        pl = pd.DataFrame({
            "PLAYER_ID": pi.PERSON_ID,
            "NAME": (pi.PLAYER_FIRST_NAME.fillna("") + " " + pi.PLAYER_LAST_NAME.fillna("")).str.strip(),
            "TEAM": pi.TEAM_ABBREVIATION,
            "POS": pi.POSITION.fillna("").str.upper().str[:1].replace("", "F"),
            "POS_RAW": pi.POSITION.fillna("").str.upper().str.replace("FORWARD", "F").str.replace("GUARD", "G").str.replace("CENTER", "C").str.replace(" ", ""),
            "FROM_YEAR": pd.to_numeric(pi["FROM_YEAR"], errors="coerce") if "FROM_YEAR" in pi.columns else float("nan"),   # 1re saison NBA (2026 = rookie de 2026-27)
        })
        pl.to_csv(DATA / "players.csv", index=False)
        print(f"   {len(pl)} joueurs, dont {int(pl.TEAM.notna().sum())} dans une equipe NBA")
    except LookupError:
        print("   liste des joueurs gardee telle quelle (stats.nba.com inaccessible d'ici ; equipe actuelle = dernier match joue)")
    except Exception as e:  # noqa: BLE001
        print(f"   ! PlayerIndex indisponible ({e}). Postes par defaut = F.")

    if not cdn:
        print("-> calendrier")
        try:
            sch = fetch_schedule()
            (DATA / "schedule.json").write_text(json.dumps(sch))
            print(f"   {len(sch)} matchs")
        except Exception as e:  # noqa: BLE001
            print(f"   ! calendrier indisponible ({e})")

    print("-> blessures")
    inj = get_injuries(offline=False)
    print(f"   officiel : {sum(len(d['players']) for d in inj['official'].values())} entrees, ESPN : {len(inj['espn'])} - source : {inj['src']}")
    print("-> cotes (ESPN)")
    try:
        t0_ = today_et()
        n_ = fetch_odds([t0_ - dt.timedelta(days=k) for k in range(3, -1, -1)], verbose=False)
        print(f"   {n_} cotes ajoutees ou rafraichies (historique complet :  python ttfl.py cotes)")
    except Exception as e:  # noqa: BLE001
        print(f"   ! cotes indisponibles ({type(e).__name__})")
    (DATA / "derniere_maj_complete.txt").write_text(dt.datetime.now(PARIS).strftime("%Y-%m-%d %H:%M"), encoding="utf-8")
    print("\nTermine. Lance maintenant :  python ttfl.py report")


# --------------------------------------------------------------------------
# Calculs
# --------------------------------------------------------------------------
def rest_cat(r) -> str:
    """Categorie de repos : B2B (0 jour), 1 (1 jour), 2+ (2 jours ou plus). Premier match connu -> 2+."""
    if pd.isna(r) or r >= 2:
        return "2+"
    return "B2B" if r <= 0 else "1"


def prep_logs(raw: pd.DataFrame, target: pd.Timestamp, seasons: list[str]) -> pd.DataFrame:
    df = raw.copy()
    df["date"] = pd.to_datetime(df.GAME_DATE)
    df["MIN"] = pd.to_numeric(df.MIN, errors="coerce")
    df = df[(df.date < target) & df.SEASON_YEAR.isin(seasons) & (df.MIN > 0)].copy()
    add_ttfl(df)
    df["home"] = df.MATCHUP.str.contains("vs.", regex=False)
    df["opp"] = df.MATCHUP.str.split().str[-1]
    df["w"] = np.where(df.SEASON_YEAR == seasons[0], 1.0, PREV_SEASON_WEIGHT)
    return df


def team_dates(df: pd.DataFrame, sched: pd.DataFrame) -> pd.DataFrame:
    """Toutes les dates de match de chaque equipe (box scores + calendrier, y compris a venir)."""
    parts = [df[["TEAM_ABBREVIATION", "date"]].rename(columns={"TEAM_ABBREVIATION": "team"})]
    if len(sched):
        ids = sched.id.astype(str)
        s = sched[ids.str[:3].isin(["002", "004", "005"]) | ids.str.startswith("espn")]
        parts.append(s[["home", "date"]].rename(columns={"home": "team"}))
        parts.append(s[["away", "date"]].rename(columns={"away": "team"}))
    parts = [p.assign(date=pd.to_datetime(p["date"])) for p in parts]
    td = pd.concat(parts).drop_duplicates().sort_values(["team", "date"]).reset_index(drop=True)
    td["prev"] = td.groupby("team").date.shift()
    td["rest"] = (td.date - td.prev).dt.days - 1
    td["rest_cat"] = td.rest.map(rest_cat)
    return td


def split_adj(sub: pd.DataFrame, overall: float):
    """Ajustement domicile/exterieur ou repos : ecart (moyenne du contexte - moyenne generale) x poids.

    Poids = 0 sous MIN_GAMES_CURRENT matchs dans le contexte, puis n / (n + SPLIT_K) (l'ecart observe est surtout du hasard : il
    ne devient fiable qu'avec beaucoup de matchs ; la regle precedente "12 matchs = 100 %" ajoutait du bruit, backtest 2025-26).
    n compte les matchs des DEUX saisons (2025-26 complete pour ceux qui ont joue ; un rookie n'a que 2026-27).
    Retourne (ajustement, moyenne du contexte, poids)."""
    n = len(sub)
    if n == 0 or pd.isna(overall):
        return 0.0, float("nan"), 0.0
    m = wmean(sub.ttfl, sub.w)
    w = 0.0 if n < MIN_GAMES_CURRENT else n / (n + SPLIT_K)
    return (m - overall) * w, m, w


def ensure_schedule(need: list, offline: bool) -> pd.DataFrame:
    """Calendrier couvrant tous les jours demandes : cache -> calendrier NBA -> ESPN jour par jour."""
    sched = load_schedule()

    def missing():
        have = set(sched.date) if len(sched) else set()
        return [d for d in need if d not in have]

    miss = missing()
    if miss and not offline:
        try:
            DATA.mkdir(parents=True, exist_ok=True)
            (DATA / "schedule.json").write_text(json.dumps(fetch_schedule()))
            sched = load_schedule()
            miss = missing()
        except Exception as e:  # noqa: BLE001
            print(f"  ! calendrier NBA indisponible ({str(e)[:50]}), essai avec ESPN...")
    if miss and not offline:
        new = []
        for d in miss:
            try:
                new += fetch_day_espn(d)
            except Exception as e:  # noqa: BLE001
                print(f"  ! ESPN {d:%Y-%m-%d} indisponible ({str(e)[:50]})")
        if new:
            nd = pd.DataFrame(new)
            nd["date"] = pd.to_datetime(nd["date"])
            sched = pd.concat([sched, nd], ignore_index=True)
            past = [r for r in new if r["date"] < today_et().isoformat()]
            if past:  # on garde en cache les jours deja passes (les jours a venir sont rechargés a chaque fois)
                cp = DATA / "schedule_espn.json"
                old = json.loads(cp.read_text()) if cp.exists() else []
                ids = {r["id"] for r in old}
                cp.write_text(json.dumps(old + [r for r in past if r["id"] not in ids]))
    return sched


def gamma_mult(mpg) -> np.ndarray:
    """Multiplicateur du gain par absent selon les minutes du coequipier (1 pour tous si GAMMA_BY_MINUTES est faux)."""
    m = np.atleast_1d(np.asarray(mpg, dtype=float))
    out = np.ones(len(m))
    if GAMMA_BY_MINUTES:
        for lo, hi, mult in GAMMA_SHAPE:
            out[(m >= lo) & (m < hi)] = mult
    return out


def role_minutes(cur: pd.DataFrame, prev: pd.DataFrame, team: str, seasons: list):
    """Minutes de role d'un joueur AVEC son equipe actuelle, pour savoir si c'est un joueur cle.

    - au moins KEY_MIN_CUR matchs cette saison avec cette equipe : moyenne de TOUS ces matchs ;
    - sinon au moins KEY_MIN_PREV matchs avec cette equipe la saison precedente : moyenne de TOUTE cette saison ;
    - sinon (joueur transfere, recrue, peu de matchs) : pas de role etabli, il n'est pas compte comme joueur cle.
    On ne prend jamais l'historique d'une autre equipe. Retourne (minutes, saison de reference, nombre de matchs)."""
    cur_t, prev_t = cur[cur.TEAM_ABBREVIATION == team], prev[prev.TEAM_ABBREVIATION == team]
    if len(cur_t) >= KEY_MIN_CUR:
        return float(cur_t.MIN.mean()), seasons[0], int(len(cur_t))
    if len(prev_t) >= KEY_MIN_PREV:
        return float(prev_t.MIN.mean()), seasons[1], int(len(prev_t))
    return 0.0, "-", int(len(cur_t) + len(prev_t))


def absence_events(df: pd.DataFrame, cur_team: dict, cur_season: str, pos_map: dict):
    """Matchs manques par les joueurs cles, equipe par equipe et saison par saison.

    Un joueur est "absent" a un match de son equipe quand il n'a pas joue alors qu'il faisait partie de l'effectif :
    entre sa premiere et sa derniere apparition, et en plus, pour un joueur de l'effectif actuel, jusqu'au debut
    (saison en cours) ou jusqu'a la fin de la saison (saison precedente). Retourne (absences, duos avec/sans)."""
    prev = df[df.SEASON_YEAR != cur_season]
    prev_prof = {}
    if len(prev):
        prev_prof = prev.groupby(["PLAYER_ID", "TEAM_ABBREVIATION"]).agg(n=("ttfl", "size"), mpg=("MIN", "mean"), E=("ttfl", "mean")).to_dict("index")
    ev, pr = [], []
    for (season, team), g in df.groupby(["SEASON_YEAR", "TEAM_ABBREVIATION"]):
        gm = g.drop_duplicates("GAME_ID").sort_values("date").GAME_ID.tolist()
        ngm = len(gm)
        if ngm < 5:
            continue
        gi = {x: i for i, x in enumerate(gm)}
        cur_s = season == cur_season
        pl = {}
        for pid, gp_ in g.groupby("PLAYER_ID"):
            idx = np.array([gi[x] for x in gp_.GAME_ID], dtype=int)
            y = np.full(ngm, np.nan)
            y[idx] = gp_.ttfl.to_numpy()
            pl[pid] = dict(idx=idx, y=y, n=len(idx), mpg=float(gp_.MIN.mean()), E=float(gp_.ttfl.mean()), pos=gp_.pos.iloc[-1])
        if cur_s:   # joueurs de l'effectif actuel sans aucun match cette saison (blesses depuis le debut)
            for pid, tm in cur_team.items():
                if tm == team and pid not in pl and (pid, team) in prev_prof and prev_prof[(pid, team)]["n"] >= KEY_MIN_PREV:
                    pl[pid] = dict(idx=np.array([], dtype=int), y=np.full(ngm, np.nan), n=0, mpg=prev_prof[(pid, team)]["mpg"],
                                   E=prev_prof[(pid, team)]["E"], pos=pos_map.get(pid, "F"))
        for pid, d in pl.items():
            if d["n"] >= KEY_MIN_CUR:
                E, mpg = d["E"], d["mpg"]
            elif (pid, team) in prev_prof and prev_prof[(pid, team)]["n"] >= KEY_MIN_PREV:
                E, mpg = prev_prof[(pid, team)]["E"], prev_prof[(pid, team)]["mpg"]
            else:
                continue
            own = cur_team.get(pid) == team
            first = 0 if (cur_s and own) or not d["n"] else int(d["idx"].min())
            last = ngm - 1 if (own or not d["n"]) else int(d["idx"].max())
            m = np.zeros(ngm, bool)
            m[first:last + 1] = True
            m[d["idx"]] = False
            d.update(E_=E, mpg_=mpg, abs=m)
            if mpg >= REDIS_MIN_MPG and m.any():
                ev.extend((season, team, gm[i], d["pos"], E, mpg) for i in np.where(m)[0])
        for aid, da in pl.items():          # duos : le recepteur avec / sans le joueur cle
            if "abs" not in da or da["mpg_"] < REDIS_MIN_MPG or da["abs"].sum() < 2:
                continue
            present = np.zeros(ngm, bool)
            present[da["idx"]] = True
            for tid, dtt in pl.items():
                if tid == aid or dtt["n"] < 5:
                    continue
                played = ~np.isnan(dtt["y"])
                out, inn = da["abs"] & played, present & played
                if out.sum() >= 2 and inn.sum() >= 5:
                    pr.append((aid, tid, team, int(out.sum()), float(dtt["y"][out].mean() - dtt["y"][inn].mean()), da["E_"]))
    return (pd.DataFrame(ev, columns=["SEASON_YEAR", "TEAM_ABBREVIATION", "GAME_ID", "pos", "E", "M"]),
            pd.DataFrame(pr, columns=["A", "T", "team", "n_out", "delta", "EA"]))


def fit_redistribution(df: pd.DataFrame, cur_team: dict, cur_season: str, pos_map: dict):
    """Mesure combien de points TTFL un joueur recupere par point TTFL d'un coequipier cle absent.

    Regression "au sein du joueur" (on compare un joueur a lui-meme, jamais a un autre) du score sur la charge d'absences
    du match : points d'absents du MEME poste et d'un AUTRE poste, separement pour les titulaires et la rotation.
    Retourne (df avec colonnes Ms, Mo, boost, info)."""
    df = df.copy()
    info = {"beta": {t: {"same": 0.0, "other": 0.0} for t in ("starter", "rot")}, "se": {}, "n_events": 0, "n_rows": 0,
            "pairs": {}, "pair_rows": None, "recapture": None, "ebar": None, "gamma_hat": None, "tiers": [], "abs_mean": None}
    df["Ms"] = df["Mo"] = df["boost"] = 0.0
    if not USE_REDISTRIBUTION:
        return df, info
    events, pairs = absence_events(df, cur_team, cur_season, pos_map)
    info["n_events"] = int(len(events))
    if events.empty:
        return df, info
    piv = (events.groupby(["SEASON_YEAR", "TEAM_ABBREVIATION", "GAME_ID", "pos"]).E.sum().unstack("pos")
           .reindex(columns=["G", "F", "C"]).fillna(0.0))
    piv["tot"] = piv.sum(axis=1)
    keys = ["SEASON_YEAR", "TEAM_ABBREVIATION", "GAME_ID"]
    m = df[keys].merge(piv.reset_index(), on=keys, how="left")
    for c in ("G", "F", "C", "tot"):
        m[c] = m[c].fillna(0.0)
    P = df.pos.to_numpy()
    same = np.where(P == "G", m.G.to_numpy(), np.where(P == "F", m.F.to_numpy(), m.C.to_numpy()))
    df["Ms"], df["Mo"] = same, m.tot.to_numpy() - same

    cnt = events.groupby(keys).size().rename("N").reset_index()
    df["Nabs"] = df[keys].merge(cnt, on=keys, how="left").N.fillna(0.0).to_numpy()      # nombre de joueurs cles absents ce soir-la
    key = df.PLAYER_ID.astype(str) + "|" + df.SEASON_YEAR + "|" + df.TEAM_ABBREVIATION
    g = df.groupby(key)
    mpg_blk = g.MIN.transform("mean").to_numpy()
    e_blk = g.ttfl.transform("mean").to_numpy()
    use = (g.ttfl.transform("size") >= 10).to_numpy()
    tier = np.where(mpg_blk >= REDIS_STARTER_MPG, "starter", "rot")
    # le gain d'un coequipier est proportionnel a sa propre production (un titulaire recupere plus qu'un joueur de banc)
    ebar = {t: float(e_blk[use & (tier == t)].mean()) if (use & (tier == t)).any() else 1.0 for t in ("starter", "rot")}
    info["ebar"] = ebar
    size = np.clip(e_blk / np.where(tier == "starter", ebar["starter"], ebar["rot"]), 0.4, 2.0)
    df["Ms_s"], df["Mo_s"] = df.Ms.to_numpy() * size, df.Mo.to_numpy() * size
    y = (df.ttfl - g.ttfl.transform("mean")).to_numpy()
    xs, xo = (df.Ms_s - g.Ms_s.transform("mean")).to_numpy(), (df.Mo_s - g.Mo_s.transform("mean")).to_numpy()
    hit = ((df.Ms + df.Mo).to_numpy() > 0)

    def ols(mask):
        X, Y = np.column_stack([xs[mask], xo[mask]]), y[mask]
        if len(Y) < 100:
            return None
        XtX = X.T @ X + 1e-6 * np.eye(2)
        b = np.linalg.solve(XtX, X.T @ Y)
        s2 = float(((Y - X @ b) ** 2).sum() / max(1, len(Y) - 2))
        return b, np.sqrt(np.diag(s2 * np.linalg.inv(XtX))), int((hit & mask).sum())

    xn = (df.Nabs - g.Nabs.transform("mean")).to_numpy()
    if (xn[use] ** 2).sum() > 0:                  # mesure interne : points gagnes par absent (comparaison, non utilisee)
        info["gamma_hat"] = float((xn[use] * y[use]).sum() / (xn[use] ** 2).sum())
    # ---- ou vont les minutes et les points d'un joueur cle absent, selon les minutes du coequipier ? (pour information) ----
    df["Mabs"] = df[keys].merge(events.groupby(keys).M.sum().rename("Mabs").reset_index(), on=keys, how="left").Mabs.fillna(0.0).to_numpy()
    xm = (df.Mabs - g.Mabs.transform("mean")).to_numpy()
    ymin = (df.MIN - g.MIN.transform("mean")).to_numpy()
    n_tg = max(1, len(df[keys].drop_duplicates()))

    def slope(x, yy, mk):
        sxx = float((x[mk] ** 2).sum())
        if sxx <= 0:
            return float("nan"), float("nan")
        b = float((x[mk] * yy[mk]).sum() / sxx)
        return b, float(np.sqrt(((yy[mk] - b * x[mk]) ** 2).sum() / max(1, mk.sum() - 1) / sxx))
    tl = []
    for lo, hi, lab in ((0, 12, "moins de 12 min"), (12, 18, "12 a 18 min"), (18, 24, "18 a 24 min"), (24, 30, "24 a 30 min"), (30, 99, "30 min et plus")):
        mk = use & (mpg_blk >= lo) & (mpg_blk < hi)
        if mk.sum() < 300:
            continue
        dm, dm_se = slope(xn, ymin, mk)
        dt, dt_se = slope(xn, y, mk)
        tl.append(dict(lab=lab, lo=lo, cnt=float(mk.sum() / n_tg), mpg=float(mpg_blk[mk].mean()), E=float(e_blk[mk].mean()),
                       dmin=dm, dmin_se=dm_se, dttfl=dt, dttfl_se=dt_se, dmin_free=slope(xm, ymin, mk)[0]))
    info["tiers"] = tl
    info["abs_mean"] = {"M": float(events.M.mean()), "E": float(events.E.mean())}
    allfit = ols(use)
    info["n_rows"] = int(use.sum())
    if allfit is not None:
        b_all = np.clip(allfit[0], 0, REDIS_BETA_MAX)
        info["se"]["all"] = [round(float(x), 3) for x in allfit[1]]
        for t in ("starter", "rot"):
            f = ols(use & (tier == t))
            if f is None:
                bt, n_eff = b_all, 0
            else:
                n_eff = f[2]
                bt = np.clip((n_eff * f[0] + REDIS_PRIOR_ROWS * b_all) / (n_eff + REDIS_PRIOR_ROWS), 0, REDIS_BETA_MAX)
                info["se"][t] = [round(float(x), 3) for x in f[1]]
            info["beta"][t] = {"same": float(bt[0]) * REDIS_STRENGTH, "other": float(bt[1]) * REDIS_STRENGTH, "n_eff": n_eff}
    bs, bo = np.where(tier == "starter", info["beta"]["starter"]["same"], info["beta"]["rot"]["same"]), \
        np.where(tier == "starter", info["beta"]["starter"]["other"], info["beta"]["rot"]["other"])
    df["boost"] = (REDIS_GAMMA * df.Nabs.to_numpy() if REDIS_MODEL == "equipe"
                   else bs * df.Ms_s.to_numpy() + bo * df.Mo_s.to_numpy())
    if len(pairs):
        info["pair_rows"] = pairs
        agg = pairs.assign(w=pairs.n_out * pairs.delta).groupby(["A", "T", "team"]).agg(n=("n_out", "sum"), w=("w", "sum"))
        info["pairs"] = {(int(a), int(t), tm): (int(r.n), float(r.w / r.n)) for (a, t, tm), r in agg.iterrows()}
        per_a = pairs.groupby(["A", "team", "EA"]).agg(n=("n_out", "max"), tot=("delta", "sum")).reset_index()
        per_a = per_a[per_a.EA > 0]
        if len(per_a):
            info["recapture"] = float(np.average((per_a.tot / per_a.EA).clip(-1.5, 1.5), weights=per_a.n))
    return df, info


def best_pick_probs(entries: list, seed: int, n_sim: int = N_SIM, transfers=None) -> list[float]:
    """Probabilite (en %, au 0,1 pres) que chaque joueur ait le meilleur score TTFL de son equipe.

    entries : [(projection de depart, residus du joueur ou None, ecart-type de secours, echelle, proba de jouer)]
    transfers : matrice k x k ; transfers[a, t] = points gagnes par t quand a est absent (redistribution).
    On simule n_sim soirees : chaque joueur joue ou non selon sa proba de jouer ; les absents donnent des points a leurs
    coequipiers ; chacun tire ensuite un score autour de sa projection, avec les ecarts habituels de SES matchs.
    Le meilleur de l'equipe gagne la soiree. Un joueur Out ne gagne jamais. Le total vaut toujours 100.0."""
    k = len(entries)
    rng = np.random.default_rng(seed)
    plays = np.zeros((n_sim, k), bool)
    for j, (_, _, _, _, pp) in enumerate(entries):
        plays[:, j] = rng.random(n_sim) < pp if pp > 0 else False
    boost = np.zeros((n_sim, k))
    if transfers is not None and np.any(transfers):
        boost = np.minimum((~plays).astype(float) @ transfers, REDIS_CAP_PTS)
    sims = np.full((n_sim, k), -np.inf)
    for j, (mu, resid, sd, scale, pp) in enumerate(entries):
        if pp <= 0:
            continue
        noise = rng.choice(resid, size=n_sim) if resid is not None else rng.normal(0, sd, n_sim)
        sims[:, j] = np.where(plays[:, j], mu + boost[:, j] + scale * noise + rng.normal(0, PROJ_UNCERTAINTY, n_sim), -np.inf)
    ok = np.isfinite(sims.max(axis=1))
    if not ok.any():
        return [0.0] * k
    counts = np.bincount(sims[ok].argmax(axis=1), minlength=k)
    raw = counts / ok.sum() * 1000
    units = np.floor(raw).astype(int)
    for j in np.argsort(-(raw - units))[:1000 - units.sum()]:   # plus forts restes : total exactement 100,0
        units[j] += 1
    return [float(u) / 10 for u in units]


def save_snapshot(iso: str, players: list) -> None:
    """Enregistre la projection annoncee pour un jour (ecrasee a chaque rapport tant que le jour n'est pas passe)."""
    d = DATA / "snapshots"
    d.mkdir(parents=True, exist_ok=True)
    snap = {"saved": dt.datetime.now(PARIS).strftime("%d/%m a %H:%M"),
            "players": {str(p["id"]): [p["proj"], p["base"], p["adj"]["home"], p["adj"]["rest"], p["adj"]["opp"],
                                       p["best"], p["status"], p["p_play"], p["adj"].get("abs", 0.0)] for p in players}}
    (d / f"{iso}.json").write_text(json.dumps(snap))


def load_snapshot(iso: str):
    p = DATA / "snapshots" / f"{iso}.json"
    try:
        return json.loads(p.read_text()) if p.exists() else None
    except (OSError, ValueError):
        return None


def team_records(df: pd.DataFrame, season: str, before) -> dict:
    """{equipe: [victoires, defaites]} de la saison avant la date `before`, tire des box scores : l'equipe qui a marque le plus de points gagne."""
    g = df[(df.SEASON_YEAR == season) & (df.date < before)].groupby(["GAME_ID", "TEAM_ABBREVIATION"]).PTS.sum().reset_index()
    rec = {}
    for _, grp in g.groupby("GAME_ID"):
        if len(grp) != 2:
            continue                                                       # match incomplet dans les donnees : ignore
        (ta, pa), (tb, pb) = grp[["TEAM_ABBREVIATION", "PTS"]].itertuples(index=False)
        win, lose = (ta, tb) if pa > pb else (tb, ta)
        rec.setdefault(win, [0, 0])[0] += 1
        rec.setdefault(lose, [0, 0])[1] += 1
    return rec


def top3_by_conference(rec: dict) -> dict:
    """{'Est': [(equipe, V, D) x3], 'Ouest': [...]} : classement au pourcentage de victoires (puis nombre de victoires). Les departages officiels
    de la NBA ne sont pas reproduits : en cas d'egalite exacte, l'ordre alphabetique tranche."""
    out = {}
    for conf in ("Est", "Ouest"):
        rows = [(t, w, l) for t, (w, l) in rec.items() if CONF.get(t) == conf and w + l > 0]
        rows.sort(key=lambda r: (-r[1] / (r[1] + r[2]), -r[1], r[0]))
        out[conf] = rows[:3]
    return out


def theme_for_day(iso: str, day, df: pd.DataFrame, season: str, players_day: list, rookie_ids, data_end) -> dict | None:
    """Theme de la soiree (ou None). Ajoute p["theme_ok"] a chaque joueur quand le theme impose une categorie de joueurs.
    Ne touche a aucun score."""
    th = THEME_NIGHTS.get(iso)
    if not th:
        return None
    out = {k: th[k] for k in ("kind", "short", "title", "text", "filter")}
    ok = None
    if th["kind"] in ("ouest", "est"):
        conf = "Ouest" if th["kind"] == "ouest" else "Est"
        ok = lambda p: CONF.get(p["team"]) == conf                          # noqa: E731
    elif th["kind"] == "top3":
        top = top3_by_conference(team_records(df, season, day))
        teams = {t for rows in top.values() for t, _, _ in rows}
        out["top3"] = {c: [{"team": t, "w": w, "l": l} for t, w, l in rows] for c, rows in top.items()}
        out["provisional"] = bool(data_end is not None and day > data_end + pd.Timedelta(days=1))   # soiree a venir : le classement va bouger
        ok = lambda p: p["team"] in teams                                    # noqa: E731
    elif th["kind"] == "rookies":
        out["incomplete"] = rookie_ids is None
        ids = rookie_ids or set()
        ok = lambda p: p["id"] in ids                                        # noqa: E731
    if ok:
        for p in players_day:
            p["theme_ok"] = bool(ok(p))
    return out


def add_residuals(rot: pd.DataFrame, season0: str, full: float | None = None, min_games: int = 3) -> np.ndarray:
    """Pour chaque performance de rotation : TTFL moins le niveau HABITUEL du joueur, calcule sans ce match.
    Saison en cours : melange de la moyenne de ses autres matchs de la saison (poids n/full) et de sa moyenne de la saison precedente.
    Saison precedente : moyenne de ses autres matchs de cette saison. NaN si le joueur n'a pas assez de matchs pour estimer son niveau."""
    full = FULL_TRUST_GAMES if full is None else full
    x, cur = rot.ttfl.to_numpy(float), (rot.SEASON_YEAR == season0).to_numpy()
    d = pd.DataFrame({"pid": rot.PLAYER_ID.to_numpy(), "xc": np.where(cur, x, 0.0), "nc": cur.astype(float), "xp": np.where(~cur, x, 0.0), "np": (~cur).astype(float)})
    g = d.groupby("pid")
    Sc, Nc, Sp, Np = (g[k].transform("sum").to_numpy() for k in ("xc", "nc", "xp", "np"))
    Nc_l, Np_l = Nc - d.nc.to_numpy(), Np - d["np"].to_numpy()                 # sans la ligne elle-meme
    with np.errstate(divide="ignore", invalid="ignore"):
        mc = np.where(Nc_l > 0, (Sc - d.xc.to_numpy()) / Nc_l, np.nan)
        mp_other = np.where(Np_l > 0, (Sp - d.xp.to_numpy()) / Np_l, np.nan)
        mp_all = np.where(Np > 0, Sp / Np, np.nan)
    lam = np.clip(Nc_l / full, 0, 1)
    base_cur = np.where(~np.isnan(mp_all), np.where(~np.isnan(mc), lam * np.nan_to_num(mc) + (1 - lam) * mp_all, mp_all), np.where(Nc_l >= min_games, mc, np.nan))
    base_prev = np.where(Np_l >= min_games, mp_other, np.nan)
    return x - np.where(cur, base_cur, base_prev)


def opp_table(rot: pd.DataFrame, season0: str, wprior: float) -> tuple[pd.DataFrame, dict]:
    """Ce que chaque equipe concede a chaque poste (joueurs de MIN_ROTATION minutes et plus).
    Un match de la saison en cours pese 1, un match de la saison precedente pese wprior (0 = saison en cours seule).
    avg : score TTFL moyen concede (brut). delta : ecart avec la ligue ; si OPP_ADJUST_PLAYERS, mesure PAR RAPPORT AU NIVEAU HABITUEL des joueurs rencontres
    (une equipe qui a affronte de grosses attaques n'est plus pénalisee, une qui n'a vu que de petites attaques n'est plus favorisee).
    adj : ecart lisse vers zero, celui que le modele applique. Retourne (table par (equipe, poste), moyenne de ligue par poste)."""
    cur = (rot.SEASON_YEAR == season0).to_numpy()
    w = np.where(cur, 1.0, wprior)
    keep = w > 0
    r = rot[keep].assign(wt=w[keep])
    r["wx"] = r.ttfl * r.wt
    t = r.groupby(["opp", "pos"]).agg(wx=("wx", "sum"), w=("wt", "sum"), n=("ttfl", "size"))
    lg = r.groupby("pos").agg(wx=("wx", "sum"), w=("wt", "sum"))
    league_pos = (lg.wx / lg.w).to_dict()
    t["avg"] = t.wx / t.w
    pos_idx = t.index.get_level_values("pos")
    t["delta_raw"] = t.avg.to_numpy() - np.array([league_pos[p_] for p_ in pos_idx], dtype=float)      # AFFICHE : moyenne concedee a ce poste - moyenne de la ligue a ce poste
    if OPP_ADJUST_PLAYERS:
        r["res"] = add_residuals(rot, season0)[keep]
        rr = r[r.res.notna()].assign(wr=lambda d_: d_.res * d_.wt)
        tr = rr.groupby(["opp", "pos"]).agg(wr=("wr", "sum"), w_r=("wt", "sum"), n_r=("res", "size"))
        lr = rr.groupby("pos").agg(wr=("wr", "sum"), w_r=("wt", "sum"))
        league_res = (lr.wr / lr.w_r).to_dict()
        t = t.join(tr, how="left")
        t["w_r"], t["n_r"] = t.w_r.fillna(0.0), t.n_r.fillna(0).astype(int)
        mean_res = (t.wr / t.w_r.where(t.w_r > 0)).to_numpy()
        t["delta"] = np.nan_to_num(mean_res - np.array([league_res.get(p_, 0.0) for p_ in pos_idx], dtype=float))
        t["n"], t["w"] = t.n_r, t.w_r                                          # effectif reellement utilise pour l'estimation
        k = K_OPP
    else:
        t["delta"] = t.delta_raw
        k = K_OPP_RAW
    n_shr = t.w if OPP_SHRINK_EFFECTIVE else t.n
    t["adj"] = t.delta * n_shr / (n_shr + k)
    return t, league_pos


def opp_all_table(rot: pd.DataFrame, season0: str, wprior: float, t: pd.DataFrame) -> tuple[pd.DataFrame, float]:
    """TOUS POSTES CONFONDUS : pour chaque equipe, score TTFL moyen concede a l'ensemble des joueurs de MIN_ROTATION minutes et plus.
    delta_raw : difference avec la moyenne de la ligue (tous postes). adj : ajustement moyen que le modele applique, c'est-a-dire la moyenne des ajustements par poste
    ponderee par le nombre de performances (sert a la couleur). Retourne (table par equipe, moyenne de la ligue tous postes)."""
    cur = (rot.SEASON_YEAR == season0).to_numpy()
    w = np.where(cur, 1.0, wprior)
    keep = w > 0
    r = rot[keep].assign(wt=w[keep])
    r["wx"] = r.ttfl * r.wt
    g = r.groupby("opp").agg(wx=("wx", "sum"), w=("wt", "sum"), n=("ttfl", "size"))
    league_all = float(r.wx.sum() / r.wt.sum()) if len(r) else 0.0
    g["avg"] = g.wx / g.w
    g["delta_raw"] = g.avg - league_all
    tt = t.reset_index()
    tt["nadj"] = tt.n * tt.adj
    ag = tt.groupby("opp").agg(nadj=("nadj", "sum"), nn=("n", "sum"))
    g["adj"] = (ag.nadj / ag.nn.where(ag.nn > 0)).reindex(g.index).fillna(0.0)
    return g, league_all


def best_score_table(rows: pd.DataFrame, season0: str, wprior: float) -> tuple[dict, dict]:
    """MODE BEST PICK : pour chaque equipe (en defense), moyenne sur ses matchs du MEILLEUR score TTFL d'un joueur adverse : tous postes ("ALL"), puis le meilleur
    joueur de chaque poste (G, F, C) dans chaque match. Un match sans joueur du poste est ignore pour ce poste. Saison en cours seule tant que wprior = 0.
    Retourne ({(equipe, etiquette): {avg, n, vals}}, {etiquette: moyenne de la ligue}). vals = meilleurs scores match par match, du plus ancien au plus recent."""
    cur = (rows.SEASON_YEAR == season0).to_numpy()
    w = np.where(cur, 1.0, wprior)
    keep = w > 0
    r = rows[keep].assign(wt=w[keep])
    res, league = {}, {}
    for lab in ("ALL", "G", "F", "C"):
        rr = r if lab == "ALL" else r[r.pos == lab]
        if rr.empty:
            continue
        b = rr.groupby(["opp", "GAME_ID"]).agg(best=("ttfl", "max"), wt=("wt", "first"), date=("date", "first")).reset_index().sort_values("date")
        league[lab] = float((b.best * b.wt).sum() / b.wt.sum())
        for team, g in b.groupby("opp"):
            res[(team, lab)] = dict(avg=float((g.best * g.wt).sum() / g.wt.sum()), n=int(len(g)), vals=[int(round(x)) for x in g.best.tail(12)])
    return res, league


def best_games_detail(rows: pd.DataFrame, season0: str) -> dict:
    """Detail du MODE BEST PICK, une seule fois pour toute la saison : pour chaque equipe en defense et chaque colonne (ALL, G, F, C), la liste des matchs avec le meilleur joueur adverse :
    [date, equipe du joueur, 1 si cette equipe jouait a domicile, nom, poste, score TTFL, minutes]. La page ne garde que les matchs d'avant le jour affiche."""
    r = rows[rows.SEASON_YEAR == season0].reset_index(drop=True)
    out: dict = {}
    for lab in ("ALL", "G", "F", "C"):
        rr = r if lab == "ALL" else r[r.pos == lab].reset_index(drop=True)
        if rr.empty:
            continue
        b = rr.loc[rr.groupby(["opp", "GAME_ID"]).ttfl.idxmax()].sort_values("date")
        for team, g in b.groupby("opp"):
            out.setdefault(team, {})[lab] = [[d.strftime("%Y-%m-%d"), tm, int(h), nm, ps, int(round(sc)), int(round(mn))]
                                              for d, tm, h, nm, ps, sc, mn in zip(g.date, g.TEAM_ABBREVIATION, g.home, g.PLAYER_NAME, g.pos, g.ttfl, g.MIN)]
    return out


def build_stats(df: pd.DataFrame, cur_team: dict, names: dict, pos_map: dict, exo_banned: set, season: str, pos_extra: dict | None = None) -> list[dict]:
    """Page Stats : une ligne par joueur qui a joue au moins un match cette saison, y compris un joueur coupe.

    L'equipe affichee est la franchise ACTUELLE du joueur (celle de l'effectif NBA), meme s'il a joue pour une autre avant dans la saison ;
    vide s'il n'a plus de franchise. Moyennes TTFL brutes de la saison en cours (meme avec un seul match). Les moyennes 10 et 30 jours
    utilisent les memes fenetres que les cartes (jours calendaires avant le lendemain du dernier match joue).
    exo_ok = le joueur n'est PAS dans la liste des interdits.
    bp / bp_avg = nombre de matchs ou le joueur a eu le meilleur score TTFL des joueurs de SON POSTE dans son equipe ce soir-la
    (poste actuel G/F/C, corrections comprises ; egalite = best pick pour chacun), et sa moyenne TTFL dans ces matchs."""
    cur = df[df.SEASON_YEAR == season]
    if cur.empty:
        return []
    as_of = cur.date.max() + pd.Timedelta(days=1)
    cp = cur.assign(_pos=cur.PLAYER_ID.map(pos_map).fillna("").astype(str))
    cp = cp[cp._pos != ""]
    best = cp[cp.ttfl == cp.groupby(["GAME_ID", "TEAM_ABBREVIATION", "_pos"]).ttfl.transform("max")]
    bp_n, bp_avg = best.groupby("PLAYER_ID").size().to_dict(), best.groupby("PLAYER_ID").ttfl.mean().to_dict()
    rows = []
    for pid, g in cur.groupby("PLAYER_ID"):
        team = cur_team.get(pid) or ""                # "" : sans franchise (coupe, libre)
        w10, w30 = g[g.date >= as_of - pd.Timedelta(days=10)], g[g.date >= as_of - pd.Timedelta(days=30)]
        name = names.get(pid, str(pid))
        rows.append({"id": int(pid), "name": name, "pos": pos_map.get(pid) or "", "pos_raw": (pos_extra or {}).get(pid, ("", "nba"))[0], "pos_src": (pos_extra or {}).get(pid, ("", "nba"))[1], "team": team, "n": int(len(g)),
                     "season": r1(g.ttfl.mean()), "l30": r1(w30.ttfl.mean()) if len(w30) else None, "n30": int(len(w30)),
                     "l10": r1(w10.ttfl.mean()) if len(w10) else None, "n10": int(len(w10)), "exo_ok": norm(name) not in exo_banned,
                     "bp": int(bp_n.get(pid, 0)), "bp_avg": r1(bp_avg[pid]) if pid in bp_avg else None})
    return sorted(rows, key=lambda r: (-r["season"], r["name"]))


def build_logs(df: pd.DataFrame, pids: set, cur_team: dict, seasons: list[str], prev_if_cur_below: int = HISTORY_PREV_BELOW,
               with_dnp: bool = True) -> dict:
    """Historique match par match (le plus recent d'abord), avec DNP quand l'equipe a joue sans le joueur.

    Ligne jouee : [date, adversaire, domicile(1/0), min, pts, reb, ast, stl, blk, tov, fgm, fga, 3pm, 3pa, ftm, fta, ttfl, equipe du joueur ce soir-la]
    Ligne DNP   : [date, adversaire, domicile(1/0), None]
    """
    tg = df.drop_duplicates(["TEAM_ABBREVIATION", "GAME_ID"])[
        ["TEAM_ABBREVIATION", "GAME_ID", "date", "opp", "home", "SEASON_YEAR"]]
    team_games = {k: v.sort_values("date") for k, v in tg.groupby(["TEAM_ABBREVIATION", "SEASON_YEAR"])}
    groups = {k: v for k, v in df.groupby("PLAYER_ID")}
    out = {}
    for pid in pids:
        g = groups.get(pid)
        if g is None:
            continue
        cur_n = int((g.SEASON_YEAR == seasons[0]).sum())
        res = {}
        for si, season in enumerate(seasons):
            if si == 1 and cur_n >= prev_if_cur_below:
                continue   # saison precedente utile seulement en debut de saison
            gs = g[g.SEASON_YEAR == season].sort_values("date")
            if gs.empty:
                team = cur_team.get(pid) if si == 0 else None
                spans = [(team, None, None)] if team else []
            else:
                t = gs.groupby("TEAM_ABBREVIATION").date.agg(["min", "max"]).sort_values("min")
                spans = [(tm, r["min"], r["max"]) for tm, r in t.iterrows()]
            played = set(gs.GAME_ID)
            rows = [[r.date.strftime("%Y-%m-%d"), r.opp, int(r.home), int(round(r.MIN)), int(r.PTS), int(r.REB),
                     int(r.AST), int(r.STL), int(r.BLK), int(r.TOV), int(r.FGM), int(r.FGA), int(r.FG3M),
                     int(r.FG3A), int(r.FTM), int(r.FTA), int(r.ttfl), r.TEAM_ABBREVIATION] for r in gs.itertuples()]
            for i, (tm, mn, mx) in enumerate(spans if with_dnp else []):
                tgm = team_games.get((tm, season))
                if tgm is None:
                    continue
                lo = None if i == 0 else mn                 # 1ere equipe : depuis le debut de saison
                hi = None if i == len(spans) - 1 else mx    # derniere equipe : jusqu'a aujourd'hui
                for r in tgm.itertuples():
                    if r.GAME_ID in played or (lo is not None and r.date < lo) or (hi is not None and r.date > hi):
                        continue
                    rows.append([r.date.strftime("%Y-%m-%d"), r.opp, int(r.home), None])
            if rows:
                rows.sort(key=lambda x: x[0], reverse=True)
                res[season] = rows
        out[str(pid)] = res
    return out


def schedule_from_logs(raw: pd.DataFrame) -> pd.DataFrame:
    """Matchs deja joues, reconstitues depuis les box scores (domicile = 'vs.')."""
    g = raw[raw.MATCHUP.str.contains("vs.", regex=False)].drop_duplicates("GAME_ID")
    return pd.DataFrame({"id": g.GAME_ID.astype(str), "date": pd.to_datetime(g.GAME_DATE), "utc": "",
                         "home": g.TEAM_ABBREVIATION, "away": g.MATCHUP.str.split().str[-1], "label": ""}).reset_index(drop=True)


def write_redis_report(info: dict, names: dict, seasons: list) -> str:
    b, se = info["beta"], info["se"].get("all", ["?", "?"])
    lines = []
    if REDIS_MODEL == "equipe":
        gh = info.get("gamma_hat")
        lines += [f"MODELE RETENU : effet par equipe. Chaque joueur cle absent ({REDIS_MIN_MPG} min et plus) ajoute {REDIS_GAMMA:+.1f} point TTFL a chacun de ses coequipiers.",
                  f"  Mesure interne sur les box scores : {gh:+.2f} point par absent (reference, non utilisee ; le reglage vient du backtest)." if gh is not None else "",
                  "  Les taux par poste et par role ci-dessous sont donnes pour information : le backtest ne les confirme pas (correlation de rang proche de 0).", ""]
    tl, am = info.get("tiers") or [], info.get("abs_mean")
    if tl and am:
        listed = sum(x["cnt"] for x in tl if x["lo"] >= MIN_MPG)
        lines += ["OU VONT LES MINUTES ET LES POINTS D'UN JOUEUR CLE ABSENT ? (mesure interne sur les box scores, chaque joueur est compare a lui-meme)",
                  f"Un joueur cle absent joue en moyenne {am['M']:.0f} minutes et marque {am['E']:.0f} points TTFL. Gain moyen d'un coequipier PAR joueur cle absent :",
                  f"  {'minutes du coequipier':22s}{'joueurs/equipe':>15s}{'son TTFL':>10s}{'minutes gagnees':>17s}{'points TTFL gagnes':>20s}{'en % de son score':>19s}"]
        for x in tl:
            lines.append(f"  {x['lab']:22s}{x['cnt']:15.1f}{x['E']:10.1f}{x['dmin']:+13.2f} +/-{x['dmin_se']:.2f}{x['dttfl']:+14.2f} +/-{x['dttfl_se']:.2f}{100 * x['dttfl'] / x['E']:+14.1f} %")
        tm, tp = sum(x["cnt"] * x["dmin"] for x in tl), sum(x["cnt"] * x["dttfl"] for x in tl)
        lines += [f"  TOTAL de l'equipe : {tm:+.1f} minutes regagnees (pour {am['M']:.0f} liberees) et {tp:+.1f} points TTFL (pour {am['E']:.0f} perdus), soit {100 * tp / am['E']:.0f} % des points de l'absent.",
                  f"  Modele actuel : {REDIS_GAMMA:+.1f} point x {listed:.1f} joueurs de {MIN_MPG} minutes et plus = {REDIS_GAMMA * listed:+.1f} points TTFL par joueur cle absent, repartis de facon egale.",
                  "  Ces mesures sont faites sur les memes donnees que l'ajustement (en echantillon) : elles donnent la FORME de l'effet (comment il varie avec les minutes) plus surement que son niveau, que le backtest a valide.", ""]
    lines += [f"Redistribution quand un joueur cle (>= {REDIS_MIN_MPG} min) est absent, mesuree sur {info['n_rows']} lignes joueur-match "
             f"et {info['n_events']} absences ({seasons[1]} + {seasons[0]} en cours).",
             "Points TTFL recuperes par un coequipier, par point TTFL de l'absent (pour un receveur moyen de sa categorie) :"]
    for t, lab in (("starter", "titulaires"), ("rot", "rotation")):
        lines.append(f"  {lab:11s}: meme poste {b[t]['same']:+.3f}   autre poste {b[t]['other']:+.3f}   ({b[t].get('n_eff', 0)} lignes touchees par une absence)")
    lines.append(f"  erreur-type indicative (tous) : meme poste {se[0]}, autre poste {se[1]}")
    if info["recapture"] is not None:
        lines.append(f"Recuperation totale indicative des coequipiers ensemble : {100 * info['recapture']:.0f} % des points de l'absent")
    pr = info.get("pairs") or {}
    if pr:
        top = sorted(((v[1], k, v) for k, v in pr.items() if v[0] >= 6), reverse=True)
        lines += ["", "Duos mesures (score du coequipier SANS le joueur cle moins AVEC lui ; 6 matchs sans lui minimum).",
                  f"Mesures brutes et bruitees : l'effet retenu pour la projection est melange avec la regle generale ({K_PAIR} matchs de poids)."]
        for _, (a_, t_, tm), (n, d) in top[:12]:
            lines.append(f"  {names.get(a_, a_)} absent -> {names.get(t_, t_)} ({tm}) : {d:+.1f} points ({n} matchs sans lui)")
    txt = "\n".join(lines)
    DATA.mkdir(parents=True, exist_ok=True)
    (DATA / "redistribution.txt").write_text(txt, encoding="utf-8")
    return txt


def build(first: pd.Timestamp, n_days: int, offline: bool, lock_days: int, oracle: bool = False,
          use_snapshots: bool = True, light: bool = False) -> dict:
    raw = load_logs()
    if raw.empty:
        sys.exit("Pas de donnees. Lance d'abord :  python ttfl.py update")
    last = first + pd.Timedelta(days=n_days - 1)
    seasons = [season_of(first), prev_season(season_of(first))]
    df = prep_logs(raw, last + pd.Timedelta(days=1), seasons)
    if df.empty:
        sys.exit("Aucun box score dans le cache pour ces saisons. Lance :  python ttfl.py update")

    sched = (schedule_from_logs(raw) if oracle else
             ensure_schedule(list(pd.date_range(first - pd.Timedelta(days=3), last)), offline))
    players = load_players()
    pos_map = players.set_index("PLAYER_ID").POS.to_dict() if len(players) else {}
    pos_extra = ({int(i): (str(raw) if isinstance(raw, str) else "", src) for i, raw, src in zip(players.PLAYER_ID, players.POS_RAW if "POS_RAW" in players else [""] * len(players), players.POS_SRC)}
                 if len(players) else {})
    ov_all = load_pos_overrides()
    if ov_all:       # joueurs de la saison absents de la fiche NBA actuelle (coupes...) : la correction les atteint par leur nom dans les box scores
        found_via_logs = set()
        for pid_, nm_ in df.sort_values("date").groupby("PLAYER_ID").PLAYER_NAME.last().items():
            if pid_ not in pos_map and norm(nm_) in ov_all:
                pos_map[pid_] = ov_all[norm(nm_)]
                pos_extra[int(pid_)] = ("", "manuel")
                found_via_logs.add(norm(nm_))
        if found_via_logs:
            POS_OVERRIDE_INFO["unmatched"] = [k for k in POS_OVERRIDE_INFO["unmatched"] if k not in found_via_logs]
            POS_OVERRIDE_INFO["matched"] += len(found_via_logs)
            POS_OVERRIDE_INFO["changed"] += len(found_via_logs)
    if POS_OVERRIDE_INFO["asked"] or POS_OVERRIDE_INFO["bad"]:
        print(f"  Postes corriges a la main : {POS_OVERRIDE_INFO['matched']}/{POS_OVERRIDE_INFO['asked']} noms reconnus, {POS_OVERRIDE_INFO['changed']} changent de poste"
              + (f" - NON TROUVES : {', '.join(POS_OVERRIDE_INFO['unmatched'][:15])}" if POS_OVERRIDE_INFO["unmatched"] else "")
              + (f" - ERREURS : {'; '.join(POS_OVERRIDE_INFO['bad'][:5])}" if POS_OVERRIDE_INFO["bad"] else ""))
    # rookies = joueurs dont la 1re saison NBA est la saison en cours (champ FROM_YEAR de la fiche NBA) ; None si l'index n'a pas encore cette colonne
    rookie_ids = (set(players[players.FROM_YEAR == int(seasons[0][:4])].PLAYER_ID)
                  if len(players) and "FROM_YEAR" in players.columns and players.FROM_YEAR.notna().any() else None)
    df["pos"] = df.PLAYER_ID.map(pos_map).fillna("F")
    names = df.sort_values("date").groupby("PLAYER_ID").PLAYER_NAME.last().to_dict()
    for r in players.itertuples():                       # noms des joueurs sans match (recrues)
        if isinstance(r.NAME, str) and r.NAME:
            names.setdefault(r.PLAYER_ID, r.NAME)

    # Effectifs de la saison en cours : la liste NBA (equipe actuelle) FAIT FOI.
    # Un joueur sans equipe dans cette liste (retraite, a l'etranger, coupe) est ecarte,
    # meme s'il a des matchs en 2025-26.
    cur_team, in_index = {}, set()
    for r in players.itertuples():
        in_index.add(r.PLAYER_ID)
        if isinstance(r.TEAM, str) and r.TEAM:
            cur_team[r.PLAYER_ID] = r.TEAM
    if len(players):
        last_cur = df[df.SEASON_YEAR == seasons[0]].sort_values("date").groupby("PLAYER_ID").TEAM_ABBREVIATION.last()
        for pid, tm in last_cur.items():                 # absent de la liste mais deja vu cette saison : on le garde
            if pid not in in_index:
                cur_team[pid] = tm
    else:
        print("  ! Liste des joueurs absente (lance 'update') : equipes deduites des derniers matchs, des joueurs partis peuvent apparaitre.")
        cur_team = df.sort_values("date").groupby("PLAYER_ID").TEAM_ABBREVIATION.last().to_dict()
    # Transferts : l'equipe du dernier match joue cette saison l'emporte si ce match est posterieur a la liste NBA,
    # puis l'effectif ESPN du jour (releve plus frequent, accessible depuis GitHub) l'emporte sur tout, sauf la correction a la main.
    TRADE_INFO.update(moved=[], espn=0)
    plist = DATA / "players.csv"
    if len(players) and plist.exists():
        since = pd.Timestamp(dt.datetime.fromtimestamp(plist.stat().st_mtime).date())
        recent = df[(df.SEASON_YEAR == seasons[0]) & (df.date > since)].sort_values("date").groupby("PLAYER_ID").TEAM_ABBREVIATION.last()
        for pid, tm in recent.items():
            if cur_team.get(pid) and cur_team[pid] != tm:
                TRADE_INFO["moved"].append(f"{names.get(pid, pid)} {cur_team[pid]}->{tm} (match)")
                cur_team[pid] = tm
    esp = load_espn_rosters()
    if esp and not oracle:
        TRADE_INFO["espn"] = len(esp)
        for pid, nm in names.items():
            tm = esp.get(norm(nm))
            if tm and cur_team.get(pid) != tm:
                TRADE_INFO["moved"].append(f"{nm} {cur_team.get(pid) or '-'}->{tm} (ESPN)")
                cur_team[pid] = tm
    if TRADE_INFO["moved"]:
        print(f"  Equipes mises a jour (transferts) : {len(TRADE_INFO['moved'])} : " + ", ".join(TRADE_INFO["moved"][:12]))
    ov = DATA / "roster_override.csv"                    # corrections a la main : name,team (team = NONE pour exclure)
    if ov.exists():
        by_name = {norm(n): pid for pid, n in names.items()}
        for r in pd.read_csv(ov).itertuples():
            pid = by_name.get(norm(r.name))
            tm = "" if pd.isna(getattr(r, "team", "")) else str(r.team).strip().upper()
            if pid is None:
                print(f"  ! roster_override.csv : '{r.name}' introuvable")
            elif tm in ("", "NONE", "-"):
                cur_team.pop(pid, None)
            else:
                cur_team[pid] = tm
    if oracle:      # backtest : effectif de CE soir-la = equipe du dernier match joue dans les 30 jours precedents
        rec = df[(df.date < first) & (df.date >= first - pd.Timedelta(days=30))].sort_values("date")
        cur_team = rec.groupby("PLAYER_ID").TEAM_ABBREVIATION.last().to_dict()
    prev_mpg = df[df.SEASON_YEAR != seasons[0]].groupby("PLAYER_ID").MIN.mean()
    gone_all = sorted(((m, names.get(pid, str(pid))) for pid, m in prev_mpg.items() if pid not in cur_team), reverse=True)
    gone = [g for g in gone_all if g[0] >= 15]
    if gone_all:    # liste complete (tous niveaux de minutes) pour verifier un joueur precis
        (DATA / "joueurs_ecartes.txt").write_text(
            f"Joueurs de {seasons[1]} absents d'un effectif NBA {seasons[0]} ({len(gone_all)}), du plus utilise au moins utilise :\n"
            + "\n".join(f"{n} ({m:.0f} min par match)" for m, n in gone_all), encoding="utf-8")
    if gone:
        print(f"  Ecartes (pas dans un effectif NBA en {seasons[0]}) : {len(gone)} joueurs de {seasons[1]}, dont "
              + ", ".join(n for _, n in gone[:12]) + "  [liste complete : data/joueurs_ecartes.txt]")

    # jours de repos : calendrier des equipes (box scores + matchs a venir)
    td = team_dates(df, sched)
    df = df.merge(td[["team", "date", "rest_cat"]], left_on=["TEAM_ABBREVIATION", "date"],
                  right_on=["team", "date"], how="left")
    df["rest_cat"] = df.rest_cat.fillna("2+")
    empty_gl = df.iloc[0:0]                     # historique vide (recrue, joueur sans match avant ce jour)

    real_today = pd.Timestamp(today_et())            # "passe" = avant aujourd'hui (date US), quelle que soit --date
    by_day = {d: g for d, g in df.groupby("date")}   # box scores jour par jour (pour les scores reels)
    data_end = df.date.max()
    cur_rows = df[df.SEASON_YEAR == seasons[0]]
    cur_max = cur_rows.date.max() if len(cur_rows) else pd.NaT

    inj = get_injuries(offline) if not oracle else {"official": {}, "espn": {}, "manual": {}, "src": "backtest"}
    exo_set = {norm(n) for n in EXO_PLAYERS}
    known = {norm(n) for n in raw.PLAYER_NAME.unique()}
    exo_missing = [n for n in EXO_PLAYERS if norm(n) not in known]
    print(f"  Filtre exo : {len(EXO_PLAYERS) - len(exo_missing)}/{len(EXO_PLAYERS)} joueurs reconnus"
          + (f" - non trouves : {', '.join(exo_missing)}" if exo_missing else ""))
    picks = load_picks()
    odds_lines = team_lines(load_odds())        # cotes ESPN (info seulement : le backtest n'a montre aucun gain dans la projection)
    cache, state, alts = {}, {}, {}

    def day_ctx(day):
        dfd = df[df.date < day]
        key = len(dfd)
        if key not in cache:
            rot = dfd[dfd.MIN >= MIN_ROTATION]
            t, league_pos = opp_table(rot, seasons[0], OPP_PRIOR_WEIGHT)
            alts[key] = {w_: opp_table(rot, seasons[0], w_)[0] for w_ in OPP_ALTS} if OPP_ALTS else None
            dfd, redis = fit_redistribution(dfd, cur_team, seasons[0], pos_map)
            groups = {k: v.sort_values("date") for k, v in dfd.groupby("PLAYER_ID")}
            cache[key] = (groups, t, league_pos, redis)
        state["redis"] = cache[key][3]
        state["opp_alts"] = alts.get(key)
        return cache[key]

    def team_rest(team, day):
        prev = td[(td.team == team) & (td.date < day)].date
        if prev.empty:
            return "2+", None
        r = (day - prev.max()).days - 1
        return rest_cat(r), int(r)

    def compute_day(day, games):
        groups, t, league_pos, redis = day_ctx(day)
        iso = day.strftime("%Y-%m-%d")
        past = day < real_today
        rows_day = by_day.get(day)
        done_teams, res, best_by_team = set(), {}, {}
        if rows_day is not None:     # matchs deja joues ce jour-la : score reel de chacun
            done_teams = set(rows_day.TEAM_ABBREVIATION)
            res = {int(r.PLAYER_ID): (int(r.ttfl), int(round(r.MIN)),
                      [int(r.PTS), int(r.REB), int(r.AST), int(r.STL), int(r.BLK), int(r.TOV), int(r.FGM), int(r.FGA),
                       int(r.FG3M), int(r.FG3A), int(r.FTM), int(r.FTA)]) for r in rows_day.itertuples()}
            best_by_team = rows_day.loc[rows_day.groupby("TEAM_ABBREVIATION").ttfl.idxmax()] \
                .set_index("TEAM_ABBREVIATION").PLAYER_ID.to_dict()
        snap = load_snapshot(iso) if (past and use_snapshots) else None
        # fenetre 10 j / 30 j : on s'arrete au dernier match reellement joue de la saison en cours
        as_of = day if pd.isna(cur_max) else min(day, cur_max + pd.Timedelta(days=1))
        locks = {}
        for d, nm in picks.items():
            delta = (day - pd.Timestamp(d)).days
            if 0 <= delta <= lock_days:
                free = pd.Timestamp(d) + pd.Timedelta(days=lock_days + 1)
                locks[norm(nm)] = {"picked": d, "until": free.strftime("%Y-%m-%d"), "today": delta == 0}
        playing = {}
        for g in games.itertuples():
            playing[g.home], playing[g.away] = g.away, g.home
        heat_teams = []
        g_all, league_all = opp_all_table(df[(df.date < day) & (df.MIN >= MIN_ROTATION)], seasons[0], OPP_PRIOR_WEIGHT, t)
        best_res, league_best = best_score_table(df[df.date < day], seasons[0], OPP_PRIOR_WEIGHT)
        cur_rows_ = df[(df.SEASON_YEAR == seasons[0]) & (df.date < day)]
        games_cur = cur_rows_.groupby("TEAM_ABBREVIATION").GAME_ID.nunique().to_dict()
        opps_cur = cur_rows_.groupby("TEAM_ABBREVIATION").opp.nunique().to_dict()          # adversaires DISTINCTS deja rencontres
        for team in sorted(set(df.opp) | set(playing)):
            row = {"team": team, "plays_vs": playing.get(team)}
            for p in "GFC":
                c = t.loc[(team, p)] if (team, p) in t.index else None
                row[p] = None if c is None else {"avg": r1(c.avg), "delta": r1(c.delta_raw), "n": int(c.n), "adj": r1(c.adj)}   # adj = ecart LISSE, celui que le modele applique
            ca = g_all.loc[team] if team in g_all.index else None
            row["BEST"] = {lab: ({"avg": r1(best_res[(team, lab)]["avg"]), "delta": r1(best_res[(team, lab)]["avg"] - league_best[lab]), "n": best_res[(team, lab)]["n"], "vals": best_res[(team, lab)]["vals"]}
                                if (team, lab) in best_res else None) for lab in ("ALL", "G", "F", "C")}                     # mode best pick
            row["ALL"] = None if ca is None else {"avg": r1(ca.avg), "delta": r1(ca.delta_raw), "n": int(ca.n), "adj": r1(ca.adj)}      # tous postes confondus
            row["games"] = int(games_cur.get(team, 0))
            row["opps"] = int(opps_cur.get(team, 0))
            heat_teams.append(row)

        out_players, out_games = [], []
        listed_ids, recent_out, skipped_out = set(), {}, {}
        for g in games.sort_values("utc").itertuples():
            try:
                tip = dt.datetime.fromisoformat(g.utc.replace("Z", "+00:00")).astimezone(PARIS).strftime("%H:%M")
            except Exception:  # noqa: BLE001
                tip = ""
            rh, rhd = team_rest(g.home, day)
            ra, rad = team_rest(g.away, day)
            ln = odds_lines.get((iso, g.home))
            out_games.append({"id": g.id, "away": g.away, "home": g.home, "time": tip,
                              "home_rest": rh, "away_rest": ra, "home_rest_days": rhd, "away_rest_days": rad,
                              "spread": None if ln is None else ln[0], "total": None if ln is None else ln[1]})
            for team, opp, is_home, rcat in ((g.home, g.away, True, rh), (g.away, g.home, False, ra)):
                team_entries = []
                recap_team = team in done_teams    # match deja joue : on liste TOUS les joueurs (sans seuil de minutes) + les DNP de l'effectif
                pids_team = [pid for pid, tm in cur_team.items() if tm == team]
                if recap_team:
                    played = [int(x) for x in rows_day.loc[rows_day.TEAM_ABBREVIATION == team, "PLAYER_ID"]]
                    pids_team = list(dict.fromkeys(pids_team + played))
                for pid in pids_team:
                    gl = groups.get(pid, empty_gl)
                    mpg = wmean(gl.MIN.tail(15), np.ones(min(len(gl), 15)))
                    listed = len(gl) >= 3 and mpg >= MIN_MPG
                    if not listed and not recap_team:
                        continue
                    if listed:
                        listed_ids.add(pid)
                    pos = gl.pos.iloc[-1] if len(gl) else pos_map.get(pid, "F")
                    cur = gl[gl.SEASON_YEAR == seasons[0]]
                    prev = gl[gl.SEASON_YEAR != seasons[0]]
                    overall = wmean(gl.ttfl, gl.w)
                    # 1) point de depart : moyenne BRUTE de la saison precedente.
                    #    Seulement si le joueur a moins de 12 matchs (rookie, longue blessure) : on la complete
                    #    avec la moyenne de son poste, au prorata n / 12.
                    lg_mean = league_pos.get(pos, float(np.mean(list(league_pos.values()))))
                    w_prev = min(1.0, len(prev) / FULL_TRUST_GAMES)
                    prior = w_prev * prev.ttfl.mean() + (1 - w_prev) * lg_mean if len(prev) else lg_mean
                    # 2) saison en cours : poids n / 12 entre 3 et 12 matchs, 100 % ensuite
                    n_cur = len(cur)
                    if n_cur >= MIN_GAMES_CURRENT:
                        w_cur = min(1.0, n_cur / FULL_TRUST_GAMES)
                        season_est = w_cur * cur.ttfl.mean() + (1 - w_cur) * prior
                    else:
                        w_cur, season_est = 0.0, prior
                    # 3) moyennes 10 j et 30 j : BRUTES (c'est voulu, pour voir si le joueur est "on fire")
                    l10 = gl[gl.date >= as_of - pd.Timedelta(days=10)]
                    l30 = gl[gl.date >= as_of - pd.Timedelta(days=30)]
                    parts = [(season_est, W_SEASON)]
                    if n_cur >= MIN_GAMES_CURRENT:   # sous le seuil, rien de la nouvelle saison n'entre dans la base
                        if len(l10) >= MIN_L10_GAMES:
                            parts.append((l10.ttfl.mean(), W_L10))
                        if len(l30) >= MIN_L30_GAMES:
                            parts.append((l30.ttfl.mean(), W_L30))
                    base = sum(v * w for v, w in parts) / sum(w for _, w in parts)

                    sub_h, sub_r = gl[gl.home == is_home], gl[gl.rest_cat == rcat]
                    adj_home, venue_avg, w_home = split_adj(sub_h, overall)
                    adj_rest, rest_avg, w_rest = split_adj(sub_r, overall)
                    cell = t.loc[(opp, pos)] if (opp, pos) in t.index else None
                    adj_opp = 0.0 if cell is None else float(cell.adj) * OPP_WEIGHT
                    opp_alt = None
                    if state.get("opp_alts"):        # backtest : cellule (ecart, nombre de performances) selon le poids de la saison precedente
                        opp_alt = {str(w_): (None if (opp, pos) not in ta.index else [round(float(ta.loc[(opp, pos)].delta), 3), int(ta.loc[(opp, pos)].n), round(float(ta.loc[(opp, pos)].w), 2)])
                                   for w_, ta in state["opp_alts"].items()}
                    proj = base + adj_home + adj_rest + adj_opp
                    # part de ses moyennes recentes qui vient deja d'absences de coequipiers (meme melange que la base)
                    emb = 0.0
                    if redis["n_events"] and "boost" in gl.columns:
                        pr_b = prev["boost"].mean() if len(prev) else 0.0
                        if n_cur >= MIN_GAMES_CURRENT:
                            parts_b = [(w_cur * cur["boost"].mean() + (1 - w_cur) * pr_b, W_SEASON)]
                            if len(l10) >= MIN_L10_GAMES:
                                parts_b.append((l10["boost"].mean(), W_L10))
                            if len(l30) >= MIN_L30_GAMES:
                                parts_b.append((l30["boost"].mean(), W_L30))
                        else:
                            parts_b = [(pr_b, W_SEASON)]
                        # meme coefficient (minutes du joueur) pour le retrait que pour le gain, sinon un joueur proche d'une frontiere de tranche en recevrait deux
                        emb = REDIS_EMB_FACTOR * float(gamma_mult(mpg)[0]) * sum(v * w for v, w in parts_b) / sum(w for _, w in parts_b)

                    hm, aw = gl[gl.home], gl[~gl.home]
                    rest_splits = {c: [r1(wmean(s.ttfl, s.w)) if len(s) else None, len(s)]
                                   for c in ("B2B", "1", "2+") for s in [gl[gl.rest_cat == c]]}
                    name = names.get(pid, str(pid))
                    st, note, src = (None, "", "") if past else injury_status(inj, name, team, iso)
                    pl = {
                        "id": int(pid), "name": name, "team": team, "opp": opp, "home": is_home, "pos": pos,
                        "game": g.id, "time": tip, "status": st, "note": note, "src": src,
                        "exo": norm(name) in exo_set,
                        "lock": locks.get(norm(name)),
                        "proj": r1(proj), "base": r1(base), "season": r1(season_est), "season_n": int(n_cur),
                        "season_raw": r1(cur.ttfl.mean()) if n_cur else None, "season_w": int(round(w_cur * 100)),
                        "prior": r1(prior), "prior_n": int(len(prev)),
                        "prior_raw": r1(prev.ttfl.mean()) if len(prev) else None,

                        "l10": r1(l10.ttfl.mean()) if len(l10) else None, "n10": int(len(l10)),
                        "l30": r1(l30.ttfl.mean()) if len(l30) else None, "n30": int(len(l30)),
                        "std": r1(gl.ttfl.tail(20).std()) if len(gl) >= 5 else None, "mpg": r1(mpg),
                        "gap": int((as_of - gl.date.max()).days) if len(gl) else None, "hist_n": int(len(gl)),
                        "home_avg": r1(wmean(hm.ttfl, hm.w)) if len(hm) else None, "home_n": int(len(hm)),
                        "away_avg": r1(wmean(aw.ttfl, aw.w)) if len(aw) else None, "away_n": int(len(aw)),
                        "venue_avg": r1(venue_avg),
                        "venue_delta": r1(venue_avg - overall) if not pd.isna(venue_avg) else None,
                        "rest": rest_splits, "rest_today": rcat, "rest_avg": r1(rest_avg),
                        "venue_n": int(len(sub_h)), "venue_n_cur": int((sub_h.SEASON_YEAR == seasons[0]).sum()), "venue_w": int(round(w_home * 100)),
                        "rest_n": int(len(sub_r)), "rest_n_cur": int((sub_r.SEASON_YEAR == seasons[0]).sum()), "rest_w": int(round(w_rest * 100)),
                        "rest_delta": r1(rest_avg - overall) if not pd.isna(rest_avg) else None,
                        "opp_avg": None if cell is None else r1(cell.avg),
                        "opp_delta": None if cell is None else r1(cell.delta_raw),
                        "opp_n": 0 if cell is None else int(cell.n),
                        "adj": {"home": r1(adj_home), "rest": r1(adj_rest), "opp": r1(adj_opp), "abs": 0.0},
                        "emb": r1(emb), "abs_detail": [],
                    }
                    if opp_alt is not None:
                        pl["opp_alt"] = opp_alt
                    out_players.append(pl)
                    got = res.get(pid) if team in done_teams else None
                    pl["actual"], pl["actual_min"], pl["line"] = got if got else (None, None, None)
                    pl["dnp"] = bool(team in done_teams and pid not in res)
                    pl["actual_best"] = bool(best_by_team.get(team) == pid)
                    # ingredients du best pick : ecarts habituels du joueur autour de sa moyenne
                    pp = P_PLAY.get(st, P_PLAY_DEFAULT) if st else P_PLAY_DEFAULT
                    if oracle:     # backtest : on connait deja qui a joue ce soir-la
                        pp = 0.0 if (team in done_teams and pid not in res) else 1.0
                    pool = (gl if n_cur < FULL_TRUST_GAMES else cur).ttfl.tail(80)
                    pool_mean = float(pool.mean()) if len(pool) else float(prior)
                    resid = (pool - pool_mean).to_numpy() if len(pool) >= 8 else None
                    last_prev_team = prev.TEAM_ABBREVIATION.iloc[-1] if len(prev) else None
                    mover = bool(last_prev_team and last_prev_team != team and n_cur < FULL_TRUST_GAMES)
                    scale = float(np.clip(max(proj, 5) / max(pool_mean, 5), 0.75, 1.3)) * (MOVER_SPREAD if mover else 1.0)
                    pl["p_play"], pl["mover"] = int(round(pp * 100)), mover
                    mpg_key, basis, n_basis = role_minutes(cur, prev, team, seasons)   # minutes de role AVEC cette equipe
                    team_entries.append(dict(
                        pl=pl, pid=int(pid), pos=pos, tier="starter" if mpg >= REDIS_STARTER_MPG else "rot",
                        mpg_key=mpg_key, basis=basis, n_basis=n_basis,
                        E=float(season_est), mpg=0.0 if pd.isna(mpg) else float(mpg), pp=pp, emb=float(emb), proj0=float(proj),
                        resid=resid, sd=float(np.clip(0.35 * max(proj, 5), 6, 16)), scale=scale))
                if team_entries:
                    k = len(team_entries)
                    Tm = np.zeros((k, k))            # Tm[a, t] : points gagnes par t quand a est absent
                    if USE_REDISTRIBUTION and redis["n_events"]:
                        for ia, ea in enumerate(team_entries):
                            if ea["mpg_key"] < REDIS_MIN_MPG or ea["E"] <= 0:
                                continue
                            if REDIS_MODEL == "equipe":
                                Tm[ia, :] = REDIS_GAMMA * gamma_mult([e_["mpg"] for e_ in team_entries])
                                Tm[ia, ia] = 0.0
                                continue
                            for it, et in enumerate(team_entries):
                                if it == ia:
                                    continue
                                size = float(np.clip(et["E"] / redis["ebar"][et["tier"]], 0.4, 2.0)) if redis.get("ebar") else 1.0
                                gen = redis["beta"][et["tier"]]["same" if et["pos"] == ea["pos"] else "other"] * ea["E"] * size
                                pr = redis["pairs"].get((ea["pid"], et["pid"], team))
                                val = gen if pr is None else (pr[0] * pr[1] + K_PAIR * gen) / (pr[0] + K_PAIR)
                                Tm[ia, it] = max(0.0, val)
                    # proba d'absence : celle du statut annonce ; sans statut, le risque d'absence imprevue (sauf en backtest : presence reelle)
                    unann = np.array([(not oracle) and not e["pl"]["status"] for e in team_entries])
                    p_abs = np.array([REDIS_UNANNOUNCED if u else 1.0 - e["pp"] for u, e in zip(unann, team_entries)])
                    gross = np.minimum(p_abs @ Tm, REDIS_CAP_PTS)
                    g_unann = (p_abs * unann) @ Tm       # part du gain qui vient du seul risque d'absence imprevue
                    for it, e in enumerate(team_entries):
                        adj_abs = float(gross[it] - e["emb"])
                        pl_ = e["pl"]
                        pl_["proj_noabs"], pl_["proj"] = r1(e["proj0"]), r1(e["proj0"] + adj_abs)
                        pl_["adj"]["abs"] = r1(adj_abs)
                        pl_["abs_unann"] = r1(min(float(g_unann[it]), float(gross[it])))
                        e["mu0"] = e["proj0"] - e["emb"]    # projection "sans aucun effet d'absence"
                        pl_["abs_detail"] = [dict(name=team_entries[ia]["pl"]["name"], status=team_entries[ia]["pl"]["status"],
                                                  p_abs=int(round(100 * p_abs[ia])), gain=r1(Tm[ia, it]),
                                                  mpg=r1(team_entries[ia]["mpg_key"]), basis=team_entries[ia]["basis"], n_basis=team_entries[ia]["n_basis"])
                                             for ia in range(k) if Tm[ia, it] >= 0.3 and p_abs[ia] >= 0.3]
                        if oracle:
                            pl_["n_key_out"] = int(sum(1 for x in team_entries if x["mpg_key"] >= REDIS_MIN_MPG and x["pp"] == 0 and x is not e))
                    seed = zlib.crc32(f"{day:%Y-%m-%d}{team}".encode())
                    pp_arr = np.array([e["pp"] for e in team_entries])
                    row_scale = np.where(unann, REDIS_UNANNOUNCED / np.maximum(1.0 - pp_arr, 1e-9), 1.0)
                    probs = best_pick_probs([(e["mu0"], e["resid"], e["sd"], e["scale"], e["pp"]) for e in team_entries], seed,
                                            transfers=Tm * row_scale[:, None] if (USE_REDISTRIBUTION and redis["n_events"]) else None)
                    for e, b in zip(team_entries, probs):
                        e["pl"]["best"] = b
                    tg = set()      # matchs de l'equipe sur les 30 derniers jours (reconstitues depuis les box scores de ses joueurs)
                    for e in team_entries:
                        glx = groups.get(e["pid"])
                        if glx is not None and len(glx):
                            tg |= set(glx[(glx.TEAM_ABBREVIATION == team) & (glx.date >= day - pd.Timedelta(days=30))].GAME_ID)
                    lst = []
                    if len(tg) >= 5:
                        for e in team_entries:
                            if e["mpg_key"] < REDIS_MIN_MPG:
                                continue
                            glx = groups.get(e["pid"])
                            played = 0 if glx is None else int(((glx.TEAM_ABBREVIATION == team) & glx.GAME_ID.isin(tg)).sum())
                            if len(tg) - played >= 3:
                                lst.append(dict(name=e["pl"]["name"], missed=len(tg) - played, of=len(tg), status=e["pl"]["status"]))
                    recent_out[team] = sorted(lst, key=lambda x: -x["missed"])[:6]
                    # annonces absents (proba d'absence >= 30 %) mais qui ne sont PAS comptes comme joueurs cles : on dit pourquoi
                    skipped_out[team] = [dict(name=e["pl"]["name"], status=e["pl"]["status"], p_abs=int(round(100 * (1 - e["pp"]))),
                                              mpg=r1(e["mpg_key"]), n_basis=e["n_basis"], basis=e["basis"])
                                         for e in team_entries if e["pp"] <= 0.7 and e["mpg_key"] < REDIS_MIN_MPG][:6]
                    if oracle:   # meme simulation sans redistribution, pour comparer
                        probs0 = best_pick_probs([(e["proj0"], e["resid"], e["sd"], e["scale"], e["pp"]) for e in team_entries], seed)
                        for e, b in zip(team_entries, probs0):
                            e["pl"]["best_noabs"] = b
        matched = 0
        if snap:    # jour passe : on remet la projection telle qu'elle avait ete annoncee
            for pl_ in out_players:
                v = snap["players"].get(str(pl_["id"]))
                if v:
                    pl_["proj"], pl_["base"] = v[0], v[1]
                    pl_["adj"] = {"home": v[2], "rest": v[3], "opp": v[4], "abs": v[8] if len(v) > 8 else 0.0}
                    pl_["best"], pl_["status"], pl_["p_play"] = v[5], v[6], v[7]
                    matched += int(pl_["id"] in listed_ids)
        proj_src = None
        if past:
            proj_src = "snapshot" if snap and matched >= 0.5 * max(1, len(listed_ids)) else "reconstruction"
        out_players.sort(key=lambda p: -(p["proj"] or -99))
        return {"games": out_games, "players": out_players,
                "recent_out": recent_out, "skipped_out": skipped_out,
                "past": past, "proj_src": proj_src, "snap_saved": snap["saved"] if proj_src == "snapshot" else None,
                "has_results": any(tm in done_teams for g in games.itertuples() for tm in (g.home, g.away)),
                "heat": {"teams": heat_teams, "league": {**{k: r1(v) for k, v in league_pos.items()}, "ALL": r1(league_all)}, "league_best": {k: r1(v) for k, v in league_best.items()}},
                "projected": bool(day > data_end + pd.Timedelta(days=1)),
                "as_of": as_of.strftime("%Y-%m-%d")}

    days_out, order = {}, []
    for day in pd.date_range(first, last):
        games = sched[sched.date == day] if len(sched) else sched
        if games.empty or df[df.date < day].empty:
            continue
        iso = day.strftime("%Y-%m-%d")
        days_out[iso] = compute_day(day, games)
        days_out[iso]["theme"] = theme_for_day(iso, day, df, seasons[0], days_out[iso]["players"], rookie_ids, data_end)
        if day >= real_today and days_out[iso]["players"]:
            save_snapshot(iso, days_out[iso]["players"])
        order.append(iso)
        print(f"  {iso} : {len(games)} matchs, {len(days_out[iso]['players'])} joueurs")
    if not order:
        sys.exit(f"Aucun match NBA trouve entre le {first:%Y-%m-%d} et le {last:%Y-%m-%d}. "
                 "Essaie avec une autre date de depart (--date) ou relance 'update'.")
    pids = {p["id"] for d in days_out.values() for p in d["players"]}
    rd, redis_meta = state.get("redis"), None
    if rd and rd["n_events"]:
        redis_meta = {"beta": {t: {k: round(rd["beta"][t][k], 3) for k in ("same", "other")} for t in ("starter", "rot")},
                      "n_events": rd["n_events"], "n_rows": rd["n_rows"], "starter_mpg": REDIS_STARTER_MPG, "min_mpg": REDIS_MIN_MPG,
                      "model": REDIS_MODEL, "gamma": REDIS_GAMMA, "split_k": SPLIT_K, "unannounced": REDIS_UNANNOUNCED,
                      "recapture": None if rd["recapture"] is None else round(rd["recapture"], 2)}
        if not light:
            write_redis_report(rd, names, seasons)
    stats = [] if light else build_stats(df, cur_team, names, pos_map, exo_set, seasons[0], pos_extra)
    if not light:
        write_pos_review(stats)
    logs = {} if light else build_logs(df, pids, cur_team, seasons)
    best_games = {} if light else best_games_detail(df, seasons[0])
    if stats:      # joueurs de la page Stats sans carte dans les Conseils : leurs matchs de la saison en cours suffisent (sans DNP)
        logs.update(build_logs(df, {r["id"] for r in stats} - pids, cur_team, seasons[:1], prev_if_cur_below=0, with_dnp=False))
    return {
        "stats": stats,
        "themes": [{"date": d, "short": v["short"], "title": v["title"], "text": v["text"]} for d, v in sorted(THEME_NIGHTS.items())],
        "injury": {} if (light or oracle) else build_injury_report(inj, names, cur_team, today_et().isoformat()),
        "logs": logs, "best_games": best_games,
        "order": order, "days": days_out, "generated": dt.datetime.now(PARIS).strftime("%d/%m/%Y %H:%M"),
        "meta": {"lock_days": lock_days, "seasons": seasons, "injuries": inj["src"],
                 "w": [W_L10, W_L30, W_SEASON], "min10": MIN_L10_GAMES, "min30": MIN_L30_GAMES, "min_rotation": MIN_ROTATION, "n_picks": len(picks),
                 "data_end": data_end.strftime("%Y-%m-%d"),
                 "min_games": MIN_GAMES_CURRENT, "full_games": FULL_TRUST_GAMES,
                 "n_sim": N_SIM, "history_days": HISTORY_DAYS, "split_k": SPLIT_K, "top": {"kappa": TOP_KAPPA, "best_w": TOP_BEST_W, "best_cap": TOP_BEST_CAP}, "opp_prior_weight": OPP_PRIOR_WEIGHT, "opp_k": K_OPP if OPP_ADJUST_PLAYERS else K_OPP_RAW, "opp_adjusted": OPP_ADJUST_PLAYERS, "redis": redis_meta, "exo_total": len(EXO_PLAYERS), "exo_matched": len(EXO_PLAYERS) - len(exo_missing), "min_mpg": MIN_MPG},
    }


def split_report(df: pd.DataFrame) -> list[str]:
    """Domicile et repos : a partir de combien de matchs l'ecart observe merite-t-il d'etre applique ?"""
    if not {"gap_home", "gap_rest", "n_home", "n_rest"} <= set(df.columns):
        return []
    out = ["", "4) DOMICILE ET REPOS : a partir de combien de matchs l'ecart observe merite-t-il d'etre applique ?",
           "   pente = part de l'ecart observe qui se retrouve reellement ce soir-la (1,00 = a appliquer en entier ; 0 = du bruit)"]
    for lab, nc, gc, ac in (("domicile / exterieur", "n_home", "gap_home", "a_home"), ("repos", "n_rest", "gap_rest", "a_rest")):
        g = df[[nc, gc, ac, "actual", "proj"]].astype(float).dropna()
        g = g[g[nc] >= MIN_GAMES_CURRENT]
        r, x, n_ = (g.actual - g.proj + g[ac]).to_numpy(), g[gc].to_numpy(), g[nc].to_numpy()   # resultat reel sans cet ajustement
        out.append(f"  {lab} :  matchs dans le contexte -> pente mesuree")
        for lo, hi in ((3, 11), (12, 19), (20, 29), (30, 44), (45, 64), (65, 9999)):
            m = (n_ >= lo) & (n_ <= hi)
            if m.sum() >= 150 and x[m].std() > 0:
                b, c0 = np.polyfit(x[m], r[m], 1)
                se = float(np.sqrt(np.var(r[m] - (b * x[m] + c0)) / (m.sum() * np.var(x[m]))))
                out.append(f"    {str(lo) + ('-' + str(hi) if hi < 9999 else ' et +'):>10s} matchs   n={int(m.sum()):5d}   pente {b:+.2f} +/- {se:.2f}   (ecart observe typique : {x[m].std():.1f} point)")
    gh, gr = df.gap_home.astype(float).fillna(0).to_numpy(), df.gap_rest.astype(float).fillna(0).to_numpy()
    nh, nr = df.n_home.astype(float).fillna(0).to_numpy(), df.n_rest.astype(float).fillna(0).to_numpy()
    y = df.actual.to_numpy(float)
    sans = df.proj.to_numpy(float) - df.a_home.to_numpy(float) - df.a_rest.to_numpy(float)
    wk = lambda n, K: np.where(n >= MIN_GAMES_CURRENT, n / (n + K), 0.0)
    cur = y - df.proj.to_numpy(float)
    out += ["", "   Regle de ponderation (meme formule pour domicile et repos), erreur de la projection complete :",
            f"   {'regle':36s}{'RMSE':>8s}{'vs regle en vigueur':>22s}{'test apparie':>14s}"]
    rows_ = [(f"EN VIGUEUR : n/(n+{SPLIT_K:g})", None)] + [(f"n/(n+{K})", K) for K in (10, 20, 40, 80, 160, 320, 640)] + [("aucun ajustement", np.inf)]
    best = (1e9, None, 0.0)
    for lab, K in rows_:
        if K is None:
            e = cur
        elif np.isinf(K):
            e = y - sans
        else:
            e = y - (sans + wk(nh, K) * gh + wk(nr, K) * gr)
        rm_ = float(np.sqrt(np.mean(e ** 2)))
        d = cur ** 2 - e ** 2
        t = float(d.mean() / (d.std() / np.sqrt(len(d)))) if d.std() > 0 else 0.0
        out.append(f"   {lab:36s}{rm_:8.2f}{rm_ - float(np.sqrt(np.mean(cur ** 2))):+22.3f}{t:+14.1f}")
        if K is not None and rm_ < best[0]:
            best = (rm_, lab, t)
    verdict = ("elle fait nettement mieux que la regle en vigueur" if best[2] > 2 else
               "mais la difference avec la regle en vigueur n'est pas prouvee" if best[2] > -2 else "elle fait moins bien que la regle en vigueur")
    out.append(f"   -> regle la plus precise parmi celles testees : {best[1]} (test apparie {best[2]:+.1f}) : {verdict}.")
    return out


def gamma_shape_report(df: pd.DataFrame) -> list[str]:
    """Le gain par joueur cle absent doit-il dependre des minutes du coequipier ? (les gains et le retrait sont tous deux proportionnels a gamma)"""
    if not {"mpg", "base", "adj"} <= set(df.columns) or len(df) < 500:
        return []
    y, proj, adj = df.actual.to_numpy(float), df.proj.to_numpy(float), df.adj.to_numpy(float)
    mpg = df.mpg.astype(float).to_numpy()
    cur = gamma_mult(mpg)                                   # multiplicateur deja applique dans cette execution
    tier_mult = np.ones(len(mpg))
    for lo, hi, mult in GAMMA_SHAPE:
        tier_mult[(mpg >= lo) & (mpg < hi)] = mult
    base = df.base.to_numpy(float)
    prop = np.where(mpg >= MIN_MPG, base, np.nan)
    prop_mult = np.where(np.isnan(prop), 1.0, prop / np.nanmean(prop))
    cands = (("uniforme (+REDIS_GAMMA pour tous)", np.ones(len(mpg))),
             ("par tranche de minutes (forme mesuree)", tier_mult),
             ("proportionnel a la production du joueur", prop_mult))
    out = ["", "5) LE GAIN PAR ABSENT DOIT-IL DEPENDRE DES MINUTES DU COEQUIPIER ?  (meme backtest, trois regles de repartition)",
           f"   {'regle':42s}{'RMSE':>8s}{'vs regle uniforme':>20s}{'test apparie':>14s}"]
    ref = None
    for lab, mult in cands:
        e = y - (proj - adj + adj * mult / cur)
        if ref is None:
            ref = e
        rm_ = float(np.sqrt(np.mean(e ** 2)))
        d = ref ** 2 - e ** 2
        t = float(d.mean() / (d.std() / np.sqrt(len(d)))) if d.std() > 0 else 0.0
        out.append(f"   {lab:42s}{rm_:8.3f}{rm_ - float(np.sqrt(np.mean(ref ** 2))):+20.4f}{t:+14.1f}")
    out.append("   Test apparie > +2 : cette regle fait nettement mieux que le gain uniforme ; < -2 : nettement moins bien.")
    aff = df[(df.key_out >= 1)] if "key_out" in df.columns else df
    ti = df.index.get_indexer(aff.index)
    if len(ti) > 300:
        r0 = (aff.actual - aff.proj0).to_numpy(float)
        out += ["", "   Ecart reel de la projection SANS redistribution selon les minutes du joueur, equipes avec absent(s) cle(s) : ce que le gain doit corriger"]
        out.append(f"   {'minutes du joueur':20s}{'n':>7s}{'ecart reel':>12s}{'ajustement fait':>17s}")
        for lo, hi, _ in GAMMA_SHAPE:
            mk = ((aff.mpg >= lo) & (aff.mpg < hi)).to_numpy()
            if mk.sum() >= 80:
                out.append(f"   {str(lo) + '-' + str(hi) + ' min':20s}{int(mk.sum()):7d}{r0[mk].mean():+12.2f}{aff.adj.to_numpy(float)[mk].mean():+17.2f}")
    return out


def _k_eff() -> float:
    """Lissage reellement applique a la mesure de poste contre equipe."""
    return K_OPP if OPP_ADJUST_PLAYERS else K_OPP_RAW


def opp_weight_report(df: pd.DataFrame) -> list[str]:
    """Section 6 : quel poids donner a la saison precedente (et quel lissage) dans les moyennes « poste contre equipe » ?"""
    if "opp_alt" not in df.columns:
        return []
    d = df[df.opp_alt.map(lambda x: isinstance(x, dict) and len(x) > 0)]
    if len(d) < 500:
        return []
    y, proj = d.actual.to_numpy(float), d.proj.to_numpy(float)
    base = proj - d.a_opp.to_numpy(float)                                    # projection SANS l'ajustement poste contre equipe
    cell = lambda w: np.array([(alt.get(str(w)) or [0.0, 0, 0.0])[0:3] for alt in d.opp_alt], dtype=float)   # noqa: E731  (ecart, nb de performances, effectif pondere)
    cells = {w: cell(w) for w in OPP_ALTS}

    def adj(w, k):
        dl, n = cells[w][:, 0], cells[w][:, 2 if OPP_SHRINK_EFFECTIVE else 1]
        return dl * n / np.maximum(n + k, 1e-9) * OPP_WEIGHT
    chk = np.abs(base + adj(OPP_PRIOR_WEIGHT, _k_eff()) - proj) if OPP_PRIOR_WEIGHT in cells else None
    out = ["", "6) « POSTE CONTRE EQUIPE » : quel poids donner a la saison precedente ?  (un match de la saison en cours pese 1)",
           f"   {len(d)} performances. Effet en vigueur : poids {OPP_PRIOR_WEIGHT:g} par match de la saison precedente, lissage K={_k_eff():g}."]
    if chk is not None and (chk > 0.15).mean() > 0.02:
        out.append(f"   (controle : l'ajustement recalcule differe du vrai pour {100 * (chk > 0.15).mean():.0f} % des lignes, lecture indicative)")
    out.append(f"   {'regle':50s}{'RMSE':>8s}{'vs en vigueur':>15s}{'test apparie':>14s}")
    e_cur = y - proj
    rm = lambda e: float(np.sqrt(np.mean(e ** 2)))                              # noqa: E731
    cands = [(f"EN VIGUEUR : x{OPP_PRIOR_WEIGHT:g}, K={_k_eff():g}", None)]
    for w in sorted(cells):
        lab = "saison en cours SEULE (x0)" if w == 0 else ("poids egal (x1)" if w == 1 else f"saison precedente x{w:g}")
        for k in sorted({15, 25, 40, 80}):
            if (w, k) != (OPP_PRIOR_WEIGHT, _k_eff()):
                cands.append((f"{lab}, K={k}", (w, k)))
    cands.append(("aucun ajustement poste contre equipe", "none"))
    for lab, key in cands:
        e = e_cur if key is None else (y - base if key == "none" else y - (base + adj(*key)))
        t = float((e_cur ** 2 - e ** 2).mean() / ((e_cur ** 2 - e ** 2).std() / np.sqrt(len(e)))) if key is not None and (e_cur ** 2 - e ** 2).std() > 0 else 0.0
        out.append(f"   {lab:50s}{rm(e):8.3f}{rm(e) - rm(e_cur):+15.4f}{t:+14.1f}")
    out.append("   Test apparie > +2 : cette regle fait nettement mieux que celle en vigueur ; < -2 : nettement moins bien. Le dernier cas dit si cet ajustement aide du tout.")
    return out


def top_index(proj, std, best, std_ref, best_ref) -> float:
    """Indice du TOP 10 du soir, en points equivalents : projection - penalite de risque + bonus de plafond (borne).
    std_ref et best_ref sont les medianes du jour (tous les joueurs listes), pour que l'indice ne depende pas des filtres."""
    pen = TOP_KAPPA * ((std if std is not None else std_ref) - std_ref)
    bonus = max(-TOP_BEST_CAP, min(TOP_BEST_CAP, TOP_BEST_W * ((best if best is not None else best_ref) - best_ref)))
    return float(proj - pen + bonus)


def top_rank_report(df: pd.DataFrame) -> list[str]:
    """Section 7 : le classement du TOP 10 (projection - risque + plafond) fait-il aussi bien que la projection seule ?
    On compare le score REEL du n°1, du top 3 et du top 10 de chaque soiree (candidats = joueurs ayant reellement joue)."""
    if not {"day", "actual", "proj", "best", "std"} <= set(df.columns):
        return []
    d = df.dropna(subset=["actual", "proj"]).copy()
    d = d[d.groupby("day").day.transform("size") >= 12]
    if d.day.nunique() < 10:
        return []
    variants = [("projection seule (reference)", 0.0, 0.0), ("+ risque seul", TOP_KAPPA, 0.0), ("+ plafond seul", 0.0, TOP_BEST_W), ("indice complet (celui du TOP 10)", TOP_KAPPA, TOP_BEST_W)]
    res = {lab: {"n1": [], "t3": [], "t10": []} for lab, _, _ in variants}
    for _, g in d.groupby("day"):
        stdv, bestv = pd.to_numeric(g["std"], errors="coerce"), pd.to_numeric(g["best"], errors="coerce")
        sr, br = float(stdv.median()), float(bestv.median())
        for lab, k, w in variants:
            idx = g.proj.to_numpy(float) - k * (stdv.fillna(sr).to_numpy(float) - sr) + np.clip(w * (bestv.fillna(br).to_numpy(float) - br), -TOP_BEST_CAP, TOP_BEST_CAP)
            o = g.assign(idx=idx).sort_values(["idx", "proj"], ascending=False).actual.to_numpy(float)
            res[lab]["n1"].append(o[0]); res[lab]["t3"].append(o[:3].mean()); res[lab]["t10"].append(o[:10].mean())
    n = len(res[variants[0][0]]["n1"])
    ref = {m: np.array(res[variants[0][0]][m]) for m in ("n1", "t3", "t10")}
    out = ["", f"7) CLASSEMENT « TOP 10 DU SOIR » : indice (projection - risque + plafond) contre projection seule, sur {n} soirees",
           f"   Score REEL moyen du n°1, du top 3 et du top 10 de chaque soiree (candidats = joueurs ayant reellement joue). Reglages : risque {TOP_KAPPA:g}, plafond {TOP_BEST_W:g} (borne {TOP_BEST_CAP:g}).",
           f"   {'classement par...':36s}{'n°1':>8s}{'vs ref.':>9s}{'test':>7s}{'top 3':>9s}{'vs ref.':>9s}{'top 10':>9s}{'vs ref.':>9s}"]
    verdict = None
    for lab, _, _ in variants:
        cells = []
        for m in ("n1", "t3", "t10"):
            x = np.array(res[lab][m]); dd = x - ref[m]
            t = float(dd.mean() / (dd.std(ddof=1) / np.sqrt(n))) if dd.std(ddof=1) > 0 else 0.0
            cells.append((x.mean(), dd.mean(), t))
        out.append(f"   {lab:36s}{cells[0][0]:8.2f}{cells[0][1]:+9.2f}{cells[0][2]:+7.1f}{cells[1][0]:9.2f}{cells[1][1]:+9.2f}{cells[2][0]:9.2f}{cells[2][1]:+9.2f}")
        if lab.startswith("indice complet"):
            verdict = cells[0]
    if verdict:
        ok = verdict[1] > -1.0 and verdict[2] > -2.0
        out.append(f"   Regle fixee d'avance : le classement du TOP 10 « ne fait pas moins bien » si le n°1 perd moins de 1 point et si le test apparie reste au-dessus de -2. Resultat : {verdict[1]:+.2f} point, test {verdict[2]:+.1f} -> "
                   + ("NON-INFERIORITE ACQUISE" if ok else "NON ACQUISE : revoir les reglages (mettre TOP_KAPPA et TOP_BEST_W a 0 revient a la projection seule)")
                   + f". Ecart-type d'une moyenne sur {n} soirees : ~{float(np.std(ref['n1'], ddof=1) / np.sqrt(n)):.1f} point : une difference plus petite n'est pas mesurable.")
    return out


def robustness_report(df: pd.DataFrame, exclude_exo: bool = False) -> list[str]:
    """Apport de chaque composante, sensibilite aux poids, et simulation de la strategie 'jouer le n°1 chaque soir'."""
    out = ["", "=" * 74, "ROBUSTESSE DU MODELE COMPLET (toutes composantes, pas seulement la redistribution)", "=" * 74]
    y = df.actual.to_numpy(float)
    comp = {k: df[c].to_numpy(float) for k, c in (("base", "base"), ("domicile", "a_home"), ("repos", "a_rest"),
                                                    ("poste vs equipe", "a_opp"), ("absences", "adj"))}
    full = sum(comp.values())
    rm = lambda e: float(np.sqrt(np.mean(e ** 2)))
    tstat = lambda d: float(d.mean() / (d.std() / np.sqrt(len(d)))) if d.std() > 0 else 0.0
    out += ["", f"1) Apport de chaque composante ({len(df)} performances). On retire une composante de la projection finale (RMSE {rm(y - full):.2f}) :",
            f"  {'projection sans...':26s}{'RMSE':>8s}{'effet de la retirer':>22s}{'test apparie':>14s}"]
    for k in ("domicile", "repos", "poste vs equipe", "absences"):
        e_wo, e_full = y - (full - comp[k]), y - full
        d = e_wo ** 2 - e_full ** 2
        out.append(f"  {k:26s}{rm(e_wo):8.2f}{rm(e_wo) - rm(e_full):+22.3f}{tstat(d):+14.1f}")
    e_base = y - comp["base"]
    out.append(f"  {'TOUT (base seule)':26s}{rm(e_base):8.2f}{rm(e_base) - rm(y - full):+22.3f}{tstat(e_base ** 2 - (y - full) ** 2):+14.1f}")
    out.append("  Test apparie > +2 : la composante aide nettement ; entre -2 et +2 : sans effet prouve ; < -2 : elle nuit.")

    s_ = df.season.to_numpy(float)
    l10, l30 = df.l10.astype(float).to_numpy(), df.l30.astype(float).to_numpy()
    n3 = df.season_n.to_numpy() >= MIN_GAMES_CURRENT

    def alt_base(w10, w30, ws):
        has10 = n3 & ~np.isnan(l10) & (df.n10.to_numpy() >= MIN_L10_GAMES)
        has30 = n3 & ~np.isnan(l30) & (df.n30.to_numpy() >= MIN_L30_GAMES)
        num = ws * s_ + np.where(has10, w10 * np.nan_to_num(l10), 0) + np.where(has30, w30 * np.nan_to_num(l30), 0)
        return num / (ws + np.where(has10, w10, 0) + np.where(has30, w30, 0))
    chk = np.abs(alt_base(W_L10, W_L30, W_SEASON) - comp["base"])
    adj_only = full - comp["base"]
    out += ["", "2) Sensibilite aux poids de la base (10 jours / 30 jours / saison), avec les memes ajustements par-dessus :"]
    if (chk > 0.15).mean() > 0.02:
        out.append(f"  (controle : la base recalculee differe de la vraie pour {100 * (chk > 0.15).mean():.0f} % des lignes, lecture indicative)")
    out.append(f"  {'poids':20s}{'RMSE':>8s}{'vs poids actuels':>20s}{'test apparie':>14s}")
    cur_e = y - (alt_base(W_L10, W_L30, W_SEASON) + adj_only)
    for lab, w in (("actuels", (W_L10, W_L30, W_SEASON)), ("equilibres", (1 / 3, 1 / 3, 1 / 3)), ("saison dominante", (0.15, 0.25, 0.60)),
                   ("saison seule", (0.0, 0.0, 1.0)), ("tres court terme", (0.60, 0.20, 0.20)), ("sans 10 jours", (0.0, 0.5, 0.5))):
        e = y - (alt_base(*w) + adj_only)
        out.append(f"  {lab + ' ' + '/'.join(f'{int(round(100 * v))}' for v in w):20s}{rm(e):8.2f}{rm(e) - rm(cur_e):+20.3f}{tstat(e ** 2 - cur_e ** 2) * -1:+14.1f}")
    out.append("  Test apparie > +2 : ces poids font NETTEMENT mieux que les actuels ; < -2 : nettement moins bien.")

    out += split_report(df)
    out += gamma_shape_report(df)
    out += opp_weight_report(df)
    out += top_rank_report(df)
    out += odds_backtest_report(df)
    d = df.assign(brut=alt_base(W_L10, W_L30, W_SEASON))
    if exclude_exo:
        d = d[~d.exo]
    d["modele"], d["sans_redis"] = d.proj, d.proj0
    d["j10"] = d.l10.astype(float).fillna(d.season)
    d["j30"] = d.l30.astype(float).fillna(d.season)
    d["saison_c"] = d.season
    strat = (("modele", "Projection du modele"), ("sans_redis", "Modele sans redistribution"), ("brut", "Melange brut 10/30/saison"),
             ("j10", "Moyenne 10 jours"), ("j30", "Moyenne 30 jours"), ("saison_c", "Moyenne saison"))
    per = []
    for day, g in d.groupby("day"):
        if len(g) < 8:
            continue
        row = {"day": day, "hasard": g.actual.mean(), "max": g.actual.max()}
        for col, _ in strat:
            o = g.sort_values(col, ascending=False)
            row[col + "1"], row[col + "3"], row[col + "5"] = o.actual.iloc[0], o.actual.iloc[:3].mean(), o.actual.iloc[:5].mean()
            row[col + "p1"] = o[col].iloc[0]
        per.append(row)
    P = pd.DataFrame(per)
    out += ["", f"3) SIMULATION DE LA STRATEGIE : chaque soir, on joue le n°1 de chaque classement ({len(P)} soirees, joueurs ayant joue ce soir-la"
                + (", hors filtre exo" if exclude_exo else "") + ") :",
            f"  {'classement':30s}{'n°1':>8s}{'top 3':>8s}{'top 5':>8s}{'n°1 vs modele':>16s}{'test':>7s}"]
    if len(P) >= 5:
        for col, lab in strat:
            diff = P[col + "1"] - P["modele1"]
            out.append(f"  {lab:30s}{P[col + '1'].mean():8.1f}{P[col + '3'].mean():8.1f}{P[col + '5'].mean():8.1f}"
                       + (f"{diff.mean():+16.2f}{tstat(diff):+7.1f}" if col != "modele" else f"{'':>16s}{'':>7s}"))
        out.append(f"  {'Au hasard parmi les joueurs':30s}{P.hasard.mean():8.1f}")
        out.append(f"  {'Meilleur possible (a posteriori)':30s}{P['max'].mean():8.1f}")
        out += ["", f"  Biais du n°1 du modele : projection moyenne {P.modelep1.mean():.1f}, score reel {P.modele1.mean():.1f} "
                    f"(ecart {P.modele1.mean() - P.modelep1.mean():+.1f} : plus il est negatif, plus le classement surestime son favori).",
                f"  Lecture : un ecart n°1 vs modele de +1,0 avec un test sous 2 n'est pas distinguable du hasard sur {len(P)} soirees ;"
                f" l'erreur-type d'un score de n°1 est d'environ {P.modele1.std() / np.sqrt(len(P)):.1f} point."]
    else:
        out.append("  Pas assez de soirees (il en faut au moins 5 ; vise 60 ou plus avec --step 1).")
    return out


def cmd_backtest(a):
    """Rejoue des soirees passees avec les seules donnees d'avant chaque match et la presence reelle des joueurs,
    puis compare les previsions AVEC et SANS redistribution."""
    global OPP_ALTS
    OPP_ALTS = tuple(sorted({0.0, 0.08, 0.15, 0.25, 0.5, 1.0, OPP_PRIOR_WEIGHT}))       # section 6 : poids de la saison precedente dans « poste vs equipe »
    logs = load_logs()
    if logs.empty:
        sys.exit("Pas de donnees. Lance d'abord :  python ttfl.py update")
    game_days = sorted(pd.to_datetime(logs.GAME_DATE.unique()))
    end = pd.Timestamp(a.end) if a.end else game_days[-1]
    window = [d for d in game_days if end - pd.Timedelta(days=a.days - 1) <= d <= end]
    days = window[::a.step]
    if not days:
        sys.exit("Aucune soiree avec des matchs dans cette fenetre. Essaie une autre date de fin (--end AAAA-MM-JJ).")
    print(f"Backtest : {len(days)} soirees (une sur {a.step}) entre le {days[0]:%d/%m/%Y} et le {days[-1]:%d/%m/%Y} ...")
    rows = []
    for i, d in enumerate(days, 1):
        t0 = time.time()
        with contextlib.redirect_stdout(io.StringIO()):
            try:
                data = build(d, 1, True, LOCK_DAYS, oracle=True, use_snapshots=False, light=True)
            except SystemExit:
                data = None
        iso = d.strftime("%Y-%m-%d")
        if not data or iso not in data["days"]:
            print(f"  {i}/{len(days)} {iso} : pas de match")
            continue
        for p in data["days"][iso]["players"]:
            if p["actual"] is not None and p["mpg"] is not None and p["mpg"] >= MIN_MPG and (p.get("hist_n") or 0) >= 3:
                rows.append(dict(day=iso, game=p["game"], team=p["team"], id=p["id"], actual=p["actual"], proj=p["proj"], adj=p["adj"].get("abs") or 0.0,
                                 proj0=p.get("proj_noabs", p["proj"]), best=p["best"], best0=p.get("best_noabs", p["best"]), emb=p.get("emb") or 0.0, mpg=p["mpg"], std=p.get("std"), opp_alt=p.get("opp_alt"), base=p["base"], a_home=p["adj"]["home"], a_rest=p["adj"]["rest"], a_opp=p["adj"]["opp"],
                                 l10=p["l10"], l30=p["l30"], n10=p.get("n10", 0), n30=p.get("n30", 0), season=p["season"], season_n=p["season_n"], exo=bool(p.get("exo")),
                                 n_home=p["venue_n"], gap_home=p["venue_delta"], n_rest=p["rest_n"], gap_rest=p["rest_delta"],
                                 key_out=p.get("n_key_out", 0), is_best=p["actual_best"]))
        print(f"  {i}/{len(days)} {iso} : {sum(1 for r in rows if r['day'] == iso)} joueurs ({time.time() - t0:.0f} s)")
    if not rows:
        sys.exit("Aucun joueur evalue.")
    df = pd.DataFrame(rows)
    out = [f"Modele de redistribution : {REDIS_MODEL}" + (f" (REDIS_GAMMA = {REDIS_GAMMA})" if REDIS_MODEL == "equipe" else f" (REDIS_STRENGTH = {REDIS_STRENGTH})"),
           f"Backtest sur {df.day.nunique()} soirees, {len(df)} performances (joueurs a {MIN_MPG} min et plus de moyenne). "
           f"Presence des joueurs : celle du soir meme (les blessures passees ne sont pas connues).", ""]
    out.append("Projection, en points TTFL. Erreur = ecart quadratique moyen (plus bas = mieux) ; biais = reel - projection :")
    out.append(f"  {'':44s}{'sans redistrib.':>16s}{'avec':>9s}{'biais sans':>12s}{'biais avec':>12s}")
    verdicts = {}
    for lab, m in (("tous les joueurs", df.index == df.index),
                   ("equipes avec au moins 1 absent cle", df.key_out >= 1),
                   ("equipes sans absent cle", df.key_out == 0)):
        x = df[m]
        if len(x) < 2:
            continue
        e0, e1 = x.actual - x.proj0, x.actual - x.proj
        d = e0 ** 2 - e1 ** 2                              # test apparie : > 0 = la redistribution fait mieux
        t_stat = d.mean() / (d.std() / np.sqrt(len(d))) if d.std() > 0 else 0.0
        verdicts[lab] = (t_stat, len(x))
        out.append(f"  {lab + f' (n={len(x)})':44s}{np.sqrt((e0 ** 2).mean()):16.2f}{np.sqrt((e1 ** 2).mean()):9.2f}"
                   f"{e0.mean():12.2f}{e1.mean():12.2f}   test apparie : {t_stat:+.1f}")
    # best pick : probabilite donnee au vrai meilleur de l'equipe
    bp = []
    for (day, game, team), g in df.groupby(["day", "game", "team"]):
        w = g[g.is_best]
        if len(w):
            bp.append(dict(key_out=int(g.key_out.max()), p=w.best.iloc[0] / 100, p0=w.best0.iloc[0] / 100,
                           top=int(g.loc[g.best.idxmax(), "is_best"]), top0=int(g.loc[g.best0.idxmax(), "is_best"])))
    if bp:
        b = pd.DataFrame(bp)
        out += ["", "Best pick : perte logarithmique sur le vrai meilleur de l'equipe (plus bas = mieux), et part de fois ou le favori gagne :"]
        out.append(f"  {'':44s}{'sans redistrib.':>16s}{'avec':>9s}")
        for lab, m in (("toutes les equipes", b.index == b.index), ("equipes avec au moins 1 absent cle", b.key_out >= 1)):
            x = b[m]
            if len(x):
                out.append(f"  {lab + f' (n={len(x)})':44s}{-np.log(x.p0.clip(1e-3)).mean():9.3f}{-np.log(x.p.clip(1e-3)).mean():16.3f}"
                           f"   favori : {100 * x.top0.mean():.0f} % -> {100 * x.top.mean():.0f} %")
    x = df
    if len(x) > 200 and x.adj.std() > 0:
        y = (x.actual - x.proj0).to_numpy()
        gain_name, gain_val = ("REDIS_GAMMA", REDIS_GAMMA) if REDIS_MODEL == "equipe" else ("REDIS_STRENGTH", REDIS_STRENGTH)
        emb_, gross_ = x.emb.to_numpy(), x.adj.to_numpy() + x.emb.to_numpy()
        X = np.column_stack([np.ones(len(y)), gross_, -emb_])
        coef, *_ = np.linalg.lstsq(X, y, rcond=None)
        s2 = float(((y - X @ coef) ** 2).sum() / max(1, len(y) - 3))
        se3 = np.sqrt(np.diag(s2 * np.linalg.pinv(X.T @ X)))
        out += ["", "Calibrage separe (regression du resultat reel sur les deux composantes ; 1,00 = le reglage actuel est juste) :",
                f"  gains du soir ({gain_name} = {gain_val}) : x{coef[1]:.2f} +/- {se3[1]:.2f}",
                f"  retrait de l'effet des absences passees (REDIS_EMB_FACTOR = {REDIS_EMB_FACTOR}) : x{coef[2]:.2f} +/- {se3[2]:.2f}",
                f"  decalage general de la base (ni l'un ni l'autre) : {coef[0]:+.2f} point"]
        if len(x) >= 500 and (abs(coef[1] - 1) > 2 * se3[1] or abs(coef[2] - 1) > 2 * se3[2]):
            out.append(f"  -> pour corriger : {gain_name} = {gain_val * float(np.clip(coef[1], 0.0, 2.0)):.2f}, "
                       f"REDIS_EMB_FACTOR = {REDIS_EMB_FACTOR * float(np.clip(coef[2], 0.0, 2.0)):.2f}  (en haut de ttfl.py)")
        bins = [-99, -2, -0.5, 0.5, 2, 99]
        labs = ["<= -2", "-2 a -0,5", "-0,5 a +0,5", "+0,5 a +2", ">= +2"]
        out += ["", "Par tranche d'ajustement prevu (ajustement total = gains - retrait) : ce que la projection sans redistribution avait de travers :"]
        out.append(f"  {'tranche':14s}{'n':>7s}{'prevu':>9s}{'reel':>8s}")
        for lo, hi, lab in zip(bins[:-1], bins[1:], labs):
            m = (x.adj > lo) & (x.adj <= hi)
            if m.sum() >= 20:
                out.append(f"  {lab:14s}{int(m.sum()):7d}{x.adj[m].mean():+9.2f}{(x.actual - x.proj0)[m].mean():+8.2f}")
    if len(df) > 200 and df.adj.std() > 0:
        r0 = df.actual - df.proj0
        out += ["", "Selon le nombre de joueurs cles absents dans l'equipe (ajustement prevu vs ce que la projection sans redistribution avait de travers) :",
                f"  {'absents cles':14s}{'n':>7s}{'prevu':>9s}{'reel':>8s}"]
        for lab, m in (("0", df.key_out == 0), ("1", df.key_out == 1), ("2", df.key_out == 2), ("3 et plus", df.key_out >= 3)):
            if m.sum() >= 20:
                out.append(f"  {lab:14s}{int(m.sum()):7d}{df.adj[m].mean():+9.2f}{r0[m].mean():+8.2f}")
        out += ["", "Selon le role du joueur :", f"  {'role':14s}{'n':>7s}{'prevu':>9s}{'reel':>8s}"]
        for lab, m in (("titulaire", df.mpg >= REDIS_STARTER_MPG), ("rotation", df.mpg < REDIS_STARTER_MPG)):
            if m.sum() >= 20:
                out.append(f"  {lab:14s}{int(m.sum()):7d}{df.adj[m].mean():+9.2f}{r0[m].mean():+8.2f}")
        aff_ = df[df.key_out >= 1]
        if len(aff_) > 100:
            rho = float(aff_.adj.rank().corr((aff_.actual - aff_.proj0).rank()))
            out += ["", f"Correlation de rang entre ajustement prevu et ecart reel, equipes touchees : {rho:+.2f} "
                        "(0 = l'ajustement ne classe pas les beneficiaires ; plus c'est proche de +1, mieux il les classe)."]
    out += ["", "Test apparie : compare les deux projections joueur par joueur. Au-dessus de +2 : la redistribution fait "
            "nettement mieux ; en dessous de -2 : nettement moins bien ; entre les deux : difference non prouvee."]
    t_all, n_all = verdicts.get("tous les joueurs", (0.0, 0))
    t_aff, n_aff = verdicts.get("equipes avec au moins 1 absent cle", (0.0, 0))
    off = len(df) >= 500 and 'coef' in dir() and (abs(coef[1] - 1) > 2 * se3[1] or abs(coef[2] - 1) > 2 * se3[2])
    if n_aff < 100:
        out.append(f"Lecture : seulement {n_aff} performances d'equipes touchees par une absence : trop peu pour conclure. Augmente --days.")
    elif t_all > 2:
        out.append("Lecture : la redistribution ameliore nettement les projections. Garde-la activee.")
    elif t_all < -2:
        out.append("Lecture : la redistribution degrade les projections. Desactive-la (report --no-redis) ou applique le calibrage propose.")
    elif off:
        out.append("Lecture : les ajustements sont mal etalonnes (un des deux facteurs est loin de 1,00). Applique les valeurs proposees ci-dessus "
                   "et relance le backtest pour confirmer.")
    else:
        out.append("Lecture : les reglages sont justes mais l'effet individuel est trop faible pour etre demontre sur cet echantillon. " + (
            "Il aide sur les equipes touchees." if t_aff > 2 else "Il n'aide pas de facon prouvee sur les equipes touchees : seule la correction du niveau moyen des equipes saines est utile."))
    out += robustness_report(df, exclude_exo=getattr(a, "exo", False))
    txt = "\n".join(out)
    print("\n" + txt)
    DATA.mkdir(parents=True, exist_ok=True)
    (DATA / "backtest.txt").write_text(txt, encoding="utf-8")


def cmd_bilan(a):
    """Bilan EN CONDITIONS REELLES : les projections que l'outil a annoncees (sauvegardees avant chaque match, avec les statuts
    de blessure du moment) face aux scores obtenus. Aucune fuite d'information possible."""
    snaps = sorted((DATA / "snapshots").glob("*.json"))
    logs = load_logs()
    if not snaps or logs.empty:
        sys.exit("Aucune projection sauvegardee pour l'instant : lance 'report' chaque jour, le bilan se remplit tout seul.")
    logs = add_ttfl(logs.copy())
    team_idx = dict(zip(load_players().PLAYER_ID, load_players().TEAM))
    today = pd.Timestamp(today_et())
    rows = []
    for f in snaps:
        iso = f.stem
        if pd.Timestamp(iso) >= today or (a.days and (today - pd.Timestamp(iso)).days > a.days):
            continue
        day = logs[logs.GAME_DATE == iso]
        if day.empty:
            continue
        got, tm_played = dict(zip(day.PLAYER_ID, day.ttfl)), dict(zip(day.PLAYER_ID, day.TEAM_ABBREVIATION))
        teams = set(day.TEAM_ABBREVIATION)
        for pid_s, v in json.loads(f.read_text())["players"].items():
            pid = int(pid_s)
            tm = tm_played.get(pid) or team_idx.get(pid)
            if tm not in teams:
                continue                    # equipe sans match ce jour-la
            rows.append(dict(day=iso, pid=pid, team=tm, proj=v[0], base=v[1], best=v[5], status=v[6] or "aucun statut",
                             actual=got.get(pid)))
    if not rows:
        sys.exit("Aucun jour sauvegarde n'a encore de resultats. Reviens apres les premiers matchs.")
    df = pd.DataFrame(rows)
    out = [f"Bilan en conditions reelles : {df.day.nunique()} soirees ({df.day.min()} a {df.day.max()}), {len(df)} projections annoncees.", ""]
    out += ["1) Presence reelle selon le statut annonce (de quoi verifier tes taux : Doubtful = Out, Questionable = 50 %, Probable = joue) :",
            f"  {'statut annonce':20s}{'n':>7s}{'ont joue':>10s}"]
    for st, g in sorted(df.groupby("status"), key=lambda kv: -len(kv[1])):
        out.append(f"  {st:20s}{len(g):7d}{100 * g.actual.notna().mean():9.0f} %")
    ok = df[df.actual.notna() & ~df.status.isin(["OUT", "DOUBTFUL"])].copy()
    rm = lambda e: float(np.sqrt(np.mean(e ** 2)))
    out += ["", f"2) Precision des projections annoncees, joueurs qui ont joue ({len(ok)}) :",
            f"  projection complete : RMSE {rm(ok.actual - ok.proj):.2f}, biais {np.mean(ok.actual - ok.proj):+.2f}",
            f"  base seule (sans domicile/repos/poste/absences) : RMSE {rm(ok.actual - ok.base):.2f}, biais {np.mean(ok.actual - ok.base):+.2f}"]
    per = []
    elig = df[~df.status.isin(["OUT", "DOUBTFUL", "QUESTIONABLE", "DTD"])]
    for day, g in elig.groupby("day"):
        o = g.sort_values("proj", ascending=False)
        if len(o) < 8:
            continue
        pl_ = o[o.actual.notna()]
        per.append(dict(top1=o.actual.fillna(0).iloc[0], top1_joue=pl_.actual.iloc[0] if len(pl_) else np.nan,
                        top5=o.actual.fillna(0).iloc[:5].mean(), proj1=o.proj.iloc[0], dnp1=int(pd.isna(o.actual.iloc[0])),
                        hasard=g.actual.dropna().mean()))
    if per:
        P = pd.DataFrame(per)
        out += ["", f"3) Si tu avais joue chaque soir le n°1 de la liste (hors joueurs annonces Out, Doubtful, Questionable ou Day-to-day) : {len(P)} soirees",
                f"  score reel moyen du n°1, un DNP comptant 0 : {P.top1.mean():.1f}   (top 5 : {P.top5.mean():.1f}, projection moyenne du n°1 : {P.proj1.mean():.1f})",
                f"  nombre de fois ou le n°1 n'a pas joue : {int(P.dnp1.sum())} sur {len(P)}",
                f"  moyenne des joueurs pris au hasard : {P.hasard.mean():.1f}   |   ecart-type d'un score de n°1 : {P.top1.std():.1f} (erreur-type {P.top1.std() / np.sqrt(len(P)):.1f})"]
    # best pick : proba donnee au vrai meilleur de l'equipe
    bp = []
    for (day, team), g in df[df.actual.notna()].groupby(["day", "team"]):
        w = g.loc[g.actual.idxmax()]
        if len(g) >= 3:
            bp.append(dict(p=max(w.best / 100, 1e-3), top=int(g.loc[g.best.idxmax(), "pid"] == w.pid), k=len(g)))
    if bp:
        B = pd.DataFrame(bp)
        out += ["", f"4) Best pick sur {len(B)} equipes-soirees : perte logarithmique {-np.log(B.p).mean():.3f} "
                    f"(au hasard : {np.log(B.k).mean():.3f}), le favori gagne {100 * B.top.mean():.0f} % du temps."]
    out += ["", "Plus il y a de soirees, plus ces chiffres sont fiables : en dessous de 20 soirees, ils sont indicatifs."]
    txt = "\n".join(out)
    print(txt)
    (DATA / "bilan.txt").write_text(txt, encoding="utf-8")


def _bayes_weights(nc: float, npr: float, tau2: float, rho: float, sig2: float) -> tuple[float, float]:
    """Poids optimaux (saison en cours, saison precedente) pour estimer l'ecart defensif reel d'une case a partir des deux ecarts observes."""
    sc, sp = sig2 / max(nc, 1e-9), sig2 / max(npr, 1e-9)
    a, b = np.linalg.solve([[tau2 + sc, rho * tau2], [rho * tau2, tau2 + sp]], [tau2, rho * tau2])
    return float(a), float(b)


def robust_opp_settings(r: dict) -> tuple[float, float]:
    """(poids de la saison precedente, lissage K) qui minimisent la PIRE perte parmi toutes les persistances plausibles (30 a 95 %), avec le bruit
    et l'ecart reel mesures. A utiliser quand la persistance est trop incertaine pour etre retenue."""
    sig2, tau2 = r["sigma2"], r["tau2"]
    rhos, games = (0.3, 0.5, 0.7, 0.9, 0.95), (9, 40)
    cases = [(r["n_cur_rate"].get(p_, 3.0) * g, n_p) for p_, n_p in r["n_prev"].items() for g in games]
    ks = []
    for rho in rhos:
        for nc, n_p in cases:
            w = rho * sig2 / (sig2 + (1 - rho ** 2) * n_p * tau2)
            a, b = _bayes_weights(nc, n_p, tau2, rho, sig2)
            ks.append((nc + w * n_p) * (1 / max(a + b, 1e-6) - 1))
    K = float(np.median(ks))

    def loss(w, rho, nc, n_p):
        a, b = _bayes_weights(nc, n_p, tau2, rho, sig2)
        sc, sp = sig2 / nc, sig2 / n_p
        wm = w * n_p; n_e = nc + wm; sh = n_e / (n_e + K); x, y = sh * nc / n_e, sh * wm / n_e
        f = lambda aa, bb: tau2 - 2 * aa * tau2 - 2 * bb * rho * tau2 + aa * aa * (tau2 + sc) + bb * bb * (tau2 + sp) + 2 * aa * bb * rho * tau2   # noqa: E731
        return f(x, y) - f(a, b)
    best = min(np.arange(0.05, 0.85, 0.05), key=lambda w: max(np.mean([loss(w, rho, nc, n_p) for nc, n_p in cases]) for rho in rhos))
    return float(best), K


def opp_reliability(rot: pd.DataFrame, cur: str, prev: str, prev2: str | None = None, n_splits: int = 40, seed: int = 7, continuity: dict | None = None) -> dict:
    """Mesure, sur les box scores, combien « poste contre equipe » est fiable et combien il se conserve d'une saison a l'autre.
    rot : performances de MIN_ROTATION minutes et plus, avec opp, pos, ttfl, SEASON_YEAR, GAME_ID."""
    rng = np.random.default_rng(seed)

    def cells(rows, col="ttfl"):
        rows = rows.dropna(subset=[col])
        g = rows.groupby(["opp", "pos"])[col].agg(["mean", "size", "var"])
        g["delta"] = g["mean"] - rows.groupby("pos")[col].mean().reindex(g.index.get_level_values("pos")).to_numpy()
        return g

    def noise(g):                      # variance d'un score individuel a l'interieur d'une case
        return float(((g["size"] - 1) * g["var"]).sum() / max(1, (g["size"] - 1).sum()))

    def tau2_of(g, s2):                # variance REELLE entre equipes = variance observee des ecarts - bruit d'echantillonnage
        ok = g[g["size"] >= 10]
        return float(max(ok.delta.var(ddof=1) - (s2 / ok["size"]).mean(), 0.0)) if len(ok) > 8 else float("nan")

    def split_half(rows, col="ttfl"):
        gids, rs = rows.GAME_ID.unique(), []
        for _ in range(n_splits):
            half = rows.GAME_ID.map(pd.Series(rng.integers(0, 2, len(gids)), index=gids))
            j = cells(rows[half == 0], col).delta.to_frame("a").join(cells(rows[half == 1], col).delta.rename("b"), how="inner")
            if len(j) > 10:
                rs.append(j.a.corr(j.b))
        r = float(np.nanmean(rs)) if rs else float("nan")
        return 2 * r / (1 + r) if r > -0.99 else float("nan")

    def link(ra, rb, ta, tb, teams=None, col="ttfl"):          # correlation entre les ecarts de deux saisons, puis persistance corrigee du bruit
        ga, gb = cells(ra, col), cells(rb, col)
        j = ga.delta.to_frame("a").join(gb.delta.rename("b"), how="inner").join(gb["size"].rename("nb"), how="inner")
        j = j[j.nb >= 5]
        if teams is not None:
            j = j[j.index.get_level_values("opp").isin(teams)]
        if len(j) < 12:
            return None
        r, N = float(j.a.corr(j.b)), len(j)
        n_a, n_b = float(ga["size"].median()), float(j.nb.median())
        s2 = (noise(ga) + noise(gb)) / 2
        t2 = np.nanmean([ta, tb])
        rel_a, rel_b = t2 / (t2 + s2 / n_a), t2 / (t2 + s2 / n_b)
        scale = float(np.sqrt(rel_a * rel_b))
        z = np.arctanh(np.clip(r, -0.99, 0.99))
        lo, hi = np.tanh(z - 1.96 / np.sqrt(max(N - 3, 1))), np.tanh(z + 1.96 / np.sqrt(max(N - 3, 1)))
        return dict(r=r, N=N, rho=float(np.clip(r / scale, 0, 1)), lo=float(np.clip(lo / scale, 0, 1)), hi=float(np.clip(hi / scale, 0, 1)), max_r=scale)

    R = {s_: rot[rot.SEASON_YEAR == s_] for s_ in (prev2, prev, cur) if s_}
    out = {"games": R[cur].groupby("opp").GAME_ID.nunique().to_dict(), "seasons": list(R)}
    g_prev = cells(R[prev]); s2 = noise(g_prev); t2 = tau2_of(g_prev, s2)
    out.update(sigma2=s2, tau2=t2, split_R=split_half(R[prev]),
               n_prev={p_: float(g_prev["size"].xs(p_, level="pos").median()) for p_ in ("G", "F", "C") if p_ in g_prev.index.get_level_values("pos")})
    # meme mesure, mais en comparant chaque performance au niveau HABITUEL du joueur (ce que fait le modele avec OPP_ADJUST_PLAYERS)
    rp = R[prev].assign(resid=add_residuals(R[prev], prev))
    g_adj = cells(rp, "resid"); s2a = noise(g_adj); t2a = tau2_of(g_adj, s2a)
    out["adj"] = dict(sigma2=s2a, tau2=t2a, split_R=split_half(rp, "resid"), n=int(g_adj["size"].sum()))
    out["opps"] = R[cur].groupby("opp").TEAM_ABBREVIATION.nunique().to_dict() if "TEAM_ABBREVIATION" in R[cur] else {}
    g_cur = cells(R[cur]); ngm = max(1.0, float(np.median(list(out["games"].values()))))
    out["n_cur_rate"] = {p_: float(g_cur["size"].xs(p_, level="pos").median()) / ngm for p_ in out["n_prev"] if p_ in g_cur.index.get_level_values("pos")}
    out["to_current"] = link(R[prev], R[cur], t2, t2)
    # meme question sur la mesure CORRIGEE (le niveau des joueurs rencontres est retire : ce qui persiste est alors la defense, pas le calendrier)
    rb = rot[rot.SEASON_YEAR.isin([prev, cur])].copy()
    rb["resid"] = add_residuals(rb, cur)
    Rb = {prev: rb[rb.SEASON_YEAR == prev], cur: rb[rb.SEASON_YEAR == cur]}
    out["to_current_adj"] = link(Rb[prev], Rb[cur], t2a, t2a, col="resid") if t2a == t2a and t2a > 0 else None
    if continuity:                     # la defense de l'an dernier informe-t-elle surtout les equipes dont l'effectif a peu change ?
        med = float(np.median(list(continuity.values())))
        stable = [k for k, v in continuity.items() if v >= med]
        remod = [k for k, v in continuity.items() if v < med]
        out["cont"] = dict(values=continuity, median=med, n_stable=len(stable), n_changed=len(remod),
                           stable=link(R[prev], R[cur], t2, t2, stable), changed=link(R[prev], R[cur], t2, t2, remod),
                           stable_adj=link(Rb[prev], Rb[cur], t2a, t2a, stable, "resid") if out["to_current_adj"] else None,
                           changed_adj=link(Rb[prev], Rb[cur], t2a, t2a, remod, "resid") if out["to_current_adj"] else None)
    if prev2 and len(R.get(prev2, [])):
        g2 = cells(R[prev2]); out["to_prev"] = link(R[prev2], R[prev], tau2_of(g2, noise(g2)), t2)
    return out


def cmd_fiabilite(a):
    """Quelle confiance accorder a « poste contre equipe », et quel poids donner a la saison precedente ? (aucun backtest, quelques secondes)"""
    raw = load_logs()
    if raw.empty:
        sys.exit("Pas de donnees. Lance d'abord :  python ttfl.py update")
    cur = season_of(today_et())
    prev = prev_season(cur)
    prev2 = prev_season(prev) if (raw.SEASON_YEAR == prev_season(prev)).any() else None
    df = prep_logs(raw, pd.Timestamp("2100-01-01"), [cur, prev] + ([prev2] if prev2 else []))
    pl = load_players()
    df["pos"] = df.PLAYER_ID.map(dict(zip(pl.PLAYER_ID, pl.POS))).fillna("F")
    rot = df[df.MIN >= MIN_ROTATION]
    if (rot.SEASON_YEAR == cur).sum() < 200 or (rot.SEASON_YEAR == prev).sum() < 2000:
        sys.exit("Pas assez de matchs pour mesurer (il faut la saison precedente complete et quelques matchs de la saison en cours).")
    cont = None
    try:      # recouvrement des minutes entre l'equipe de la saison precedente et celle de cette saison (departs ET arrivees) : somme, joueur par joueur, du plus petit des deux poids
        pv_ = df[df.SEASON_YEAR == prev].groupby(["TEAM_ABBREVIATION", "PLAYER_ID"]).MIN.sum()
        cu_ = df[df.SEASON_YEAR == cur].groupby(["TEAM_ABBREVIATION", "PLAYER_ID"]).MIN.sum()
        sp_ = pv_ / pv_.groupby(level=0).transform("sum")
        sc_ = cu_ / cu_.groupby(level=0).transform("sum")
        cont = pd.concat([sp_.rename("p"), sc_.rename("c")], axis=1).fillna(0.0).min(axis=1).groupby(level=0).sum().to_dict()
    except Exception:
        cont = None
    r = opp_reliability(rot, cur, prev, prev2, continuity=cont)
    gm = sorted(r["games"].values())
    cr_ = df[df.SEASON_YEAR == cur]
    seuils = []
    for th_ in sorted({MIN_ROTATION, 20, 18, 15}, reverse=True):
        c_ = cr_[cr_.MIN >= th_].groupby(["opp", "pos"]).size().groupby(level="pos").median()
        seuils.append(f"{th_} min{' (en vigueur)' if th_ == MIN_ROTATION else ''} : " + ", ".join(f"{p_} ~{c_.get(p_, 0):.0f}" for p_ in ("G", "F", "C")))
    L = [f"FIABILITE DE « POSTE CONTRE EQUIPE » (saison {cur}, avec {prev} comme saison precedente)", "",
         f"Matchs joues par equipe en {cur} : de {gm[0]} a {gm[-1]} (mediane {int(np.median(gm))}).",
         f"Performances de {MIN_ROTATION} minutes et plus par case (equipe x poste), saison en cours : "
         + ", ".join(f"{p_} ~{r['n_cur_rate'][p_] * np.median(gm):.0f}" for p_ in r["n_cur_rate"]) + f" ; saison precedente : "
         + ", ".join(f"{p_} ~{v:.0f}" for p_, v in r["n_prev"].items()) + ".",
         "Performances par case selon le seuil de minutes (saison en cours) : " + " | ".join(seuils) + ".",
         f"Bruit d'un score individuel (ecart-type) : {np.sqrt(r['sigma2']):.1f} points.",
         f"MESURE BRUTE (score concede) sur {prev} : ecart REEL entre equipes {np.sqrt(r['tau2']):.2f} point"
         + (f" ; fiabilite d'une saison complete (deux moities de saison) : {100 * r['split_R']:.0f} %" if not np.isnan(r["split_R"]) else "")
         + f" ; lissage optimal K = σ²/τ² = {r['sigma2'] / max(r['tau2'], 1e-9):.0f}."]
    ad = r.get("adj")
    if ad and ad["tau2"] == ad["tau2"] and ad["tau2"] > 0:
        L.append(f"MESURE CORRIGEE (ce que l'equipe concede par rapport au niveau habituel des joueurs qui l'affrontent) : bruit d'un score {np.sqrt(ad['sigma2']):.1f} point "
                 f"(au lieu de {np.sqrt(r['sigma2']):.1f}), ecart reel {np.sqrt(ad['tau2']):.2f}, fiabilite d'une saison {100 * ad['split_R']:.0f} % (au lieu de {100 * r['split_R']:.0f} %), "
                 f"lissage optimal K = {ad['sigma2'] / ad['tau2']:.0f}.")
        L.append(f"   -> en vigueur : OPP_ADJUST_PLAYERS = {OPP_ADJUST_PLAYERS}, K_OPP = {_k_eff():g}" + (f" ; valeur mesuree a retenir : K_OPP = {ad['sigma2'] / ad['tau2']:.0f}" if OPP_ADJUST_PLAYERS else ""))
    if r["tau2"] < 0.25:
        L += ["", f"Dans ces donnees, les differences entre equipes ne se distinguent pas du bruit (ecart observe entre cases ~ bruit attendu). Ce n'est pas la preuve qu'elles n'existent pas : "
                  f"avec ~{min(r['n_prev'].values()):.0f} performances par case, on ne peut pas distinguer des ecarts de moins de 1 a 2 points. Verifie que la saison precedente est complete (82 matchs par equipe), "
                  "et ne change rien tant que la mesure n'est pas nette."]
        text = "\n".join(L); print(text); (DATA / "fiabilite.txt").write_text(text, encoding="utf-8"); return
    def show(lab, k):
        v = r.get(k)
        if v:
            L.append(f"{lab} : correlation observee {v['r']:+.2f} sur {v['N']} cases, soit une persistance d'environ {100 * v['rho']:.0f} % "
                     f"(intervalle {100 * v['lo']:.0f} a {100 * v['hi']:.0f} %).")
    op = r.get("opps") or {}
    if op:
        L.append(f"Adversaires DISTINCTS deja rencontres en {cur} : de {min(op.values())} a {max(op.values())} par equipe (matchs joues : de {gm[0]} a {gm[-1]}).")
    L.append("")
    show(f"Persistance de la defense {prev} -> {cur} (matchs deja joues)", "to_current")
    show(f"Persistance de la defense {prev2} -> {prev} (deux saisons completes)", "to_prev")
    show(f"Meme chose sur la mesure CORRIGEE du niveau des joueurs ({prev} -> {cur})", "to_current_adj")
    c = r.get("cont")
    if c:
        vals = sorted(c["values"].items(), key=lambda kv: kv[1])
        L.append(f"CONTINUITE D'EFFECTIF (recouvrement des minutes entre l'equipe de {prev} et celle de {cur}, departs ET arrivees) : de {100 * vals[0][1]:.0f} % ({vals[0][0]}) "
                 f"a {100 * vals[-1][1]:.0f} % ({vals[-1][0]}), mediane {100 * c['median']:.0f} %.")
        L.append("   classement complet, du plus remanie au plus stable : " + ", ".join(f"{k} {100 * v:.0f}" for k, v in vals) + "  (en %)")
        for lab, key in (("equipes STABLES", "stable"), ("equipes REMANIEES", "changed")):
            v, va = c.get(key), c.get(key + "_adj")
            if v:
                L.append(f"   {lab:18s}: correlation {v['r']:+.2f} sur {v['N']} cases (persistance {100 * v['rho']:.0f} %, intervalle {100 * v['lo']:.0f} a {100 * v['hi']:.0f} %)"
                         + (f" ; mesure corrigee : {va['r']:+.2f} sur {va['N']} cases" if va else ""))
        sv, cv = (c.get("stable_adj"), c.get("changed_adj")) if c.get("stable_adj") and c.get("changed_adj") else (c.get("stable"), c.get("changed"))
        if sv and cv:                  # test de l'ecart entre deux correlations (transformation de Fisher)
            z = (np.arctanh(np.clip(sv["r"], -0.99, 0.99)) - np.arctanh(np.clip(cv["r"], -0.99, 0.99))) / np.sqrt(1 / max(sv["N"] - 3, 1) + 1 / max(cv["N"] - 3, 1))
            kind = "corrigee" if c.get("stable_adj") and c.get("changed_adj") else "brute"
            base_ = f"(ecart de correlation {sv['r'] - cv['r']:+.2f}, z = {z:+.1f}, mesure {kind})"
            if z >= 1.96:
                msg = f"la defense de l'an dernier informe surtout les equipes STABLES, ecart SIGNIFICATIF {base_} : ponderer la saison passee par la continuite d'effectif serait justifie."
            elif z >= 1.28:
                msg = f"INDICATION (non significative) que la defense de l'an dernier informe plus les equipes stables {base_}."
            elif z <= -1.96:
                msg = f"les equipes remaniees sont significativement PLUS liees a leur passe que les stables, contre l'hypothese {base_}."
            else:
                msg = f"pas de difference nette entre equipes stables et remaniees {base_} : trop peu de matchs pour trancher, ou la defense persiste partout."
            L.append("   -> " + msg)
    rho = (r.get("to_prev") or r.get("to_current") or {}).get("rho", 0.7)
    src = "saisons completes" if r.get("to_prev") else f"matchs de {cur}"
    ad = r.get("adj")
    use_adj = OPP_ADJUST_PLAYERS and ad and ad["tau2"] == ad["tau2"] and ad["tau2"] > 0
    s2, t2 = (ad["sigma2"], ad["tau2"]) if use_adj else (r["sigma2"], r["tau2"])            # mesure effectivement utilisee par le modele
    if OPP_PRIOR_WEIGHT == 0:
        L += [f"   (information seulement : la saison precedente n'est PAS utilisee pour la defense des equipes. 100 % = l'equipe defend comme l'an dernier ; 0 % = tout est nouveau.)", ""]
    else:
        L += [f"   (100 % = l'equipe defend comme l'an dernier ; 0 % = tout est nouveau. La valeur utilisee ci-dessous vient des {src}.)", "",
              f"Reglages optimaux deduits (persistance {100 * rho:.0f} %), a comparer aux reglages actuels :"]
        rows_ = []
        for p_, n_p in r["n_prev"].items():
            w = rho * s2 / (s2 + (1 - rho ** 2) * n_p * t2)
            nc = r["n_cur_rate"].get(p_, 3.0) * 30
            a_, b_ = _bayes_weights(nc, n_p, t2, rho, s2)
            k = (nc + w * n_p) * (1 / max(a_ + b_, 1e-6) - 1)
            rows_.append((p_, w, k))
            L.append(f"   poste {p_} : poids d'un match de {prev} = {w:.2f} ; lissage K = {k:.0f}  (avec un seul poids pour tout, la valeur serait σ²/τ² = {s2 / t2:.0f})")
        wm, km = float(np.median([x[1] for x in rows_])), float(np.median([x[2] for x in rows_]))
        ci = r.get("to_prev") or r.get("to_current") or {}
        if ci and ci["hi"] - ci["lo"] > 0.40:
            wr, kr = robust_opp_settings(dict(r, sigma2=s2, tau2=t2))
            L += [f"   ATTENTION : l'intervalle de persistance ({100 * ci['lo']:.0f} a {100 * ci['hi']:.0f} %) est trop large pour s'y fier : n'utilise pas les poids ci-dessus.",
                  f"   Le lissage, lui, est bien mesure (il vient de l'ecart reel et du bruit, pas de la persistance).",
                  f"   -> retenir : OPP_PRIOR_WEIGHT = {wr:.2f}, K_OPP = {kr:.0f}, OPP_SHRINK_EFFECTIVE = True   (reglage le plus sur quelle que soit la persistance reelle)"]
        else:
            L += [f"   -> retenir environ : OPP_PRIOR_WEIGHT = {wm:.2f}, K_OPP = {km:.0f}, OPP_SHRINK_EFFECTIVE = True"]
        L += [f"   actuel : OPP_PRIOR_WEIGHT = {OPP_PRIOR_WEIGHT:g}, K_OPP = {_k_eff():g}, OPP_SHRINK_EFFECTIVE = {OPP_SHRINK_EFFECTIVE}", ""]
    L.append(f"A partir de combien de matchs la saison en cours SEULE devient-elle fiable ? (mesure {'corrigee' if use_adj else 'brute'} ; part du vrai ecart retrouvee)")
    for p_ in r["n_prev"]:
        rate = r["n_cur_rate"].get(p_, 3.0)
        k1 = s2 / t2
        L.append(f"   poste {p_} : 50 % a ~{k1 / rate:.0f} matchs, 70 % a ~{2.33 * k1 / rate:.0f} matchs, 80 % a ~{4 * k1 / rate:.0f} matchs ({rate:.1f} performances par match)")
    if OPP_PRIOR_WEIGHT == 0:
        L += ["", f"REGLAGE A RETENIR (saison precedente non utilisee, mesure {'corrigee du niveau des joueurs' if use_adj else 'brute'}) : K_OPP = σ²/τ² = {s2 / t2:.0f}"
                  f"   (actuel : {_k_eff():g}" + (" ; c'est tres proche, ne change rien)" if abs(s2 / t2 - _k_eff()) < 0.30 * _k_eff() else " ; ecart notable : dis-moi et je l'ajuste)")]
    text = "\n".join(L)
    print(text)
    (DATA / "fiabilite.txt").write_text(text, encoding="utf-8")


def write_pos_review(stats: list[dict]) -> None:
    """data/postes_hybrides.txt : les joueurs de la saison dont le poste NBA est hybride (F-G, G-F, C-F, F-C...). La regle « premiere lettre » les range
    d'un seul cote, c'est la que les erreurs de poste sont les plus probables. Classes par score TTFL moyen (les joueurs notoires d'abord)."""
    hyb = [r for r in stats if "-" in (r.get("pos_raw") or "")]
    if not any(r.get("pos_raw") for r in stats):
        return
    L = ["JOUEURS AU POSTE NBA HYBRIDE (classes par score TTFL moyen 2026-27). Poste retenu = premiere lettre du poste NBA, sauf correction manuelle (*).",
         "Pour corriger : data/postes_override.csv  (colonnes name,pos ; pos = G, F ou C), ou envoie la liste a l'assistant.", ""]
    for r in sorted(hyb, key=lambda r: -(r["season"] or 0)):
        L.append(f"{r['name']:28s} {r['team'] or '--':4s}  NBA {r['pos_raw']:4s} -> retenu {r['pos']}{'*' if r.get('pos_src') == 'manuel' else ' '}   {r['season']:5.1f} TTFL en {r['n']} matchs")
    L += ["", f"{len(hyb)} joueurs hybrides sur {len(stats)}."]
    (DATA / "postes_hybrides.txt").write_text("\n".join(L), encoding="utf-8")


def parse_espn_odds(lst):
    """Premiere ligne de cotes exploitable d'une liste ESPN (tableau des scores : competitions[0].odds ; resume : pickcenter) -> dict ou None."""
    def num(v):
        try:
            return float(v)
        except (TypeError, ValueError):
            return None
    for o in lst or []:
        if not isinstance(o, dict):
            continue
        tot, spr, det = num(o.get("overUnder")), num(o.get("spread")), str(o.get("details") or "")
        if tot is None and spr is None and not det:
            continue
        prov = o.get("provider")
        return dict(spread=spr, total=tot, details=det, provider=(prov.get("name") if isinstance(prov, dict) else prov) or "")
    return None


# --------------------------------------------------------------------------
# Cotes (spread et over/under, ESPN) et mesure de leur effet
# --------------------------------------------------------------------------
ODDS_COLS = ["date", "event", "home", "away", "home_spread", "total", "provider", "details"]


def parse_home_spread(details, spread, home, away):
    """Spread de l'equipe a domicile (negatif = domicile favori), lu dans « NY -8.5 » ; a defaut, le champ spread d'ESPN (deja cote domicile)."""
    det = str(details or "").strip().upper()
    if det in ("EVEN", "PK", "PICK", "PICK'EM", "PICKEM"):
        return 0.0
    m = re.match(r"^([A-Z]{2,4})\s+([-+]?\d+(?:\.\d+)?)$", det)
    if m:
        team, x = ESPN_FIX.get(m.group(1), m.group(1)), abs(float(m.group(2)))
        if team == home:
            return -x
        if team == away:
            return x
    return spread


def espn_events(day) -> list[dict]:
    """Matchs d'un jour (date de New York) au tableau des scores ESPN, avec leurs cotes s'il les donne (matchs a venir)."""
    import requests
    r = requests.get(ESPN_SB_URL, params={"dates": day.strftime("%Y%m%d")}, headers=UA, timeout=20)
    r.raise_for_status()
    out = []
    for ev in r.json().get("events", []):
        if (ev.get("season") or {}).get("type") not in (None, 2, 3, 5):
            continue
        comp = (ev.get("competitions") or [{}])[0]
        t = {c.get("homeAway"): ESPN_FIX.get(c["team"]["abbreviation"], c["team"]["abbreviation"]) for c in comp.get("competitors", [])}
        if "home" not in t or "away" not in t:
            continue
        out.append(dict(event=str(ev.get("id")), home=t["home"], away=t["away"], odds=parse_espn_odds(comp.get("odds")),
                        done=bool(((ev.get("status") or {}).get("type") or {}).get("completed"))))
    return out


def summary_odds(event_id):
    import requests
    r = requests.get(ESPN_SUM_URL, params={"event": event_id}, headers=UA, timeout=20)
    r.raise_for_status()
    j = r.json()
    return parse_espn_odds(j.get("pickcenter")) or parse_espn_odds(j.get("odds"))


def load_odds() -> pd.DataFrame:
    f = DATA / "odds.csv"
    return pd.read_csv(f, dtype={"event": str}) if f.exists() else pd.DataFrame(columns=ODDS_COLS)


def fetch_odds(days, verbose=True) -> int:
    """Complete data/odds.csv pour ces jours : un match deja present n'est plus redemande (sauf ceux du jour, dont la cote bouge).
    Enregistre apres chaque journee : un CTRL+C ne perd rien, la commande reprendra ou elle s'est arretee."""
    today, f, n_new = today_et(), DATA / "odds.csv", 0
    old = load_odds()
    for i, d in enumerate(sorted(days), 1):
        have = set(old.loc[old.date != d.isoformat(), "event"].astype(str)) if d >= today else set(old.event.astype(str))
        try:
            evs = espn_events(d)
        except Exception as e:  # noqa: BLE001
            if verbose:
                print(f"  {i}/{len(days)} {d:%d/%m/%Y} : erreur ({type(e).__name__}), on passe")
            continue
        rows = []
        for e in evs:
            if e["event"] in have:
                continue
            o = e["odds"]
            if o is None and e["done"]:
                try:
                    o = summary_odds(e["event"])
                except Exception:  # noqa: BLE001
                    o = None
                time.sleep(0.15)
            rows.append(dict(date=d.isoformat(), event=e["event"], home=e["home"], away=e["away"],
                             home_spread=parse_home_spread(o["details"], o["spread"], e["home"], e["away"]) if o else None,
                             total=o["total"] if o else None, provider=o["provider"] if o else "", details=o["details"] if o else ""))
        if rows:
            new = pd.DataFrame(rows, columns=ODDS_COLS)
            old = pd.concat([old[~old.event.astype(str).isin(new.event)], new], ignore_index=True)
            old.to_csv(f, index=False)
            n_new += int(new.total.notna().sum())
        if verbose:
            print(f"  {i}/{len(days)} {d:%d/%m/%Y} : {len(evs)} matchs, {sum(1 for r_ in rows if r_['total'] is not None)} nouvelles cotes")
    return n_new


def team_lines(odds: pd.DataFrame) -> dict:
    """{(date, equipe): (spread de l'equipe, total)} : spread negatif = equipe favorite."""
    out = {}
    for r in odds.dropna(subset=["home_spread", "total"]).itertuples():
        out[(r.date, r.home)] = (float(r.home_spread), float(r.total))
        out[(r.date, r.away)] = (-float(r.home_spread), float(r.total))
    return out


def ols_cluster(y, X, groups):
    """Moindres carres avec erreurs-types robustes par groupe (les joueurs d'un meme match ne sont pas independants)."""
    XtX_inv = np.linalg.pinv(X.T @ X)
    b = XtX_inv @ X.T @ y
    e = y - X @ b
    meat = np.zeros((X.shape[1], X.shape[1]))
    for g in np.unique(groups):
        m = groups == g
        s_ = X[m].T @ e[m]
        meat += np.outer(s_, s_)
    G = len(np.unique(groups))
    V = XtX_inv @ meat @ XtX_inv * (G / max(G - 1, 1))
    return b, np.sqrt(np.diag(V))


def _role_of(mins):
    return next(lab for th, lab in ODDS_ROLES if mins >= th)


def odds_effect_table(d: pd.DataFrame, ycols: list[str], label: str) -> list[str]:
    """Tableaux par role : ecart moyen (± erreur-type par match) selon le spread, l'over/under, et les deux scenarios ; pentes par point de cote."""
    se = lambda x: float(x.std(ddof=1) / np.sqrt(len(x))) if len(x) > 1 else float("nan")
    cell = lambda x: f"{x.mean():+6.2f} ±{se(x):4.2f}" if len(x) >= 30 else f"{'(trop peu)':>13s}"
    out = []
    for _, role in ODDS_ROLES:
        g = d[d.role == role]
        if len(g) < 200:
            continue
        out += ["", f"  {role.upper()} : {len(g)} performances, {g.game.nunique()} matchs",
                f"    {'ecart de spread':18s}{'n':>7s}" + "".join(f"{c:>16s}" for c in ycols)]
        for lo, hi, lab in ODDS_SPREAD_BINS:
            x = g[(g.aspread >= lo) & (g.aspread < hi)]
            out.append(f"    {lab:18s}{len(x):7d}" + "".join(f"{cell(x[c]):>16s}" for c in ycols))
        out.append(f"    {'over/under':18s}{'n':>7s}" + "".join(f"{c:>16s}" for c in ycols))
        for lo, hi, lab in ODDS_TOTAL_BINS:
            x = g[(g.total >= lo) & (g.total < hi)]
            out.append(f"    {lab:18s}{len(x):7d}" + "".join(f"{cell(x[c]):>16s}" for c in ycols))
        for lab, m in (("serre et prolifique (spread <= 4, O/U >= 232)", (g.aspread <= 4) & (g.total >= 232)),
                       ("blowout et peu de points (spread >= 9, O/U <= 222)", (g.aspread >= 9) & (g.total <= 222)),
                       ("  dont joueurs du favori", (g.aspread >= 9) & (g.total <= 222) & (g.spread < 0)),
                       ("  dont joueurs de l'outsider", (g.aspread >= 9) & (g.total <= 222) & (g.spread > 0))):
            x = g[m]
            out.append(f"    {lab:52s}{len(x):6d}" + "".join(f"{cell(x[c]):>16s}" for c in ycols))
        X = np.column_stack([np.ones(len(g)), g.aspread - g.aspread.mean(), (g.total - g.total.mean()) / 10])
        for c in ycols:
            b, s_ = ols_cluster(g[c].to_numpy(float), X, g.game.to_numpy())
            out.append(f"    pente {c:10s}: {b[1]:+.3f} ±{s_[1]:.3f} par point de spread (test {b[1] / s_[1]:+.1f}) ; "
                       f"{b[2]:+.2f} ±{s_[2]:.2f} par tranche de 10 points d'over/under (test {b[2] / s_[2]:+.1f})")
    return out


def odds_logs_report(df: pd.DataFrame, odds: pd.DataFrame) -> list[str]:
    """MESURE 1 (box scores seuls, rapide) : minutes et score TTFL de chaque match compares a la moyenne du joueur sur sa saison (sans ce match)."""
    lines = team_lines(odds)
    d = df.assign(key=list(zip(df.date.dt.strftime("%Y-%m-%d"), df.TEAM_ABBREVIATION)))
    d = d[d.key.isin(lines.keys())].copy()
    if d.empty:
        return ["  Aucune performance reliee a des cotes : lance d'abord  python ttfl.py cotes"]
    full = df.groupby(["PLAYER_ID", "SEASON_YEAR"]).agg(sm=("MIN", "sum"), st=("ttfl", "sum"), n=("MIN", "size"))
    d = d.join(full, on=["PLAYER_ID", "SEASON_YEAR"])
    d = d[d.n >= 10].copy()
    d["norm_min"] = (d.sm - d.MIN) / (d.n - 1)
    d["norm_ttfl"] = (d.st - d.ttfl) / (d.n - 1)
    d["dMIN"], d["dTTFL"] = d.MIN - d.norm_min, d.ttfl - d.norm_ttfl
    d["spread"] = [lines[k][0] for k in d.key]
    d["total"] = [lines[k][1] for k in d.key]
    d["aspread"], d["role"], d["game"] = d.spread.abs(), d.norm_min.map(_role_of), d.GAME_ID.astype(str)
    out = [f"MESURE 1 : minutes et score TTFL selon les cotes ({len(d)} performances de {d.game.nunique()} matchs, depuis le {ODDS_START[8:]}/{ODDS_START[5:7]}/{ODDS_START[:4]})",
           "  Ecart = ce match - moyenne du joueur sur sa saison (hors ce match), ± erreur-type. Role = minutes habituelles du joueur.",
           "  Attention : le favori affronte en general une equipe plus faible ; la mesure 2 (backtest, section 8) corrige cela via la projection."]
    return out + odds_effect_table(d, ["dMIN", "dTTFL"], "")


def odds_backtest_report(df: pd.DataFrame) -> list[str]:
    """Section 8 du backtest : l'ecart score reel - projection depend-il des cotes ? Et un ajustement ameliore-t-il la projection hors echantillon ?"""
    lines = team_lines(load_odds())
    if not lines or "team" not in df.columns:
        return ["", "8) COTES (spread, over/under) : pas de cotes enregistrees ; lance  python ttfl.py cotes  puis relance le backtest."]
    d = df.dropna(subset=["actual", "proj"]).copy()
    d["key"] = list(zip(d.day, d.team))
    d = d[d.key.isin(lines.keys())].copy()
    if len(d) < 1000:
        return ["", f"8) COTES : seulement {len(d)} performances du backtest reliees a des cotes (il en faut 1 000) : elargis le backtest ou lance  python ttfl.py cotes."]
    d["spread"] = [lines[k][0] for k in d.key]
    d["total"] = [lines[k][1] for k in d.key]
    d["aspread"], d["role"], d["game"] = d.spread.abs(), d.mpg.map(_role_of), d.game.astype(str)
    d["ecart"] = d.actual - d.proj
    out = ["", f"8) COTES ET PROJECTION : le score reel s'ecarte-t-il de la projection selon le spread et l'over/under ? ({len(d)} performances, {d.day.nunique()} soirees)",
           "  Ecart = score reel - projection du modele (qui tient deja compte de l'adversaire par poste). Role = minutes moyennes du joueur."]
    out += odds_effect_table(d, ["ecart"], "")
    # test hors echantillon : pentes apprises sur une soiree sur deux, appliquees a l'autre, et inversement
    days = sorted(d.day.unique())
    half = d.day.map({x: i % 2 for i, x in enumerate(days)})
    adj = np.zeros(len(d))
    for h in (0, 1):
        tr, te = (half != h).to_numpy(), (half == h).to_numpy()
        for _, role in ODDS_ROLES:
            mtr, mte = tr & (d.role == role).to_numpy(), te & (d.role == role).to_numpy()
            if mtr.sum() < 200 or not mte.any():
                continue
            g = d[mtr]
            ms, mt = g.aspread.mean(), g.total.mean()
            X = np.column_stack([np.ones(mtr.sum()), g.aspread - ms, (g.total - mt) / 10])
            b, _ = ols_cluster(g.ecart.to_numpy(float), X, g.game.to_numpy())
            t_ = d[mte]
            adj[mte] = b[1] * (t_.aspread - ms) + b[2] * (t_.total - mt) / 10
    e0, e1 = d.ecart.to_numpy(float), d.ecart.to_numpy(float) - adj
    gain = pd.Series(e0 ** 2 - e1 ** 2).groupby(d.day.to_numpy()).sum()
    t = float(gain.mean() / (gain.std(ddof=1) / np.sqrt(len(gain)))) if gain.std(ddof=1) > 0 else 0.0
    r0, r1 = float(np.sqrt(np.mean(e0 ** 2))), float(np.sqrt(np.mean(e1 ** 2)))
    ok = r1 < r0 and t > 2
    out += ["", f"  TEST HORS ECHANTILLON (pentes apprises sur une soiree sur deux, appliquees a l'autre) : RMSE {r0:.3f} sans les cotes, {r1:.3f} avec "
                f"({r1 - r0:+.3f}), test par soiree {t:+.1f}.",
            "  Verdict : " + ("les cotes AMELIORENT la projection : on peut les ajouter au modele." if ok else
                              "pas d'amelioration demontree : on ne les ajoute pas au modele (on peut toujours les afficher).")]
    return out


def cmd_cotes(a):
    """Telecharge les cotes ESPN de chaque match depuis ODDS_START (jours ayant des box scores, plus aujourd'hui), puis lance la mesure 1."""
    raw = load_logs()
    if raw.empty:
        print("Pas de box scores : lance d'abord  python ttfl.py update")
        return
    cur = season_of(today_et())
    df = prep_logs(raw, pd.Timestamp("2100-01-01"), [cur, prev_season(cur)])
    if not getattr(a, "sans_telechargement", False):
        days = sorted({x.date() for x in df.date if x.strftime("%Y-%m-%d") >= ODDS_START} | {today_et()})
        old = load_odds()
        todo = [x for x in days if x.isoformat() not in set(old.date) or x >= today_et()]
        n_games = int(df[df.date.dt.date.isin(todo)].GAME_ID.nunique())
        print(f"COTES ESPN : {len(days)} jours de match depuis le {ODDS_START[8:]}/{ODDS_START[5:7]}/{ODDS_START[:4]}, {len(todo)} a telecharger "
              f"(~{n_games} matchs, compte {max(1, round(n_games * 0.8 / 60))} a {max(2, round(n_games * 1.6 / 60))} min).")
        print("  Tu peux l'arreter (CTRL+C) : elle reprendra ou elle s'est arretee.")
        n = fetch_odds(todo)
        print(f"  {n} nouvelles cotes. Total enregistre : {int(load_odds().total.notna().sum())} matchs avec cotes -> {DATA / 'odds.csv'}")
    print()
    for line in odds_logs_report(df, load_odds()):
        print(line)


def cmd_cotes_check(a):
    """Verifie si ESPN donne le spread et l'over/under, pour les matchs a venir ET passes (necessaire pour mesurer leur effet sur 2025-26).
    Ne modifie rien : garde seulement les reponses brutes dans data/odds_check/ pour diagnostic."""
    import requests
    folder = DATA / "odds_check"
    folder.mkdir(exist_ok=True)
    today = today_et()
    dates = [dt.date.fromisoformat(x) for x in ODDS_CHECK_DATES] + [today]
    fmt_o = lambda o: (f"{o['details'] or 'spread ' + str(o['spread'])}, O/U {o['total']}" + (f" ({o['provider']})" if o["provider"] else "")) if o else "-"
    print("VERIFICATION DES COTES ESPN (spread et over/under)")
    print(f"  {'date':12s}{'matchs':>7s}  {'tableau':>9s}  {'resume':>7s}  exemple")
    past = {"n": 0, "sb": 0, "tried": 0, "sum": 0}
    for d in dates:
        try:
            r = requests.get(ESPN_SB_URL, params={"dates": d.strftime("%Y%m%d")}, headers=UA, timeout=20)
            r.raise_for_status()
            js = r.json()
        except Exception as e:  # noqa: BLE001
            print(f"  {d:%d/%m/%Y}  erreur ({type(e).__name__})")
            continue
        (folder / f"scoreboard_{d.isoformat()}.json").write_text(json.dumps(js), encoding="utf-8")
        evs = [ev for ev in js.get("events", []) if (ev.get("season") or {}).get("type") in (None, 2, 3, 5)]
        sb = [(ev, parse_espn_odds(((ev.get("competitions") or [{}])[0]).get("odds"))) for ev in evs]
        n_sb, ex, tried, ok = sum(1 for _, o in sb if o), next((o for _, o in sb if o), None), 0, 0
        for ev, o in sb:
            if o or tried >= 3:
                continue
            tried += 1
            try:
                rs = requests.get(ESPN_SUM_URL, params={"event": ev.get("id")}, headers=UA, timeout=20)
                rs.raise_for_status()
                sj = rs.json()
            except Exception:  # noqa: BLE001
                continue
            if tried == 1:
                (folder / f"summary_{d.isoformat()}.json").write_text(json.dumps(sj), encoding="utf-8")
            o2 = parse_espn_odds(sj.get("pickcenter")) or parse_espn_odds(sj.get("odds"))
            if o2:
                ok += 1
                ex = ex or o2
        if d < today:
            past["n"] += len(evs); past["sb"] += n_sb; past["tried"] += tried; past["sum"] += ok
        print(f"  {d:%d/%m/%Y}  {len(evs):>5d}  {f'{n_sb}/{len(evs)}':>9s}  {(f'{ok}/{tried}' if tried else '-'):>7s}  {fmt_o(ex)}" + ("   <- ce soir" if d == today else ""))
    print()
    if not past["n"]:
        print("  Verdict : aucun match passe lu (reseau ?). Relance la commande plus tard.")
    elif past["sb"] >= 0.8 * past["n"]:
        print(f"  Verdict : cotes des matchs passes PRESENTES dans le tableau des scores ({past['sb']}/{past['n']}). La mesure sur 2025-26 est faisable : "
              "une requete par jour de match, quelques minutes.")
    elif past["tried"] and past["sum"] >= 0.8 * past["tried"]:
        print(f"  Verdict : absentes du tableau ({past['sb']}/{past['n']}) mais PRESENTES dans le resume de chaque match ({past['sum']}/{past['tried']}). "
              "La mesure est faisable, mais il faut une requete par match : ~1 230 pour la saison, compter 20 a 40 minutes.")
    else:
        print(f"  Verdict : cotes des matchs passes ABSENTES (tableau {past['sb']}/{past['n']}, resume {past['sum']}/{past['tried']}). "
              "ESPN ne permet pas la mesure ; on peut seulement afficher les cotes du soir.")
    print(f"  Reponses brutes gardees dans {folder} (a m'envoyer si le resultat est surprenant).")


# --------------------------------------------------------------------------
# Mise a jour automatique (planificateur du telephone)
# --------------------------------------------------------------------------
def first_tip_paris(sched: pd.DataFrame, day_et: dt.date):
    """Heure de Paris du premier match du jour TTFL (date de New York), ou None s'il n'y a pas de match."""
    g = sched[sched.date.dt.date == day_et] if len(sched) else sched
    tips = []
    for u in g.get("utc", pd.Series(dtype=str)).dropna():
        try:
            tips.append(dt.datetime.fromisoformat(str(u).replace("Z", "+00:00")).astimezone(PARIS))
        except ValueError:
            continue
    return min(tips) if tips else None


def schedule_for_auto(now: dt.datetime) -> pd.DataFrame:
    """Calendrier pour la decision horaire. Le cache ne garde les matchs ESPN que pour les jours passes : si le jour TTFL en cours
    (et, pour le passage de minuit, la veille a New York) n'y figure pas, on le relit en direct (calendrier NBA, sinon ESPN)."""
    sched = load_schedule()
    need = sorted({pd.Timestamp(now.astimezone(NEW_YORK).date()), pd.Timestamp((now - dt.timedelta(hours=1)).astimezone(NEW_YORK).date())})
    have = set(sched.date) if len(sched) else set()
    if any(d not in have for d in need):
        try:
            sched = ensure_schedule(need, offline=False)
            sched["date"] = pd.to_datetime(sched["date"])
        except Exception as e:  # noqa: BLE001
            print(f"  ! calendrier du jour indisponible ({type(e).__name__})")
    return sched


def auto_decision(now: dt.datetime, last_full: str, sched: pd.DataFrame) -> tuple[str, str]:
    """('complete' | 'legere' | 'rien', raison). Complete : une fois par jour des 9 h (box scores), meme apres le debut des matchs si le
    telephone n'a pas pu la faire plus tot. Legere : cotes du jour et rapport (les blessures sont relues par le rapport), chaque heure
    jusqu'au premier match du jour TTFL (minuit au plus tard), et dans tous les cas aux heures de AUTO_MANDATORY_HOURS (9 h et 17 h).
    Rien : avant 9 h, ou jour sans match / premier match deja commence hors heures obligatoires."""
    if now.hour < AUTO_START_HOUR:
        if now.hour == 0:          # minuit : dernier passage possible, seulement si le premier match du jour TTFL n'a pas commence (ex. 1 h)
            tip = first_tip_paris(sched, now.astimezone(NEW_YORK).date())
            if tip is not None and now < tip:
                return "legere", f"passage de minuit, premier match a {tip:%H:%M}"
            return "rien", "minuit : premier match deja commence ou pas de match"
        return "rien", f"avant {AUTO_START_HOUR} h"
    if (last_full or "")[:10] != now.strftime("%Y-%m-%d"):
        return "complete", "premiere mise a jour du jour" + (f" (la derniere date du {last_full[8:10]}/{last_full[5:7]})" if last_full else "")
    tip = first_tip_paris(sched, now.astimezone(NEW_YORK).date())
    must = now.hour in AUTO_MANDATORY_HOURS
    if tip is None:
        return ("legere", f"passage obligatoire de {now.hour} h (pas de match ce jour TTFL)") if must else ("rien", "pas de match ce jour TTFL")
    if now >= tip:
        return ("legere", f"passage obligatoire de {now.hour} h (premier match commence a {tip:%H:%M})") if must else ("rien", f"le premier match a commence ({tip:%H:%M})")
    return "legere", f"premier match a {tip:%H:%M} ({tip:%d/%m})"


def cmd_auto(a):
    """Lancee chaque heure par le planificateur (auto.sh) : decide seule quoi faire, puis regenere la page et la copie dans Telechargements."""
    import shutil
    import subprocess
    now = dt.datetime.now(PARIS)
    say = lambda m: print(f"[{dt.datetime.now(PARIS):%d/%m %H:%M}] {m}", flush=True)
    log = DATA / "auto.log"
    if log.exists() and log.stat().st_size > 400_000:          # journal : on garde la fin
        log.write_text("\n".join(log.read_text(encoding="utf-8", errors="replace").splitlines()[-1500:]) + "\n", encoding="utf-8")
    f_full = DATA / "derniere_maj_complete.txt"
    last_full = f_full.read_text(encoding="utf-8").strip() if f_full.exists() else ""
    mode, why = auto_decision(now, last_full, schedule_for_auto(now))
    if a.force:
        mode, why = a.force, "forcee a la main"
    if mode == "complete" and __import__("os").environ.get("TTFL_SANS_BOXSCORES") and box_source() != "espn":   # ancien reglage GitHub sans box scores
        mode, why = "legere", why + " ; box scores fournis par le telephone"
    if a.simulation:
        print(f"Maintenant : {now:%d/%m %H:%M} (Paris). Derniere mise a jour complete : {last_full or 'jamais'}.")
        print(f"Decision : {mode.upper()} - {why}")
        return
    if mode == "rien":
        say(f"rien a faire : {why}")
        return
    lock = DATA / "auto.lock"
    if lock.exists() and time.time() - lock.stat().st_mtime < 50 * 60:
        say("un passage precedent tourne encore : on saute celui-ci")
        return
    lock.write_text(str(now), encoding="utf-8")
    t0 = time.time()
    try:
        say(f"debut : mise a jour {mode.upper()} ({why})")
        py = [sys.executable, "-u", str(Path(__file__).resolve()), "--data-dir", str(DATA)]   # -u : le journal suit en direct
        if mode == "complete":
            r = subprocess.run(py + ["update"], cwd=HERE)
            if r.returncode != 0:
                say("! mise a jour complete en echec (reseau ?) : on genere quand meme la page, et on la retentera dans une heure")
        else:
            try:
                fetch_odds([today_et()], verbose=False)
            except Exception as e:  # noqa: BLE001
                say(f"! cotes indisponibles ({type(e).__name__})")
            try:
                refresh_espn_rosters(max_age_h=3, verbose=False)      # transferts : releve des effectifs ESPN toutes les 3 h
            except Exception as e:  # noqa: BLE001
                say(f"! effectifs ESPN indisponibles ({type(e).__name__})")
        say("rapport en cours (plusieurs minutes)")
        r = subprocess.run(py + ["report", "--days", "15", "--no-open"], cwd=HERE)
        if r.returncode != 0:
            say(f"! rapport en echec (code {r.returncode}{' : tue par Android' if r.returncode in (-9, 137) else ''}) : la page n'a pas ete regeneree")
            return
        dl = Path.home() / "storage" / "downloads"
        if dl.is_dir():
            shutil.copy2(HERE / "ttfl_dashboard.html", dl / AUTO_DOWNLOAD_NAME)
            say(f"page copiee dans Telechargements/{AUTO_DOWNLOAD_NAME}")
        say(f"fin ({mode}) en {round((time.time() - t0) / 60, 1)} min")
    finally:
        lock.unlink(missing_ok=True)


# --------------------------------------------------------------------------
# Postes reels des titulaires (box scores NBA) compares aux postes de l'outil
# --------------------------------------------------------------------------
STARTERS_COLS = ["game_id", "date", "team", "player_id", "name", "pos"]


def starters_from_box(box: pd.DataFrame, gid: str, date: str) -> list[dict]:
    """Titulaires d'un box score BoxScoreTraditionalV3 : les seuls joueurs avec un poste (G, F ou C ; 'PG' -> G...)."""
    out = []
    for r in box.itertuples():
        pos = str(getattr(r, "position", "") or "").strip().upper()[:1]
        if pos in ("G", "F", "C"):
            out.append(dict(game_id=gid, date=date, team=r.teamTricode, player_id=int(r.personId),
                            name=f"{r.firstName} {r.familyName}".strip(), pos=pos))
    return out


def postes_table(st: pd.DataFrame, logs: pd.DataFrame, pl: pd.DataFrame) -> pd.DataFrame:
    """Une ligne par joueur de l'effectif actuel : titularisations par poste, poste majoritaire, poste de l'outil, desaccord."""
    cnt = st.pivot_table(index="player_id", columns="pos", values="game_id", aggfunc="count", fill_value=0) if len(st) else pd.DataFrame()
    for c in ("G", "F", "C"):
        if c not in cnt.columns:
            cnt[c] = 0
    games = logs.groupby("PLAYER_ID").agg(matchs=("GAME_ID", "size"), min_moy=("MIN", "mean"))
    rows = []
    for r in pl[pl.TEAM.notna()].itertuples():
        pid = int(r.PLAYER_ID)
        g, f_, c = (int(cnt.loc[pid, k]) if pid in cnt.index else 0 for k in ("G", "F", "C"))
        n = g + f_ + c
        maj = max((("G", g), ("F", f_), ("C", c)), key=lambda x: x[1])[0] if n else ""
        part = round(100 * max(g, f_, c) / n) if n else None
        gm = games.loc[pid] if pid in games.index else None
        rows.append(dict(joueur=r.NAME, equipe=r.TEAM, poste_outil=r.POS, source_poste="correction" if r.POS_SRC != "nba" else "NBA",
                         matchs=int(gm.matchs) if gm is not None else 0, min_moy=round(float(gm.min_moy), 1) if gm is not None else None,
                         titularisations=n, G=g, F=f_, C=c, poste_titulaire=maj, part_pct=part,
                         desaccord="oui" if n and maj != r.POS else ("" if n else "pas d'info")))
    df = pd.DataFrame(rows)
    df["part_pct"] = df.part_pct.astype("Int64")
    df["_o"] = df.desaccord.map({"oui": 0, "": 1, "pas d'info": 2})
    df["_n"] = -df.titularisations * (df.desaccord == "oui") * df.part_pct.fillna(0)
    return df.sort_values(["_o", "_n", "min_moy"], ascending=[True, True, False]).drop(columns=["_o", "_n"])


def cmd_postes_check(a):
    """Telecharge le box score de chaque match de la saison (une fois ; ensuite seulement les nouveaux), releve le poste des titulaires,
    compare au poste utilise par l'outil et ecrit postes_check.csv (dans data/ et dans Telechargements). Ne modifie aucun poste."""
    from nba_api.stats.endpoints import BoxScoreTraditionalV3
    cur = season_of(today_et())
    raw = load_logs()
    if raw.empty:
        sys.exit("Pas de box scores : lance d'abord  python ttfl.py update")
    lg = raw[(raw.SEASON_YEAR == cur) & (raw.get("SEASON_TYPE", "Regular Season") == "Regular Season")].copy()
    lg["gid"] = lg.GAME_ID.astype(str).str.split(".").str[0].str.zfill(10)
    gdates = lg.groupby("gid").GAME_DATE.first().astype(str).str[:10].to_dict()
    f = DATA / "postes_titulaires.csv"
    st = pd.read_csv(f, dtype={"game_id": str}) if f.exists() else pd.DataFrame(columns=STARTERS_COLS)
    st["game_id"] = st.game_id.astype(str).str.zfill(10)
    todo = sorted(set(gdates) - set(st.game_id))
    print(f"POSTES DES TITULAIRES {cur} : {len(gdates)} matchs joues, {len(todo)} box scores a lire"
          + (f" (compte {max(1, round(len(todo) * 1.5 / 60))} a {max(2, round(len(todo) * 3 / 60))} min ; CTRL+C possible, ca reprendra)" if todo else ""))
    new, fails = [], 0
    for i, gid in enumerate(todo, 1):
        box = None
        for _ in range(3):
            try:
                box = BoxScoreTraditionalV3(game_id=gid, timeout=30).get_data_frames()[0]
                break
            except Exception:  # noqa: BLE001
                time.sleep(2)
        if box is None or box.empty:
            fails += 1
        else:
            new += starters_from_box(box, gid, gdates[gid])
        time.sleep(0.4)
        if new and (i % 20 == 0 or i == len(todo)):
            st = pd.concat([st, pd.DataFrame(new, columns=STARTERS_COLS)], ignore_index=True).drop_duplicates(["game_id", "player_id"])
            st.to_csv(f, index=False)
            new = []
            print(f"  {i}/{len(todo)} matchs lus")
    if fails:
        print(f"  ! {fails} box scores illisibles (reessayes a la prochaine commande)")
    pl = load_players()
    tab = postes_table(st, lg, pl)
    (DATA / "postes_check.csv").write_text(tab.to_csv(index=False), encoding="utf-8")
    dl = Path.home() / "storage" / "downloads"
    where = DATA / "postes_check.csv"
    if dl.is_dir():
        tab.to_csv(dl / "postes_check.csv", index=False, encoding="utf-8-sig")
        where = dl / "postes_check.csv"
    d = tab[tab.desaccord == "oui"]
    print(f"\n{int((tab.titularisations > 0).sum())} joueurs titularises au moins une fois, {len(d)} en desaccord avec le poste de l'outil, "
          f"{int((tab.titularisations == 0).sum())} jamais titulaires (pas d'info).")
    if len(d):
        print(f"  {'joueur':26s}{'equipe':>7s}{'outil':>7s}{'titulaire':>11s}{'G/F/C':>11s}")
        for r in d.head(40).itertuples():
            print(f"  {r.joueur[:25]:26s}{r.equipe:>7s}{r.poste_outil + ('*' if r.source_poste == 'correction' else ''):>7s}"
                  f"{r.poste_titulaire + f' {int(r.part_pct)}%':>11s}{f'{r.G}/{r.F}/{r.C}':>11s}")
        print("  (* = poste corrige par toi. Liste complete, triee du desaccord le plus net au moins net, dans le fichier.)")
    print(f"Fichier : {where}")


def cmd_report(a):
    anchor = pd.Timestamp(a.date) if a.date else pd.Timestamp(today_et())
    first = anchor - pd.Timedelta(days=HISTORY_DAYS)
    lock_days = LOCK_DAYS if a.lock_days is None else a.lock_days
    print(f"Calcul des journees du {first:%Y-%m-%d} ({HISTORY_DAYS} jours passes) au {anchor + pd.Timedelta(days=a.days - 1):%Y-%m-%d} ...")
    data = build(first, a.days + HISTORY_DAYS, a.offline, lock_days)
    tpl = (HERE / "dashboard_template.html").read_text(encoding="utf-8")
    payload = json.dumps(data, ensure_ascii=False).replace("</", "<\\/")
    out = Path(a.out) if a.out else HERE / "ttfl_dashboard.html"
    out.write_text(tpl.replace("/*__DATA__*/null", payload), encoding="utf-8")
    rd = data["meta"].get("redis")
    if rd:
        b = rd["beta"]
        print(f"Redistribution des absences : titulaires {b['starter']['same']:+.2f} (meme poste) / {b['starter']['other']:+.2f} (autre), "
              f"rotation {b['rot']['same']:+.2f} / {b['rot']['other']:+.2f}  [detail : data/redistribution.txt]")
    print(f"{len(data['order'])} journees avec matchs -> {out}")
    if not a.no_open:
        webbrowser.open(out.as_uri())


# --------------------------------------------------------------------------
# Picks (verrou de 30 jours)
# --------------------------------------------------------------------------
def cmd_pick(a):
    logs = load_logs()
    pool = {}
    if len(logs):
        for n in logs.PLAYER_NAME.unique():
            pool[norm(n)] = n
    q = norm(a.name)
    if q in pool:
        full = pool[q]
    else:
        close = difflib.get_close_matches(q, list(pool), n=1, cutoff=0.6)
        if not close:
            sys.exit(f"Joueur '{a.name}' introuvable. Verifie l'orthographe (ou lance 'update').")
        full = pool[close[0]]
    d = a.date or today_et().strftime("%Y-%m-%d")
    picks = load_picks()
    picks[d] = full
    save_picks(picks)
    print(f"Pick enregistre : {d} -> {full} (indisponible jusqu'au {(pd.Timestamp(d) + pd.Timedelta(days=LOCK_DAYS)):%Y-%m-%d} inclus)")


def cmd_unpick(a):
    d = a.date or today_et().strftime("%Y-%m-%d")
    picks = load_picks()
    if picks.pop(d, None) is None:
        sys.exit(f"Aucun pick le {d}.")
    save_picks(picks)
    print(f"Pick du {d} supprime.")


def cmd_picks(_):
    picks = load_picks()
    if not picks:
        print("Aucun pick enregistre.")
    for d, n in sorted(picks.items()):
        free = pd.Timestamp(d) + pd.Timedelta(days=LOCK_DAYS + 1)
        print(f"{d}  {n:28s} dispo a nouveau le {free:%Y-%m-%d}")


# --------------------------------------------------------------------------
# Mode demo (donnees fictives, sans reseau)
# --------------------------------------------------------------------------
DEMO_PROD_REF = 40.0   # production (talent x minutes) d'un titulaire type : echelle du gain des coequipiers
DEMO_BETA_SAME, DEMO_BETA_OTHER = 0.35, 0.12   # redistribution injectee dans les donnees fictives (pour tester la mesure)


def cmd_demo(a):
    global DATA
    DATA = HERE / "data_demo"
    DATA.mkdir(exist_ok=True)
    rng = np.random.default_rng(7)
    target = pd.Timestamp(today_et())
    season = season_of(target)
    defense = {t: rng.normal(1, 0.06) for t in TEAMS}
    big_bonus = {t: rng.normal(1, 0.10) for t in TEAMS}   # des equipes qui concedent plus aux pivots
    roster = []
    pid = 1000
    for t in TEAMS:
        for i in range(10):
            pos = ["G", "G", "F", "F", "C", "G", "F", "C", "G", "F"][i]
            tier = 1.5 if i == 0 else 1.2 if i < 3 else 0.95 if i < 6 else 0.6
            roster.append(dict(PLAYER_ID=pid, NAME=f"{t} Joueur{chr(65 + i)}", TEAM=t, POS=pos, FROM_YEAR=2026 if i >= 8 else 2021,
                           POS_RAW=pos + ("-F" if pos == "G" and i % 3 == 0 else "-G" if pos == "F" and i % 3 == 0 else "-F" if pos == "C" and i % 2 == 0 else ""),
                               skill=rng.normal(1, 0.15) * tier, mpg=34 - 2.6 * i + rng.normal(0, 1.5)))
            pid += 1
    rows, sched, gid = [], [], 22600001
    last_played = {}
    for k in range(70, 0, -1):
        day = target - pd.Timedelta(days=k)
        order = list(rng.permutation(TEAMS))
        for _ in range(int(rng.integers(3, 8))):
            home, away = order.pop(), order.pop()
            gid += 1
            sched.append(dict(id=f"002{gid}", date=day.strftime("%Y-%m-%d"), utc=f"{day:%Y-%m-%d}T00:30:00Z",
                              home=home, away=away, label=""))
            for team, opp, is_home in ((home, away, True), (away, home, False)):
                team_pl = [r for r in roster if r["TEAM"] == team]
                play = {p["PLAYER_ID"]: rng.random() > (0.10 if p["mpg"] >= 20 else 0.07) for p in team_pl}
                for p in team_pl:
                    if not play[p["PLAYER_ID"]]:
                        continue
                    gain = sum((DEMO_BETA_SAME if q["POS"] == p["POS"] else DEMO_BETA_OTHER) * q["skill"] * q["mpg"]
                               for q in team_pl if q is not p and not play[q["PLAYER_ID"]] and q["mpg"] >= 20) / DEMO_PROD_REF
                    m = float(np.clip(rng.normal(p["mpg"], 4), 8, 42))
                    f = p["skill"] * defense[opp] * (1.03 if is_home else 1.0) * (big_bonus[opp] if p["POS"] == "C" else 1) * (1 + gain)
                    fga = rng.poisson(m * 0.45 * f)
                    fgm = rng.binomial(fga, 0.46)
                    fg3a = rng.binomial(fga, 0.38)
                    fg3m = min(rng.binomial(fg3a, 0.36), fgm)
                    fta = rng.poisson(m * 0.12 * f)
                    ftm = rng.binomial(fta, 0.78)
                    reb = rng.poisson(m * 0.17 * {"C": 1.7, "F": 1.1, "G": 0.6}[p["POS"]] * f)
                    ast = rng.poisson(m * 0.14 * {"C": 0.6, "F": 0.8, "G": 1.7}[p["POS"]] * f)
                    rows.append(dict(
                        PLAYER_ID=p["PLAYER_ID"], PLAYER_NAME=p["NAME"], TEAM_ID=TEAMS.index(team),
                        TEAM_ABBREVIATION=team, GAME_ID=f"002{gid}", GAME_DATE=day.strftime("%Y-%m-%d"),
                        MATCHUP=f"{team} vs. {opp}" if is_home else f"{team} @ {opp}", MIN=round(m, 1),
                        FGM=fgm, FGA=fga, FG3M=fg3m, FG3A=fg3a, FTM=ftm, FTA=fta, REB=reb, AST=ast,
                        TOV=rng.poisson(m * 0.07), STL=rng.poisson(m * 0.03), BLK=rng.poisson(m * 0.02),
                        PTS=2 * fgm + fg3m + ftm, SEASON_YEAR=season if k <= 6 else prev_season(season),
                        SEASON_TYPE="Regular Season"))
    for k in (3, 2, 1, 0):   # jours a venir d'abord, le jour J en dernier
        day = target + pd.Timedelta(days=k)
        order = list(rng.permutation(TEAMS))
        for i in range(6 if k == 0 else 5):
            home, away = order.pop(), order.pop()
            gid += 1
            sched.append(dict(id=f"002{gid}", date=day.strftime("%Y-%m-%d"),
                              utc=f"{day:%Y-%m-%d}T{[0, 0, 1, 2, 2, 3][i]:02d}:{['00', '30'][i % 2]}:00Z",
                              home=home, away=away, label=""))
    pd.DataFrame(rows).to_csv(DATA / "logs.csv", index=False)
    pd.DataFrame(roster).drop(columns=["skill", "mpg"]).to_csv(DATA / "players.csv", index=False)
    (DATA / "schedule.json").write_text(json.dumps(sched))
    rng_o = np.random.default_rng(7)
    pd.DataFrame([dict(date=g["date"], event=g["id"], home=g["home"], away=g["away"], home_spread=float(np.round(rng_o.normal(-2, 7) * 2) / 2),
                       total=float(np.round(rng_o.normal(228, 8) * 2) / 2), provider="demo", details="") for g in sched], columns=ODDS_COLS).to_csv(DATA / "odds.csv", index=False)
    star = f"{sched[-1]['home']} JoueurA"
    (DATA / "injuries_manual.csv").write_text(
        f"name,status,note\n{sched[-2]['away']} JoueurA,Out,Genou (donnee fictive)\n"
        f"{sched[-3]['home']} JoueurB,Questionable,Cheville (donnee fictive)\n"
        f"{sched[-1]['away']} JoueurC,Probable,Dos (donnee fictive)\n"
        f"{sched[-4]['home']} JoueurA,Doubtful,Poignet (donnee fictive)\n")
    # rapport de blessures fictif pour montrer la page Injury Report : officiel (jour et lendemain, une equipe n'a pas remis le sien) + ESPN
    full = {}
    for f_, tri in TEAM_FULL.items():
        full.setdefault(tri, f_)
    reasons = ["Injury/Illness - Left Knee; Soreness", "Injury/Illness - Right Ankle; Sprain", "Injury/Illness - Right Eye; Abrasion",
               "Injury/Illness - Left Hamstring; Strain", "G League - Two-Way", "Injury/Illness - Illness", "Injury/Illness - Left Foot; Fracture"]
    off_days = {}
    for k in (0, 1):
        iso = (target + pd.Timedelta(days=k)).strftime("%Y-%m-%d")
        tms = [t_ for g in sched if g["date"] == iso for t_ in (g["home"], g["away"])]
        players, missing = {}, []
        for j, tm in enumerate(tms):
            if j == 2:
                missing.append(tm)                       # cette equipe n'a pas encore remis son rapport
                continue
            for q, (st, rs) in enumerate([("Out", reasons[(j + k) % 7]), ("Questionable", reasons[(j + k + 3) % 7]), ("Probable", reasons[(j + k + 5) % 7])][: 1 + (j % 3)]):
                nm_ = f"{tm} Joueur{chr(66 + q)}"
                players[norm(nm_)] = [st, rs, nm_, tm]
        off_days[iso] = {"players": players, "missing": missing}
    (DATA / "injuries_official.json").write_text(json.dumps({"report": f"{target:%Y-%m-%d}_09_00AM", "days": off_days}))
    espn_demo = [dict(name=f"{tm} Joueur{chr(69 + (i % 3))}", status=["Out", "Day-To-Day", "Questionable"][i % 3], team=full[tm],
                      note=["Out for the season (knee).", "Day-to-day with a sore back.", "Questionable with ankle soreness."][i % 3])
                 for i, tm in enumerate(TEAMS) if i % 2 == 0]
    (DATA / "injuries.json").write_text(json.dumps(espn_demo, ensure_ascii=False))
    pick_day = (target - pd.Timedelta(days=12)).strftime("%Y-%m-%d")
    d2 = (target - pd.Timedelta(days=2)).strftime("%Y-%m-%d")
    cand = next((r["PLAYER_NAME"] for r in rows if r["GAME_DATE"] == d2), None)
    (DATA / "picks.json").write_text(json.dumps({pick_day: star, **({d2: cand} if cand else {})}))
    print(f"Donnees fictives creees dans {DATA}")
    EXO_PLAYERS.extend(f"{t_} Joueur{c_}" for t_ in TEAMS for c_ in "AB")          # demo : les deux meilleurs de chaque equipe sont "interdits"
    alld = sorted({g["date"] for g in sched})
    fut = [d_ for d_ in alld if d_ >= target.strftime("%Y-%m-%d")]
    past = [d_ for d_ in alld if d_ < target.strftime("%Y-%m-%d")][-2:]            # deux soirees deja jouees, pour voir aussi le recapitulatif
    THEME_NIGHTS.clear()
    for d_, k_ in zip(fut + past, ("ouest", "x2", "top3", "rookies", "est", "moins20")):
        base = next(v for v in THEME_NIGHTS_REAL.values() if v["kind"] == k_)
        THEME_NIGHTS[d_] = dict(base)
    a.date, a.offline, a.lock_days, a.out, a.days = None, True, None, str(HERE / "ttfl_demo.html"), 15
    cmd_report(a)


# --------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser(description="TTFL Assistant")
    ap.add_argument("--data-dir", help="dossier des donnees (defaut : ./data)")
    sub = ap.add_subparsers(dest="cmd", required=True)

    u = sub.add_parser("update", help="telecharge / actualise les donnees")
    u.add_argument("--playoffs", action="store_true", help="inclure aussi les box scores de Playoffs")
    u.add_argument("--no-verify", action="store_true", help="ne pas verifier les matchs recents aupres du second service")
    u.add_argument("--espn", action="store_true", help="box scores lus sur ESPN au lieu de stats.nba.com (automatique sur GitHub : TTFL_BOX_SOURCE=espn)")
    u.add_argument("--extra", nargs="*", metavar="SAISON", help="telecharge aussi d'anciennes saisons (ex. --extra 2024-25), une seule fois ; sert aux backtests, sans effet sur les projections")
    u.set_defaults(fn=cmd_update)

    sub.add_parser("fiabilite", help="mesure la fiabilite de 'poste contre equipe' et le poids ideal de la saison precedente").set_defaults(fn=cmd_fiabilite)

    co = sub.add_parser("cotes", help="telecharge les cotes ESPN (spread, over/under) depuis le 17/12/2025 puis mesure leur effet sur les minutes et le score TTFL")
    co.add_argument("--sans-telechargement", dest="sans_telechargement", action="store_true", help="refaire seulement la mesure avec les cotes deja enregistrees")
    co.set_defaults(fn=cmd_cotes)

    oc = sub.add_parser("cotes-check", help="verifie si ESPN donne le spread et l'over/under, y compris pour les matchs passes (ne modifie rien)")
    oc.set_defaults(fn=cmd_cotes_check)

    au = sub.add_parser("auto", help="mise a jour automatique (planificateur) : complete a 9 h, puis cotes + page chaque heure jusqu'au 1er match")
    au.add_argument("--simulation", action="store_true", help="affiche seulement ce que ferait le passage maintenant")
    au.add_argument("--force", choices=["complete", "legere"], help="lance tout de suite ce type de mise a jour")
    au.set_defaults(fn=cmd_auto)

    pc = sub.add_parser("postes-check", help="poste des titulaires dans les box scores de la saison, compare au poste de l'outil (ne modifie rien)")
    pc.set_defaults(fn=cmd_postes_check)

    r = sub.add_parser("report", help="genere le dashboard HTML")
    r.add_argument("--date", help="premier jour AAAA-MM-JJ (date US). Defaut : aujourd'hui (heure de New York)")
    r.add_argument("--days", type=int, default=15, help="nombre de jours a venir, a partir d'aujourd'hui (defaut 15) ; les 3 jours passes s'y ajoutent")
    r.add_argument("--no-redis", action="store_true", help="desactive la redistribution des absences (pour comparer)")
    r.add_argument("--offline", action="store_true", help="ne pas appeler internet (cache uniquement)")
    r.add_argument("--lock-days", type=int, help=f"duree du verrou apres un pick (defaut {LOCK_DAYS}, 0 pour les Playoffs)")
    r.add_argument("--out", help="fichier HTML de sortie")
    r.add_argument("--no-open", action="store_true", help="ne pas ouvrir le navigateur")
    r.set_defaults(fn=cmd_report)

    p = sub.add_parser("pick", help="enregistre ton pick")
    p.add_argument("name")
    p.add_argument("--date")
    p.set_defaults(fn=cmd_pick)

    up = sub.add_parser("unpick", help="annule un pick")
    up.add_argument("--date")
    up.set_defaults(fn=cmd_unpick)

    sub.add_parser("picks", help="liste tes picks").set_defaults(fn=cmd_picks)

    bl = sub.add_parser("bilan", help="bilan en conditions reelles : projections annoncees vs scores obtenus")
    bl.add_argument("--days", type=int, default=0, help="se limiter aux N derniers jours (defaut : tout)")
    bl.set_defaults(fn=cmd_bilan)

    v = sub.add_parser("verify", help="re-verifie les box scores des derniers jours et corrige les ecarts")
    v.add_argument("--days", type=int, default=3, help="nombre de jours a verifier (defaut 3)")
    v.set_defaults(fn=cmd_verify)

    bt = sub.add_parser("backtest", help="rejoue des soirees passees : la redistribution ameliore-t-elle les previsions ?")
    bt.add_argument("--days", type=int, default=45, help="fenetre analysee, en jours calendaires, qui se termine a --end (defaut 45)")
    bt.add_argument("--end", help="derniere date AAAA-MM-JJ de la fenetre (defaut : dernier match enregistre)")
    bt.add_argument("--step", type=int, default=3, help="une soiree sur N parmi celles qui ont des matchs (defaut 3)")
    bt.add_argument("--exo", action="store_true", help="exclure les joueurs du filtre exo des classements de la simulation")
    bt.set_defaults(fn=cmd_backtest)

    d = sub.add_parser("demo", help="donnees fictives pour tester")
    d.add_argument("--no-open", action="store_true")
    d.set_defaults(fn=cmd_demo)

    a = ap.parse_args()
    if getattr(a, "no_redis", False):
        global USE_REDISTRIBUTION
        USE_REDISTRIBUTION = False
    if a.data_dir:
        global DATA
        DATA = Path(a.data_dir)
    a.fn(a)


if __name__ == "__main__":
    main()
