import csv
import json
import math
from datetime import datetime, timezone
import polars as pl
import nflreadpy as nfl

# ==========================================
# FIELDS' FIELD REPORT - V7 ENGINE
# ==========================================
SEASON = 2026            # Change this to 2027 before the new season starts
ROLLING_GAMES = 5        # Lookback window for recent usage
MIN_OPPS_FILTER = 4      # Minimum recent opportunities to qualify
BACKTEST_START_WEEK = 1  # Grade the whole season
ROLLING_START_WEEK = 6   # From here the 5-game rolling engine takes over from the early-season engine
ARCHIVE_BASE_SEASON = 2026  # picks_archive.json keys for this season are bare week numbers; later ones are "2027-1"

# V5 noise controls (see README): matchup is shrunk + dampened, thin samples lean on a position prior
DEF_PRIOR_GAMES = 8.0        # Pseudo-games of league-average defense blended into each defense's TD rate
MATCHUP_WEIGHT = 0.5         # Share of the (shrunk) defensive signal applied; Vegas implied pts already price defense
MATCHUP_CLIP = (0.90, 1.10)  # Hard limits on the matchup multiplier (V4 was 0.80-1.25 and ~half the board sat on a limit)
SHARE_PRIOR_K = 10.0         # Pseudo red-zone opportunities of position-average usage blended into each player's share
BACKTEST_ROWS_PATH = "backtest_rows.csv"  # Every graded walk-forward prediction, for fitting weights/calibration
PICKS_ARCHIVE_PATH = "picks_archive.json"  # The Top 10 as actually published each week (never rewritten once locked)
# Week 12's published Top 10, recovered from the site's 'Copy Top 10' output (nothing was archived before V5).
# Restored automatically if picks_archive.json is missing it, so the published record can't be lost.
RECOVERED_ARCHIVE = {'12': {'model_version': 'V4 (as published)',
        'captured_at': '2026-11-28 21:11 UTC',
        'locked': True,
        'recovered_from': "The site's Copy Top 10 output for Week 12, as pasted by the site owner",
        'picks': [{'rank': 1,
                   'player_id': None,
                   'name': 'Javonte Williams',
                   'team': 'DAL',
                   'position': 'RB',
                   'opponent': 'vs PHI',
                   'prob': 75.0,
                   'fair_odds': -299},
                  {'rank': 2,
                   'player_id': None,
                   'name': 'Jahmyr Gibbs',
                   'team': 'DET',
                   'position': 'RB',
                   'opponent': 'vs CHI',
                   'prob': 69.8,
                   'fair_odds': -231},
                  {'rank': 3,
                   'player_id': None,
                   'name': "D'Andre Swift",
                   'team': 'CHI',
                   'position': 'RB',
                   'opponent': '@ DET',
                   'prob': 69.5,
                   'fair_odds': -228},
                  {'rank': 4,
                   'player_id': None,
                   'name': 'Bucky Irving',
                   'team': 'TB',
                   'position': 'RB',
                   'opponent': 'vs CAR',
                   'prob': 68.4,
                   'fair_odds': -217},
                  {'rank': 5,
                   'player_id': None,
                   'name': 'Derrick Henry',
                   'team': 'BAL',
                   'position': 'RB',
                   'opponent': '@ HOU',
                   'prob': 67.7,
                   'fair_odds': -210},
                  {'rank': 6,
                   'player_id': None,
                   'name': 'Justin Jefferson',
                   'team': 'MIN',
                   'position': 'WR',
                   'opponent': 'vs ATL',
                   'prob': 61.2,
                   'fair_odds': -158},
                  {'rank': 7,
                   'player_id': None,
                   'name': 'Jakobi Meyers',
                   'team': 'JAX',
                   'position': 'WR',
                   'opponent': 'vs TEN',
                   'prob': 61.0,
                   'fair_odds': -156},
                  {'rank': 8,
                   'player_id': None,
                   'name': 'Ollie Gordon II',
                   'team': 'MIA',
                   'position': 'RB',
                   'opponent': 'vs NYJ',
                   'prob': 60.4,
                   'fair_odds': -153},
                  {'rank': 9,
                   'player_id': None,
                   'name': 'Blake Corum',
                   'team': 'LA',
                   'position': 'RB',
                   'opponent': 'vs GB',
                   'prob': 58.8,
                   'fair_odds': -143},
                  {'rank': 10,
                   'player_id': None,
                   'name': 'Quinshon Judkins',
                   'team': 'CLE',
                   'position': 'RB',
                   'opponent': 'vs LV',
                   'prob': 57.1,
                   'fair_odds': -133}]}}


# V4 Calibration controls (tuned from V3 Weeks 6-12 backtest)
XTD_CALIBRATION_MULT = 0.72   # Dampens top-end xTD over-prediction (~20% gap in 45%+ tiers)
SKILL_TD_ALLOCATION = 0.85    # Share of offensive TDs going to skill/QB rushers vs non-skill/DST/2pt
MIN_ACTIVE_SHARE_SUM = 0.45   # Prevents small-roster/bye offenses from inflating individual shares

# V6 position calibration: final prob = sigmoid(a + b * ln(expected_tds + 0.01)).
# Fitted on 2022-2025 Weeks 6-18 (inactives voided). 2026 was NOT used, so it stays a fair test.
# The raw model leans on red-zone usage, which under-rates WRs (over a third of their TDs start outside the 20).
# Refit these if WEIGHTS, SHRINKAGE or XTD_CALIBRATION_MULT change.
POSITION_CALIBRATION = {
    "RB": (0.3244, 1.1584),
    "WR": (0.4275, 0.9759),
    "TE": (0.2987, 0.9776),
    "QB": (0.5495, 1.2032),
}

# ---- V7 early-season engine (Weeks 1-5) ----
# Each player's usage share = this season so far, leaning on last season, leaning on his depth-chart slot.
# Blend strengths were tuned on 2022-2024 and checked on 2025; the tables below are then fitted on
# 2022-2025 Weeks 1-5. 2026 was not used for any of it.
EARLY_LAST_SEASON_GAMES = 4.0   # Last season counts as this many games of evidence
EARLY_DEPTH_CHART_GAMES = 8.0   # The depth-chart slot counts as this many games when judging last season
EARLY_MIN_OPP_SHARE = 0.02      # Blended share of team opportunities needed to make the board
EARLY_TEAM_VOLUME = (3.025, 8.25, 3.025, 55.0)   # Per-game inside-5, red-zone, end-zone-target, total (this-season blend)
EARLY_DEPTH_VOLUME = (4.4, 11.0, 5.5, 55.0)      # Same, for the depth-chart blend

# (position, depth tier) -> typical share of team (inside-5, red zone, end-zone targets, total opportunities)
DEPTH_SHARE_PRIOR = {
    ("RB", 1): (0.3362, 0.3032, 0.0233, 0.2841),
    ("RB", 2): (0.1125, 0.1214, 0.0118, 0.1147),
    ("RB", 3): (0.0387, 0.0353, 0.0049, 0.0373),
    ("RB", 4): (0.0371, 0.0269, 0.0054, 0.0243),
    ("WR", 1): (0.0807, 0.0890, 0.2147, 0.1026),
    ("WR", 2): (0.0178, 0.0247, 0.0604, 0.0279),
    ("WR", 3): (0.0031, 0.0099, 0.0358, 0.0118),
    ("WR", 4): (0.0169, 0.0159, 0.0375, 0.0122),
    ("TE", 1): (0.0650, 0.0689, 0.1138, 0.0689),
    ("TE", 2): (0.0174, 0.0270, 0.0418, 0.0249),
    ("TE", 3): (0.0165, 0.0127, 0.0260, 0.0096),
    ("TE", 4): (0.0134, 0.0065, 0.0172, 0.0069),
    ("QB", 1): (0.1019, 0.0842, 0.0011, 0.0576),
    ("QB", 2): (0.0086, 0.0052, 0.0000, 0.0040),
    ("QB", 3): (0.0061, 0.0035, 0.0027, 0.0029),
    ("QB", 4): (0.0089, 0.0042, 0.0000, 0.0037),
}

# Same form as POSITION_CALIBRATION, for the early-season engine
EARLY_CALIBRATION = {
    "RB": (0.1392, 1.2947),
    "WR": (0.4435, 1.1916),
    "TE": (-0.1834, 0.9600),
    "QB": (0.4428, 1.3547),
}

# Weekly roster statuses that mean "could not have played", known before kickoff.
# INA (gameday inactive) is deliberately not here: it isn't known in advance, so it is voided when grading.
OFF_ROSTER_STATUSES = {"RES", "PUP", "NFI", "SUS", "CUT", "DEV", "RET", "EXE"}

SHRINKAGE = {
    "inside_5": 6.0,
    "rz_opp": 12.0,
    "ez_target": 8.0,
    "total_opp": 25.0,
}

WEIGHTS = {
    "inside_5_share": 0.40,
    "rz_opp_share": 0.30,
    "ez_target_share": 0.15,
    "total_opp_share": 0.15,
}


def calibrate_prob(expected_tds: float, position: str, table: dict | None = None) -> float:
    a, b = (table or POSITION_CALIBRATION)[position]
    return 1.0 / (1.0 + math.exp(-(a + b * math.log(expected_tds + 0.01))))


def get_week_statuses(weekly_rosters: pl.DataFrame | None, week: int) -> dict[str, str]:
    """player_id -> roster status as it stood in that week (empty if unavailable)."""
    if weekly_rosters is None:
        return {}
    wk = weekly_rosters.filter((pl.col("week") == week) & pl.col("gsis_id").is_not_null())
    return dict(zip(wk["gsis_id"].to_list(), wk["status"].to_list()))


def early_roster(roster_info: pl.DataFrame, weekly_rosters: pl.DataFrame | None, week: int, as_of: bool) -> pl.DataFrame:
    """Roster for the early engine: that week's own team and status when grading, today's when projecting live."""
    if not as_of:
        return roster_info
    wk = weekly_rosters.filter((pl.col("week") == week) & pl.col("gsis_id").is_not_null()).unique(subset=["gsis_id"])
    return wk.select(["gsis_id", "full_name", "position", "headshot_url", "status", "team"]).rename({"gsis_id": "player_id"})


def roster_as_of_week(roster_info: pl.DataFrame, statuses: dict[str, str]) -> pl.DataFrame:
    """Replace today's roster status with the status each player had that week.

    Without this, a player on injured reserve today disappears from every past week he played, and a
    player who has since returned is graded as a miss for weeks he was not on the roster.
    """
    status = [
        "RES" if statuses.get(pid) is None or statuses[pid] in OFF_ROSTER_STATUSES else "ACT"
        for pid in roster_info["player_id"].to_list()
    ]
    return roster_info.with_columns(pl.Series("status", status))


def prob_to_american_odds(prob: float) -> str:
    prob = max(0.01, min(0.99, prob))
    if prob >= 0.50:
        odds = -round((prob / (1 - prob)) * 100)
        return f"{odds}"
    else:
        odds = round(((1 - prob) / prob) * 100)
        return f"+{odds}"


def get_inactive_player_ids(injuries_df: pl.DataFrame | None, target_week: int) -> set[str]:
    if injuries_df is None:
        return set()
    week_inj = injuries_df.filter(
        (pl.col("week") == target_week)
        & (pl.col("report_status").is_in(["Out", "Doubtful"]))
    )
    return set(week_inj["gsis_id"].drop_nulls().to_list())


def get_actual_week_tds(pbp: pl.DataFrame, target_week: int) -> dict[str, int]:
    week_pbp = pbp.filter(
        (pl.col("season_type") == "REG")
        & (pl.col("week") == target_week)
        & (pl.col("touchdown") == 1)
    )
    counts: dict[str, int] = {}
    for row in week_pbp.iter_rows(named=True):
        scorer_id = None
        if row.get("rush_touchdown") == 1:
            scorer_id = row.get("rusher_player_id")
        elif row.get("pass_touchdown") == 1:
            scorer_id = row.get("receiver_player_id")
        elif row.get("return_touchdown") == 1:
            scorer_id = (
                row.get("td_player_id")
                or row.get("kickoff_return_player_id")
                or row.get("punt_return_player_id")
            )
        if scorer_id:
            counts[scorer_id] = counts.get(scorer_id, 0) + 1
    return counts


def build_matchup_rows(reg_sched: pl.DataFrame, target_week: int) -> tuple[list[dict], int, int]:
    """One row per team playing that week, plus (games final, games total)."""
    week_games = reg_sched.filter(pl.col("week") == target_week)
    matchup_rows = []
    final_games_count = 0

    for row in week_games.iter_rows(named=True):
        home_team = row["home_team"]
        away_team = row["away_team"]
        home_score = row.get("home_score")
        away_score = row.get("away_score")
        is_final = row.get("result") is not None and home_score is not None and away_score is not None

        if is_final:
            final_games_count += 1
            status = "Final"
            score_str = f"{home_team} {int(home_score)}, {away_team} {int(away_score)}"
        else:
            status = "Upcoming"
            score_str = None

        total = row.get("total_line") or 44.0
        spread = row.get("spread_line") or 0.0
        home_implied = round((total / 2.0) + (spread / 2.0), 1)
        away_implied = round((total / 2.0) - (spread / 2.0), 1)

        matchup_rows.append({
            "team": home_team,
            "opp_team": away_team,
            "opponent": f"vs {away_team}",
            "implied_pts": home_implied,
            "game_status": status,
            "game_score": score_str,
        })
        matchup_rows.append({
            "team": away_team,
            "opp_team": home_team,
            "opponent": f"@ {home_team}",
            "implied_pts": away_implied,
            "game_status": status,
            "game_score": score_str,
        })

    return matchup_rows, final_games_count, int(week_games.height)


def count_opportunities(pbp: pl.DataFrame) -> list[tuple]:
    """(player, team, week, inside-5, red-zone, end-zone targets, total, TDs) for carries and targets."""
    plays = pbp.filter(
        (pl.col("season_type") == "REG")
        & (pl.col("play_type").is_in(["run", "pass"]))
        & (pl.col("two_point_attempt") == 0)
    ).with_columns(
        pl.when(pl.col("play_type") == "run")
          .then(pl.col("rusher_player_id"))
          .otherwise(pl.col("receiver_player_id"))
          .alias("player_id")
    ).filter(pl.col("player_id").is_not_null())
    return plays.group_by(["player_id", "posteam", "week"]).agg([
        (pl.col("yardline_100") <= 5).sum().alias("i5"),
        (pl.col("yardline_100") <= 20).sum().alias("rz"),
        (
            (pl.col("play_type") == "pass")
            & pl.col("air_yards").is_not_null()
            & (pl.col("yardline_100") - pl.col("air_yards") <= 0)
        ).sum().alias("ez"),
        pl.len().alias("opps"),
        ((pl.col("rush_touchdown") == 1) | (pl.col("pass_touchdown") == 1)).sum().alias("tds"),
    ]).rows()


def summarize_last_season(prev_pbp: pl.DataFrame | None) -> dict[str, tuple[list, list]]:
    """player_id -> (his counts, his teams' counts in the games he had a carry or target)."""
    if prev_pbp is None:
        return {}
    rows = count_opportunities(prev_pbp)
    team_week: dict[tuple, list] = {}
    for _, team, week, *v in rows:
        tot = team_week.setdefault((team, week), [0, 0, 0, 0])
        for j in range(4):
            tot[j] += v[j]
    out: dict[str, tuple[list, list]] = {}
    for pid, team, week, *v in rows:
        own, tm = out.setdefault(pid, ([0, 0, 0, 0], [0, 0, 0, 0]))
        for j in range(4):
            own[j] += v[j]
            tm[j] += team_week[(team, week)][j]
    return out


def get_depth_tiers(depth_charts: pl.DataFrame | None, before_date: str) -> dict[str, int]:
    """player_id -> depth tier (1 = starter) from the last depth chart published before the week's first game day."""
    if depth_charts is None:
        return {}
    dc = depth_charts.filter(
        (pl.col("dt") < before_date)
        & pl.col("pos_abb").is_in(["RB", "WR", "TE", "QB"])
        & pl.col("gsis_id").is_not_null()
    )
    if dc.height == 0:
        return {}
    dc = dc.filter(pl.col("dt") == dc["dt"].max())
    tiers: dict[str, int] = {}
    for pid, pos, rank in dc.select(["gsis_id", "pos_abb", "pos_rank"]).rows():
        # Three receivers start, so WR ranks 1-3 are tier 1 and 4-5 are tier 2
        tier = (1 if rank <= 3 else 2 if rank <= 5 else 3) if pos == "WR" else min(int(rank), 4)
        tiers[pid] = min(tiers.get(pid, 4), tier)
    return tiers


def project_early_week(
    reg_sched: pl.DataFrame,
    pbp: pl.DataFrame,
    week_roster: pl.DataFrame,
    injuries_df: pl.DataFrame | None,
    target_week: int,
    last_season: dict,
    depth_charts: pl.DataFrame | None,
) -> tuple[list[dict], int, int]:
    """Weeks 1-5 projections, before five games of usage exist. Uses only information from before the week."""
    out_ids = get_inactive_player_ids(injuries_df, target_week)
    actual_td_map = get_actual_week_tds(pbp, target_week)
    matchup_rows, games_final, games_total = build_matchup_rows(reg_sched, target_week)
    games = {m["team"]: m for m in matchup_rows}
    first_day = str(reg_sched.filter(pl.col("week") == target_week)["gameday"].min())
    tiers = get_depth_tiers(depth_charts, first_day)
    if not tiers:
        print(f"WARNING: no depth chart found for Week {target_week}; everyone is treated as a deep reserve.")

    team_now: dict[str, list] = {}
    player_now: dict[tuple, list] = {}
    team_games: dict[str, set] = {}
    for pid, team, week, *v in count_opportunities(pbp.filter(pl.col("week") < target_week)):
        tot = team_now.setdefault(team, [0, 0, 0, 0])
        own = player_now.setdefault((pid, team), [0, 0, 0, 0, 0])
        team_games.setdefault(team, set()).add(week)
        for j in range(4):
            tot[j] += v[j]
        for j in range(5):
            own[j] += v[j]

    weights = (WEIGHTS["inside_5_share"], WEIGHTS["rz_opp_share"], WEIGHTS["ez_target_share"], WEIGHTS["total_opp_share"])
    pool = []
    share_sum: dict[str, float] = {}
    for row in week_roster.iter_rows(named=True):
        pid, team, pos = row["player_id"], row["team"], row["position"]
        if pos not in EARLY_CALIBRATION or team not in games or pid in out_ids or row["status"] in OFF_ROSTER_STATUSES:
            continue
        own_prev, team_prev = last_season.get(pid, ([0] * 4, [0] * 4))
        depth_share = DEPTH_SHARE_PRIOR[(pos, tiers.get(pid, 4))]
        own, tot = player_now.get((pid, team), [0] * 5), team_now.get(team, [0] * 4)
        shares = []
        for j in range(4):
            kd = EARLY_DEPTH_CHART_GAMES * EARLY_DEPTH_VOLUME[j]
            base = (own_prev[j] + kd * depth_share[j]) / (team_prev[j] + kd)
            kl = EARLY_LAST_SEASON_GAMES * EARLY_TEAM_VOLUME[j]
            shares.append((own[j] + kl * base) / (tot[j] + kl))
        weighted = sum(w * s for w, s in zip(weights, shares))
        share_sum[team] = share_sum.get(team, 0.0) + weighted
        pool.append((row, shares, weighted, own))

    records = []
    for row, shares, weighted, own in pool:
        if shares[3] < EARLY_MIN_OPP_SHARE:
            continue
        team, pid = row["team"], row["player_id"]
        game = games[team]
        raw = (
            game["implied_pts"] / 7.0
            * weighted / max(share_sum[team], MIN_ACTIVE_SHARE_SUM)
            * SKILL_TD_ALLOCATION
        )
        prob = calibrate_prob(raw, row["position"], EARLY_CALIBRATION)
        is_final = game["game_status"] == "Final"
        actual_tds = int(actual_td_map.get(pid, 0)) if is_final else 0
        records.append({
            "rank": 0,
            "week": target_week,
            "player_id": pid,
            "name": row["full_name"],
            "position": row["position"],
            "team": team,
            "opponent": game["opponent"],
            "game_status": game["game_status"],
            "game_score": game["game_score"],
            "actual_tds": actual_tds,
            "scored_td": is_final and actual_tds > 0,
            "headshot": row["headshot_url"] or "",
            "implied_team_pts": game["implied_pts"],
            "expected_tds": round(-math.log(1.0 - prob), 2),
            "attd_probability": round(prob * 100, 1),
            "prob_raw": prob,
            "fair_odds": prob_to_american_odds(prob),
            "metrics": {
                "inside_5_opps": own[0],
                "inside_5_share_pct": round(shares[0] * 100, 1),
                "rz_opps": own[1],
                "rz_share_pct": round(shares[1] * 100, 1),
                "ez_targets": own[2],
                "ez_share_pct": round(shares[2] * 100, 1),
                "matchup_mult": 1.0,  # Too few games to rate defenses; the Vegas line already covers it
                "recent_tds": own[4],
                "games_sampled": len(team_games.get(team, ())),
            },
        })
    records.sort(key=lambda r: (-r["prob_raw"], r["name"] or ""))
    for i, r in enumerate(records, start=1):
        r["rank"] = i
    return records, games_final, games_total


def project_single_week(
    reg_sched: pl.DataFrame,
    pbp: pl.DataFrame,
    roster_info: pl.DataFrame,
    injuries_df: pl.DataFrame | None,
    target_week: int,
) -> tuple[list[dict], int, int]:
    """Generate leak-free projections for target_week + attach actual results if played."""
    inactive_ids = get_inactive_player_ids(injuries_df, target_week)
    actual_td_map = get_actual_week_tds(pbp, target_week)

    matchup_rows, final_games_count, total_games = build_matchup_rows(reg_sched, target_week)
    matchups_df = pl.DataFrame(matchup_rows)

    hist_pbp = pbp.filter(
        (pl.col("season_type") == "REG")
        & (pl.col("week") < target_week)
        & (pl.col("play_type").is_in(["run", "pass"]))
        & (pl.col("two_point_attempt") == 0)
    )

    def_rz = (
        hist_pbp.filter(pl.col("yardline_100") <= 20)
        .group_by("defteam")
        .agg([
            pl.col("rush_touchdown").sum().alias("def_rz_rush_tds"),
            pl.col("pass_touchdown").sum().alias("def_rz_pass_tds"),
            pl.col("week").n_unique().alias("def_games"),
        ])
        .with_columns([
            (pl.col("def_rz_rush_tds") / pl.col("def_games").clip(lower_bound=1)).alias("rush_td_pg"),
            (pl.col("def_rz_pass_tds") / pl.col("def_games").clip(lower_bound=1)).alias("pass_td_pg"),
        ])
    )
    avg_rush_td = float(def_rz["rush_td_pg"].mean() or 0.8)
    avg_pass_td = float(def_rz["pass_td_pg"].mean() or 1.4)

    # Shrink each defense toward league average (few games = noisy), then dampen: Vegas implied
    # points already include opponent quality, so applying the full signal double-counts it.
    def_rz = def_rz.with_columns([
        (
            (pl.col("def_rz_rush_tds") + DEF_PRIOR_GAMES * avg_rush_td)
            / (pl.col("def_games") + DEF_PRIOR_GAMES)
            / avg_rush_td
        ).alias("def_rush_raw"),
        (
            (pl.col("def_rz_pass_tds") + DEF_PRIOR_GAMES * avg_pass_td)
            / (pl.col("def_games") + DEF_PRIOR_GAMES)
            / avg_pass_td
        ).alias("def_pass_raw"),
    ]).with_columns([
        (1.0 + MATCHUP_WEIGHT * (pl.col("def_rush_raw") - 1.0))
        .clip(MATCHUP_CLIP[0], MATCHUP_CLIP[1]).alias("def_rush_mult"),
        (1.0 + MATCHUP_WEIGHT * (pl.col("def_pass_raw") - 1.0))
        .clip(MATCHUP_CLIP[0], MATCHUP_CLIP[1]).alias("def_pass_mult"),
    ]).select(["defteam", "def_rush_mult", "def_pass_mult"])

    team_weeks = (
        hist_pbp.select(["posteam", "week"])
        .unique()
        .sort(["posteam", "week"], descending=[False, True])
        .with_columns(
            pl.col("week").rank("dense", descending=True).over("posteam").alias("games_ago")
        )
        .filter(pl.col("games_ago") <= ROLLING_GAMES)
    )

    recent_pbp = hist_pbp.join(team_weeks, on=["posteam", "week"], how="inner")

    plays = recent_pbp.with_columns([
        pl.when(pl.col("play_type") == "run")
          .then(pl.col("rusher_player_id"))
          .otherwise(pl.col("receiver_player_id"))
          .alias("player_id"),
        pl.when(pl.col("play_type") == "run")
          .then(pl.col("rusher_player_name"))
          .otherwise(pl.col("receiver_player_name"))
          .alias("player_name"),
        (pl.col("yardline_100") <= 20).cast(pl.Int32).alias("is_rz"),
        (pl.col("yardline_100") <= 5).cast(pl.Int32).alias("is_i5"),
        (
            (pl.col("play_type") == "pass")
            & ((pl.col("yardline_100") - pl.col("air_yards").fill_null(99)) <= 0)
        ).cast(pl.Int32).alias("is_ez_target"),
        (
            (pl.col("rush_touchdown") == 1) | (pl.col("pass_touchdown") == 1)
        ).cast(pl.Int32).alias("is_td"),
    ]).filter(pl.col("player_id").is_not_null())

    team_totals = plays.group_by("posteam").agg([
        pl.len().alias("team_opps"),
        pl.col("is_rz").sum().alias("team_rz_opps"),
        pl.col("is_i5").sum().alias("team_i5_opps"),
        pl.col("is_ez_target").sum().alias("team_ez_targets"),
        pl.col("week").n_unique().alias("games_played"),
    ])

    player_totals = plays.group_by(["player_id", "posteam"]).agg([
        pl.col("player_name").last().alias("short_name"),
        pl.len().alias("opps"),
        pl.col("is_rz").sum().alias("rz_opps"),
        pl.col("is_i5").sum().alias("i5_opps"),
        pl.col("is_ez_target").sum().alias("ez_targets"),
        pl.col("is_td").sum().alias("tds_scored"),
    ])

    df = (
        player_totals
        .join(team_totals, on="posteam", how="inner")
        .join(roster_info, on="player_id", how="left")
        .join(matchups_df, left_on="posteam", right_on="team", how="inner")
        .join(def_rz, left_on="opp_team", right_on="defteam", how="left")
        .filter(
            (pl.col("opps") >= MIN_OPPS_FILTER)
            & (pl.col("position").is_in(["RB", "WR", "TE", "QB"]))
            & (~pl.col("player_id").is_in(list(inactive_ids)))
            & (~pl.col("status").fill_null("ACT").is_in(["RES", "INA", "PUP", "NFI", "SUS"]))
        )
    )

    df = df.with_columns([
        (pl.col("i5_opps") / (pl.col("team_i5_opps") + SHRINKAGE["inside_5"])).alias("inside_5_share"),
        (pl.col("rz_opps") / (pl.col("team_rz_opps") + SHRINKAGE["rz_opp"])).alias("rz_opp_share"),
        (pl.col("ez_targets") / (pl.col("team_ez_targets") + SHRINKAGE["ez_target"])).alias("ez_target_share"),
        (pl.col("opps") / (pl.col("team_opps") + SHRINKAGE["total_opp"])).alias("total_opp_share"),
        (pl.col("implied_pts") / 7.0).alias("expected_team_tds"),
    ])

    df = df.with_columns([
        (
            pl.col("inside_5_share") * WEIGHTS["inside_5_share"]
            + pl.col("rz_opp_share") * WEIGHTS["rz_opp_share"]
            + pl.col("ez_target_share") * WEIGHTS["ez_target_share"]
            + pl.col("total_opp_share") * WEIGHTS["total_opp_share"]
        ).alias("raw_weighted_share")
    ])

    # Thin red-zone evidence -> lean on what a player at this position with this much total
    # volume typically gets. Weight on the player's own share = rz_opps / (rz_opps + K).
    pos_prior = df.group_by("position").agg(
        (pl.col("raw_weighted_share").sum() / pl.col("total_opp_share").sum()).alias("pos_share_ratio")
    )
    df = df.join(pos_prior, on="position", how="left").with_columns([
        (pl.col("rz_opps") / (pl.col("rz_opps") + SHARE_PRIOR_K)).alias("evidence_w")
    ]).with_columns([
        (
            pl.col("evidence_w") * pl.col("raw_weighted_share")
            + (1.0 - pl.col("evidence_w")) * pl.col("total_opp_share") * pl.col("pos_share_ratio")
        ).alias("raw_weighted_share")
    ])

    team_active_share = df.group_by("posteam").agg(
        pl.col("raw_weighted_share").sum().alias("active_share_sum")
    )
    df = df.join(team_active_share, on="posteam", how="inner").with_columns([
        (
            pl.col("raw_weighted_share")
            / pl.col("active_share_sum").clip(lower_bound=MIN_ACTIVE_SHARE_SUM)
            * SKILL_TD_ALLOCATION
        ).alias("norm_td_share"),
        pl.when(pl.col("position").is_in(["RB", "QB"]))
          .then(pl.col("def_rush_mult").fill_null(1.0))
          .otherwise(pl.col("def_pass_mult").fill_null(1.0))
          .alias("matchup_mult"),
    ])

    df = df.with_columns([
        (
            pl.col("expected_team_tds")
            * pl.col("norm_td_share")
            * pl.col("matchup_mult")
            * XTD_CALIBRATION_MULT
        ).alias("raw_expected_tds")
    ])
    df = df.with_columns(
        pl.Series(
            "attd_prob",
            [calibrate_prob(x, pos) for x, pos in zip(df["raw_expected_tds"].to_list(), df["position"].to_list())],
            dtype=pl.Float64,
        )
    ).with_columns([
        # Keep the displayed expected TDs consistent with the calibrated probability
        (-(1.0 - pl.col("attd_prob")).log()).alias("expected_tds")
    ]).sort("attd_prob", descending=True)

    records = []
    for idx, row in enumerate(df.iter_rows(named=True), start=1):
        prob = float(row["attd_prob"])
        pid = row["player_id"]
        is_final = row["game_status"] == "Final"
        actual_tds = int(actual_td_map.get(pid, 0)) if is_final else 0

        records.append({
            "rank": idx,
            "week": target_week,
            "player_id": pid,
            "name": row["full_name"] or row["short_name"],
            "position": row["position"],
            "team": row["posteam"],
            "opponent": row["opponent"],
            "game_status": row["game_status"],
            "game_score": row["game_score"],
            "actual_tds": actual_tds,
            "scored_td": is_final and actual_tds > 0,
            "headshot": row["headshot_url"] or "",
            "implied_team_pts": row["implied_pts"],
            "expected_tds": round(float(row["expected_tds"]), 2),
            "attd_probability": round(prob * 100, 1),
            "prob_raw": prob,
            "fair_odds": prob_to_american_odds(prob),
            "metrics": {
                "inside_5_opps": int(row["i5_opps"]),
                "inside_5_share_pct": round(float(row["inside_5_share"]) * 100, 1),
                "rz_opps": int(row["rz_opps"]),
                "rz_share_pct": round(float(row["rz_opp_share"]) * 100, 1),
                "ez_targets": int(row["ez_targets"]),
                "ez_share_pct": round(float(row["ez_target_share"]) * 100, 1),
                "matchup_mult": round(float(row["matchup_mult"]), 2),
                "recent_tds": int(row["tds_scored"]),
                "games_sampled": int(row["games_played"]),
            },
        })

    return records, final_games_count, total_games


def _norm_name(name: str) -> str:
    return " ".join((name or "").lower().replace(".", "").replace("'", "").split())


def load_picks_archive(path: str = PICKS_ARCHIVE_PATH) -> dict:
    try:
        with open(path, encoding="utf-8") as f:
            data = json.load(f)
        archive = data if isinstance(data, dict) else {}
    except (FileNotFoundError, json.JSONDecodeError):
        archive = {}
    for week, entry in RECOVERED_ARCHIVE.items():
        archive.setdefault(week, json.loads(json.dumps(entry)))  # restore recovered weeks if absent
    return archive


def archive_key(week: int) -> str:
    """Week numbers repeat every year, so seasons after the first get their own keys ("2027-1")."""
    return str(week) if SEASON == ARCHIVE_BASE_SEASON else f"{SEASON}-{week}"


def update_picks_archive(archive: dict, target_week: int, top10: list[dict], games_final: int,
                         model_version: str, path: str = PICKS_ARCHIVE_PATH) -> dict:
    """Keep a permanent record of the Top 10 the site published for each week.

    Probabilities for a week use only earlier weeks' data, so refreshing them while no game has gone
    final (line moves, injury reports) is leak-free. Once the first game of the week is final the
    entry is locked and never touched again.
    """
    key = archive_key(target_week)
    entry = archive.get(key)
    if entry and entry.get("locked"):
        return archive

    picks = [
        {
            "rank": r.get("rank"),
            "player_id": r.get("player_id"),
            "name": r.get("name"),
            "team": r.get("team"),
            "position": r.get("position"),
            "opponent": r.get("opponent"),
            "prob": r.get("attd_probability"),
            "fair_odds": r.get("fair_odds"),
        }
        for r in top10
    ]
    if games_final == 0:
        archive[key] = {"model_version": model_version, "captured_at": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC"),
                        "locked": False, "picks": picks}
    elif entry:
        entry["locked"] = True  # first game went final: freeze what was shown right before it
    else:
        # First time we ever see this week and games are already final: record it, but say so.
        archive[key] = {"model_version": model_version, "captured_at": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC"),
                        "locked": True, "captured_after_kickoff": True, "picks": picks}

    with open(path, "w", encoding="utf-8") as f:
        json.dump(archive, f, indent=2)
    return archive


def write_backtest_rows(rows: list[dict], path: str = BACKTEST_ROWS_PATH) -> None:
    """Persist every graded walk-forward prediction so weights/calibration can be fitted on history."""
    if not rows:
        return
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)


def compute_accuracy_tracker(
    reg_sched: pl.DataFrame,
    pbp: pl.DataFrame,
    roster_info: pl.DataFrame,
    injuries_df: pl.DataFrame | None,
    current_week: int,
    archive: dict | None = None,
    weekly_rosters: pl.DataFrame | None = None,
    last_season: dict | None = None,
    depth_charts: pl.DataFrame | None = None,
) -> dict:
    """Walk-forward backtest across completed weeks to measure calibration and Top 10 hit rate."""
    eval_weeks = list(range(BACKTEST_START_WEEK, current_week + 1))
    all_final_preds = []
    weekly_summary = []
    backtest_rows = []
    voided_total = 0
    fallback_weeks = []

    for w in eval_weeks:
        # Completed weeks use that week's own roster; a week still in progress uses the live roster.
        wk_games = reg_sched.filter(pl.col("week") == w)
        week_done = wk_games["result"].null_count() == 0
        statuses = get_week_statuses(weekly_rosters, w)
        as_of = week_done and bool(statuses)
        if week_done and not as_of:
            fallback_weeks.append(w)
        if w < ROLLING_START_WEEK:
            recs, n_final, n_total = project_early_week(
                reg_sched, pbp, early_roster(roster_info, weekly_rosters, w, as_of), injuries_df, w,
                last_season or {}, depth_charts,
            )
        else:
            week_roster = roster_as_of_week(roster_info, statuses) if as_of else roster_info
            recs, n_final, n_total = project_single_week(
                reg_sched, pbp, week_roster.drop("team"), injuries_df, w
            )
        if n_final == 0:
            continue
        # A week still in progress is shown in the weekly log but kept OUT of every aggregate stat,
        # otherwise early kickoffs (a biased subset) would move the calibration numbers mid-week.
        complete = n_final == n_total

        # Gameday inactives never took the field: void them (as sportsbooks do), don't call them misses.
        for r in recs:
            r["voided"] = r["game_status"] == "Final" and statuses.get(r["player_id"]) == "INA"
        final_recs = [r for r in recs if r["game_status"] == "Final" and not r["voided"]]
        top10_final = [r for r in recs[:10] if r["game_status"] == "Final" and not r["voided"]]
        top10_hits = sum(1 for r in top10_final if r["scored_td"])
        rerun_players = [
            {
                "rank": r["rank"],
                "name": r["name"],
                "team": r["team"],
                "position": r["position"],
                "prob": r["attd_probability"],
                "actual_tds": r["actual_tds"],
                "scored_td": r["scored_td"],
            }
            for r in top10_final
        ]

        # If this week's Top 10 was published (archived), show THOSE picks with their real outcomes.
        # Otherwise fall back to what today's model would have picked, and label it as a re-run.
        published = (archive or {}).get(archive_key(w))
        shown_players, source = rerun_players, "rerun"
        if published:
            by_name = {(_norm_name(r["name"]), r["team"]): r for r in recs}
            by_name_only = {_norm_name(r["name"]): r for r in recs}
            shown_players = []
            for pick in published.get("picks", []):
                rec = by_name.get((_norm_name(pick["name"]), pick.get("team"))) or by_name_only.get(_norm_name(pick["name"]))
                if rec is None or rec["game_status"] != "Final" or rec["voided"]:
                    continue  # game not final yet, or player not in the graded pool: not counted either way
                shown_players.append({
                    "rank": pick["rank"],
                    "name": pick["name"],
                    "team": pick.get("team") or rec["team"],
                    "position": pick.get("position") or rec["position"],
                    "prob": pick.get("prob"),
                    "actual_tds": rec["actual_tds"],
                    "scored_td": rec["scored_td"],
                })
            source = "published"
        shown_hits = sum(1 for p in shown_players if p["scored_td"])

        weekly_summary.append({
            "week": w,
            "games_final": n_final,
            "games_total": n_total,
            "complete": complete,
            "source": source,
            "top10_evaluated": len(shown_players),
            "top10_hits": shown_hits,
            "top10_hit_rate_pct": round((shown_hits / max(1, len(shown_players))) * 100, 1),
            "top10_players": shown_players,
            "rerun_top10_evaluated": len(rerun_players),
            "rerun_top10_hits": top10_hits,
        })
        if complete:
            voided_total += sum(1 for r in recs if r["voided"])
            all_final_preds.extend(final_recs)
            for r in final_recs:
                backtest_rows.append({
                    "week": w,
                    "player_id": r["player_id"],
                    "name": r["name"],
                    "position": r["position"],
                    "team": r["team"],
                    "prob": round(r["prob_raw"], 5),
                    "expected_tds": r["expected_tds"],
                    "implied_team_pts": r["implied_team_pts"],
                    "i5_opps": r["metrics"]["inside_5_opps"],
                    "rz_opps": r["metrics"]["rz_opps"],
                    "ez_targets": r["metrics"]["ez_targets"],
                    "i5_share_pct": r["metrics"]["inside_5_share_pct"],
                    "rz_share_pct": r["metrics"]["rz_share_pct"],
                    "matchup_mult": r["metrics"]["matchup_mult"],
                    "actual_tds": r["actual_tds"],
                    "scored": 1 if r["scored_td"] else 0,
                })

    if fallback_weeks:
        print(f"WARNING: no weekly roster data for Weeks {fallback_weeks}; graded with today's roster status.")
    write_backtest_rows(backtest_rows)
    complete_weeks = [w for w in weekly_summary if w["complete"]]

    total_samples = len(all_final_preds)
    brier_score = (
        sum(((r["prob_raw"] - (1.0 if r["scored_td"] else 0.0)) ** 2) for r in all_final_preds) / total_samples
        if total_samples > 0 else 0.0
    )

    # Brier skill: a forecast that just says "everyone scores at the base rate" is the bar to beat.
    base_rate = (sum(1 for r in all_final_preds if r["scored_td"]) / total_samples) if total_samples else 0.0
    brier_ref = base_rate * (1.0 - base_rate)
    brier_skill = (1.0 - brier_score / brier_ref) if brier_ref > 0 else 0.0

    total_top10_eval = sum(w["rerun_top10_evaluated"] for w in complete_weeks)
    total_top10_hits = sum(w["rerun_top10_hits"] for w in complete_weeks)
    pub_weeks = [w for w in complete_weeks if w["source"] == "published"]
    pub_eval = sum(w["top10_evaluated"] for w in pub_weeks)
    pub_hits = sum(w["top10_hits"] for w in pub_weeks)
    published_record = {
        "weeks": [w["week"] for w in pub_weeks],
        "evaluated": pub_eval,
        "hits": pub_hits,
        "hit_rate_pct": round(100 * pub_hits / pub_eval, 1) if pub_eval else None,
    }
    top10_overall_pct = round((total_top10_hits / max(1, total_top10_eval)) * 100, 1)

    buckets_spec = [
        ("60%+", 0.60, 1.01),
        ("45% – 59%", 0.45, 0.60),
        ("30% – 44%", 0.30, 0.45),
        ("15% – 29%", 0.15, 0.30),
        ("< 15%", 0.00, 0.15),
    ]
    calibration = []
    for label, low, high in buckets_spec:
        grp = [r for r in all_final_preds if low <= r["prob_raw"] < high]
        if grp:
            pred_avg = (sum(r["prob_raw"] for r in grp) / len(grp)) * 100
            actual_avg = (sum(1 for r in grp if r["scored_td"]) / len(grp)) * 100
            diff = actual_avg - pred_avg
            calibration.append({
                "tier": label,
                "samples": len(grp),
                "predicted_pct": round(pred_avg, 1),
                "actual_pct": round(actual_avg, 1),
                "edge_diff_pct": round(diff, 1),
            })

    by_position = []
    for pos in ["RB", "WR", "TE", "QB"]:
        grp = [r for r in all_final_preds if r["position"] == pos]
        if grp:
            pred_avg = (sum(r["prob_raw"] for r in grp) / len(grp)) * 100
            actual_avg = (sum(1 for r in grp if r["scored_td"]) / len(grp)) * 100
            by_position.append({
                "position": pos,
                "samples": len(grp),
                "predicted_pct": round(pred_avg, 1),
                "actual_pct": round(actual_avg, 1),
                "diff_pct": round(actual_avg - pred_avg, 1),
            })

    return {
        "evaluated_weeks": [w["week"] for w in complete_weeks],
        "total_predictions_graded": total_samples,
        "voided_inactive": voided_total,
        "roster_fallback_weeks": fallback_weeks,
        "brier_score": round(brier_score, 4),
        "published_record": published_record,
        "base_rate_pct": round(base_rate * 100, 1),
        "brier_baseline": round(brier_ref, 4),
        "brier_skill_pct": round(brier_skill * 100, 1),
        "top10_hits": total_top10_hits,
        "top10_evaluated": total_top10_eval,
        "top10_hit_rate_pct": top10_overall_pct,
        "calibration_tiers": calibration,
        "by_position": by_position,
        "weekly_log": list(reversed(weekly_summary)),
    }


def build_report(season: int = SEASON, target_week: int | None = None):
    print(f"Loading {season} schedules, play-by-play, rosters, and injuries via nflreadpy...")
    schedules = nfl.load_schedules(seasons=[season])
    prev_pbp = nfl.load_pbp(seasons=[season - 1])
    try:
        pbp = nfl.load_pbp(seasons=[season])
    except Exception as e:
        print(f"Note: No {season} play-by-play yet ({e}); treating the season as not started.")
        pbp = prev_pbp.clear()
    try:
        depth_charts = nfl.load_depth_charts(seasons=[season])
    except Exception as e:
        print(f"Note: Depth charts unavailable ({e}).")
        depth_charts = None
    last_season = summarize_last_season(prev_pbp)
    rosters = nfl.load_rosters(seasons=[season])

    try:
        injuries_df = nfl.load_injuries(seasons=[season])
    except Exception as e:
        print(f"Note: Injury feed unavailable ({e}); proceeding with active rosters.")
        injuries_df = None

    try:
        weekly_rosters = nfl.load_rosters_weekly(seasons=[season])
    except Exception as e:
        print(f"Note: Weekly rosters unavailable ({e}); past weeks will use today's roster status.")
        weekly_rosters = None

    reg_sched = schedules.filter(pl.col("game_type") == "REG")
    if target_week is None:
        unplayed = reg_sched.filter(pl.col("result").is_null())
        target_week = int(unplayed["week"].min()) if unplayed.height > 0 else int(reg_sched["week"].max())

    roster_info = (
        rosters.select(["gsis_id", "full_name", "position", "headshot_url", "status", "team"])
        .unique(subset=["gsis_id"])
        .rename({"gsis_id": "player_id"})
    )

    print(f"Generating Week {target_week} projections + running walk-forward accuracy tracker (Weeks {BACKTEST_START_WEEK}-{target_week})...")
    if target_week < ROLLING_START_WEEK:
        records, final_games_count, total_games_count = project_early_week(
            reg_sched, pbp, roster_info, injuries_df, target_week, last_season, depth_charts
        )
    else:
        records, final_games_count, total_games_count = project_single_week(
            reg_sched, pbp, roster_info.drop("team"), injuries_df, target_week
        )
    model_version = "V7 (Early-season engine for Weeks 1-5 + V6 calibration)"
    archive = update_picks_archive(
        load_picks_archive(), target_week, records[:10], final_games_count, model_version
    )
    accuracy_report = compute_accuracy_tracker(
        reg_sched, pbp, roster_info, injuries_df, target_week, archive, weekly_rosters, last_season, depth_charts
    )

    for r in records:
        r.pop("prob_raw", None)

    output = {
        "title": "Fields' Field Report",
        "model_version": model_version,
        "season": season,
        "week": target_week,
        "games_final": final_games_count,
        "games_total": total_games_count,
        "rolling_window_games": ROLLING_GAMES,
        "generated_at": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC"),
        "accuracy": accuracy_report,
        "top_10": records[:10],
        "all_players": records,
    }

    with open("predictions.json", "w", encoding="utf-8") as f:
        json.dump(output, f, indent=2)

    print(f"\nSaved {len(records)} projections + {accuracy_report['total_predictions_graded']} graded historical predictions to predictions.json!")
    print(
        f"Top 10 Season Hit Rate (Weeks {BACKTEST_START_WEEK}-{target_week}): "
        f"{accuracy_report['top10_hits']}/{accuracy_report['top10_evaluated']} ({accuracy_report['top10_hit_rate_pct']}%) | "
        f"Brier Score: {accuracy_report['brier_score']} "
        f"(base-rate baseline {accuracy_report['brier_baseline']}, skill {accuracy_report['brier_skill_pct']:+.1f}%)"
    )
    for tier in accuracy_report["calibration_tiers"]:
        print(
            f"  Tier {tier['tier']:<10} | Samples: {tier['samples']:4d} | "
            f"Predicted: {tier['predicted_pct']:4.1f}% vs Actual: {tier['actual_pct']:4.1f}% ({tier['edge_diff_pct']:+5.1f}%)"
        )


if __name__ == "__main__":
    build_report()