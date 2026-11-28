import json
from datetime import datetime, timezone
import polars as pl
import nflreadpy as nfl

# ==========================================
# FIELDS' FIELD REPORT - V2.1 ENGINE CONFIG
# ==========================================
SEASON = 2026
ROLLING_GAMES = 5        # Lookback window for recent usage
MIN_OPPS_FILTER = 4      # Minimum recent opportunities to qualify

# Shrinkage priors (pseudo-opportunities added to denominator to tame small samples)
SHRINKAGE = {
    "inside_5": 6.0,
    "rz_opp": 12.0,
    "ez_target": 8.0,
    "total_opp": 25.0,
}

# Feature weights for estimating a player's share of team TDs
WEIGHTS = {
    "inside_5_share": 0.40,
    "rz_opp_share": 0.30,
    "ez_target_share": 0.15,
    "total_opp_share": 0.15,
}


def prob_to_american_odds(prob: float) -> str:
    """Convert win/TD probability (0-1) into fair American odds string."""
    prob = max(0.01, min(0.99, prob))
    if prob >= 0.50:
        odds = -round((prob / (1 - prob)) * 100)
        return f"{odds}"
    else:
        odds = round(((1 - prob) / prob) * 100)
        return f"+{odds}"


def get_inactive_player_ids(season: int, target_week: int) -> set[str]:
    """Pull injury reports for target_week and return IDs ruled Out / Doubtful."""
    try:
        injuries = nfl.load_injuries(seasons=[season])
        week_inj = injuries.filter(
            (pl.col("week") == target_week)
            & (pl.col("report_status").is_in(["Out", "Doubtful"]))
        )
        inactive_ids = set(week_inj["gsis_id"].drop_nulls().to_list())
        print(f"Injury report loaded: {len(inactive_ids)} players flagged Out/Doubtful for Week {target_week}.")
        return inactive_ids
    except Exception as e:
        print(f"Note: Injury feed unavailable ({e}); proceeding with active rosters.")
        return set()


def get_actual_week_tds(pbp: pl.DataFrame, target_week: int) -> dict[str, int]:
    """Count rushing, receiving, and touchdown return TDs scored in target_week."""
    week_pbp = pbp.filter(
        (pl.col("season_type") == "REG")
        & (pl.col("week") == target_week)
        & (pl.col("touchdown") == 1)
    )

    td_rows = []
    for row in week_pbp.iter_rows(named=True):
        scorer_id = None
        if row.get("rush_touchdown") == 1:
            scorer_id = row.get("rusher_player_id")
        elif row.get("pass_touchdown") == 1:
            scorer_id = row.get("receiver_player_id")
        elif row.get("return_touchdown") == 1:
            scorer_id = row.get("td_player_id") or row.get("kickoff_return_player_id") or row.get("punt_return_player_id")

        if scorer_id:
            td_rows.append(scorer_id)

    counts: dict[str, int] = {}
    for pid in td_rows:
        counts[pid] = counts.get(pid, 0) + 1
    return counts


def build_report(season: int = SEASON, target_week: int | None = None):
    print(f"Loading {season} schedules, play-by-play, and rosters via nflreadpy...")
    schedules = nfl.load_schedules(seasons=[season])
    pbp = nfl.load_pbp(seasons=[season])
    rosters = nfl.load_rosters(seasons=[season])

    # 1. Determine active slate week automatically if not provided
    reg_sched = schedules.filter(pl.col("game_type") == "REG")
    if target_week is None:
        unplayed = reg_sched.filter(pl.col("result").is_null())
        target_week = int(unplayed["week"].min()) if unplayed.height > 0 else int(reg_sched["week"].max())

    print(f"Generating Fields' Field Report V2.1 for Season {season}, Week {target_week}...")
    inactive_ids = get_inactive_player_ids(season, target_week)
    actual_td_map = get_actual_week_tds(pbp, target_week)

    # 2. Extract Matchup Info, Vegas Implied Totals, and Played/Final Status for target_week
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

    matchups_df = pl.DataFrame(matchup_rows)

    # 3. Filter play-by-play strictly to completed weeks BEFORE target_week (no leakage)
    hist_pbp = pbp.filter(
        (pl.col("season_type") == "REG")
        & (pl.col("week") < target_week)
        & (pl.col("play_type").is_in(["run", "pass"]))
        & (pl.col("two_point_attempt") == 0)
    )

    # 4. Calculate Defensive Red-Zone TD Multipliers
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

    def_rz = def_rz.with_columns([
        (pl.col("rush_td_pg") / avg_rush_td).clip(0.80, 1.25).alias("def_rush_mult"),
        (pl.col("pass_td_pg") / avg_pass_td).clip(0.80, 1.25).alias("def_pass_mult"),
    ]).select(["defteam", "def_rush_mult", "def_pass_mult"])

    # 5. Rolling N-game window per offense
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

    roster_info = (
        rosters.select(["gsis_id", "full_name", "position", "headshot_url", "status"])
        .unique(subset=["gsis_id"])
        .rename({"gsis_id": "player_id"})
    )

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

    # 6. Shrinkage & Share Calculation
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

    team_active_share = df.group_by("posteam").agg(
        pl.col("raw_weighted_share").sum().alias("active_share_sum")
    )
    df = df.join(team_active_share, on="posteam", how="inner").with_columns([
        (pl.col("raw_weighted_share") / pl.col("active_share_sum").clip(lower_bound=0.35) * 0.92).alias("norm_td_share"),
        pl.when(pl.col("position").is_in(["RB", "QB"]))
          .then(pl.col("def_rush_mult").fill_null(1.0))
          .otherwise(pl.col("def_pass_mult").fill_null(1.0))
          .alias("matchup_mult"),
    ])

    # 7. Expected TDs & Poisson Probability
    df = df.with_columns([
        (pl.col("expected_team_tds") * pl.col("norm_td_share") * pl.col("matchup_mult")).alias("expected_tds")
    ]).with_columns([
        (1.0 - (-pl.col("expected_tds")).exp()).alias("attd_prob")
    ]).sort("attd_prob", descending=True)

    # 8. Export JSON with Played Status + Actual Week TD Counts
    records = []
    for idx, row in enumerate(df.iter_rows(named=True), start=1):
        prob = float(row["attd_prob"])
        pid = row["player_id"]
        is_final = row["game_status"] == "Final"
        actual_tds = int(actual_td_map.get(pid, 0)) if is_final else 0

        records.append({
            "rank": idx,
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

    output = {
        "title": "Fields' Field Report",
        "model_version": "V2.1 (Game Status + Actual TD Tracking)",
        "season": season,
        "week": target_week,
        "games_final": final_games_count,
        "games_total": int(week_games.height),
        "rolling_window_games": ROLLING_GAMES,
        "generated_at": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC"),
        "top_10": records[:10],
        "all_players": records,
    }

    with open("predictions.json", "w", encoding="utf-8") as f:
        json.dump(output, f, indent=2)

    print(f"\nSaved {len(records)} projections ({final_games_count}/{week_games.height} week games final) to predictions.json!")
    print(f"\n--- FIELDS' FIELD REPORT V2.1: WEEK {target_week} TOP 10 ANYTIME TD ---")
    for p in records[:10]:
        td_note = f" | TDs Scored: {p['actual_tds']}" if p["game_status"] == "Final" else ""
        print(
            f"#{p['rank']:2d} | {p['name']:<22} ({p['position']} - {p['team']} {p['opponent']:<6}) | "
            f"[{p['game_status']:<8}] | Prob: {p['attd_probability']:4.1f}% ({p['fair_odds']:>4}) | "
            f"xTD: {p['expected_tds']:.2f}{td_note}"
        )


if __name__ == "__main__":
    build_report()
