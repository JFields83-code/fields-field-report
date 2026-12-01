"""
Fields' Field Report - Posted-odds & ROI tracker (standard library only).

Workflow
--------
1. Before kickoff, add a row to odds_log.csv for each play you want to track:
       week, name, book, posted_odds, stake
   (posted_odds is the American price you could actually get, e.g. -150 or +120;
    stake defaults to 1 unit.)
2. After games finish, run build_predictions.py (refreshes predictions.json),
   then run:  python track_roi.py
3. The script
     - freezes the model probability on the row the first time it sees it
       (so later re-runs can never change what the model said pre-game),
     - settles the bet once the player's game is Final,
     - writes the settled result back into odds_log.csv (so history survives
       even after predictions.json rolls forward to the next week),
     - writes roi.json, which the Accuracy tab renders.

Settlement only works for players the script can still see: the current week's
full board, and any past week's Top 10 (that's all predictions.json keeps).
Rows you settle by hand (scored = 1 / 0 / void) are always respected.

Caveat: a player who is inactive for a Final game shows as 0 TDs here, but a
sportsbook would void that bet. Put "void" in the scored column to fix it.
"""

import argparse
import csv
import json
import sys
from datetime import datetime, timezone

FIELDS = ["week", "name", "team", "book", "posted_odds", "stake", "model_prob", "scored"]


def norm(name: str) -> str:
    return " ".join((name or "").lower().replace(".", "").replace("'", "").split())


def parse_odds(raw: str):
    """'-150' / '+120' / '120' -> int, or None if blank/invalid."""
    s = (raw or "").strip().replace("−", "-")
    if not s:
        return None
    try:
        val = int(float(s))
    except ValueError:
        return None
    return val if abs(val) >= 100 else None


def to_decimal(american: int) -> float:
    return 1 + american / 100 if american > 0 else 1 + 100 / abs(american)


def build_lookup(pred: dict, backtest_path: str | None = None) -> dict:
    """(week, normalized name) -> {team, prob, final, tds}. Prob is a 0-1 float.

    Sources, weakest to strongest: backtest_rows.csv (every player of every COMPLETE week, written by
    build_predictions.py), the weekly Top 10 log, then the current week's board. This is what lets a
    Week 12 bet on ANY player settle after the board has rolled over to Week 13.
    """
    lookup = {}
    if backtest_path:
        try:
            with open(backtest_path, newline="", encoding="utf-8") as f:
                for r in csv.DictReader(f):
                    lookup[(int(r["week"]), norm(r["name"]))] = {
                        "team": r.get("team", ""),
                        "prob": float(r["prob"]),
                        "final": True,
                        "tds": int(float(r.get("actual_tds") or 0)),
                    }
        except (FileNotFoundError, KeyError, ValueError):
            pass
    for w in pred.get("accuracy", {}).get("weekly_log", []):
        for p in w.get("top10_players", []):
            lookup[(int(w["week"]), norm(p["name"]))] = {
                "team": p.get("team", ""),
                "prob": p["prob"] / 100.0,
                "final": True,
                "tds": int(p.get("actual_tds", 0)),
            }
    cur = int(pred["week"])
    for p in pred.get("all_players", []):
        lookup[(cur, norm(p["name"]))] = {
            "team": p.get("team", ""),
            "prob": p["attd_probability"] / 100.0,
            "final": p.get("game_status") == "Final",
            "tds": int(p.get("actual_tds", 0)),
        }
    return lookup


def read_log(path: str) -> list[dict]:
    try:
        with open(path, newline="", encoding="utf-8") as f:
            rows = list(csv.DictReader(f))
    except FileNotFoundError:
        return []
    return [{k: (r.get(k) or "").strip() for k in FIELDS} for r in rows]


def write_log(path: str, rows: list[dict]) -> None:
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        w.writeheader()
        w.writerows(rows)


def settle(rows: list[dict], lookup: dict) -> list[dict]:
    bets = []
    for r in rows:
        odds = parse_odds(r["posted_odds"])
        if odds is None or not r["week"].isdigit() or not r["name"]:
            continue  # template row with no price yet, or malformed
        week = int(r["week"])
        info = lookup.get((week, norm(r["name"])))

        if info:
            if not r["team"]:
                r["team"] = info["team"]
            if not r["model_prob"]:
                r["model_prob"] = f"{info['prob']:.4f}"  # freeze pre-game probability
            if not r["scored"] and info["final"]:
                r["scored"] = "1" if info["tds"] > 0 else "0"

        try:
            stake = float(r["stake"]) if r["stake"] else 1.0
        except ValueError:
            stake = 1.0
        if stake <= 0:
            continue
        if not r["stake"]:
            r["stake"] = "1"

        dec = to_decimal(odds)
        implied = 1 / dec
        model_prob = float(r["model_prob"]) if r["model_prob"] else None
        status = {"1": "won", "0": "lost", "void": "void"}.get(r["scored"].lower(), "pending")

        profit = None
        if status == "won":
            profit = stake * (dec - 1)
        elif status == "lost":
            profit = -stake
        elif status == "void":
            profit = 0.0

        bets.append({
            "week": week,
            "name": r["name"],
            "team": r["team"],
            "book": r["book"],
            "posted_odds": odds,
            "stake": stake,
            "implied_prob": round(implied, 4),
            "model_prob": None if model_prob is None else round(model_prob, 4),
            "edge_pct": None if model_prob is None else round((model_prob - implied) * 100, 1),
            "status": status,
            "profit": None if profit is None else round(profit, 2),
        })
    return bets


def summarize(bets: list[dict]) -> dict:
    settled = [b for b in bets if b["status"] in ("won", "lost")]  # void = no action

    def agg(group: list[dict]) -> dict:
        staked = sum(b["stake"] for b in group)
        profit = sum(b["profit"] for b in group)
        wins = sum(1 for b in group if b["status"] == "won")
        with_model = [b for b in group if b["model_prob"] is not None]
        exp_profit = sum(
            b["stake"] * (b["model_prob"] * to_decimal(b["posted_odds"]) - 1) for b in with_model
        )
        return {
            "bets": len(group),
            "wins": wins,
            "hit_rate_pct": round(100 * wins / len(group), 1) if group else None,
            "avg_implied_pct": round(100 * sum(b["implied_prob"] for b in group) / len(group), 1) if group else None,
            "avg_model_pct": round(100 * sum(b["model_prob"] for b in with_model) / len(with_model), 1) if with_model else None,
            "staked": round(staked, 2),
            "profit": round(profit, 2),
            "roi_pct": round(100 * profit / staked, 1) if staked else None,
            "model_expected_roi_pct": round(100 * exp_profit / sum(b["stake"] for b in with_model), 1)
            if with_model else None,
        }

    positive = [b for b in settled if b["edge_pct"] is not None and b["edge_pct"] > 0]
    negative = [b for b in settled if b["edge_pct"] is not None and b["edge_pct"] <= 0]
    return {
        "overall": agg(settled) if settled else None,
        "model_says_value": agg(positive) if positive else None,
        "model_says_no_value": agg(negative) if negative else None,
        "pending": sum(1 for b in bets if b["status"] == "pending"),
        "voided": sum(1 for b in bets if b["status"] == "void"),
    }


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--predictions", default="predictions.json")
    ap.add_argument("--odds", default="odds_log.csv")
    ap.add_argument("--out", default="roi.json")
    ap.add_argument("--backtest", default="backtest_rows.csv")
    args = ap.parse_args()

    with open(args.predictions, encoding="utf-8") as f:
        pred = json.load(f)

    rows = read_log(args.odds)
    bets = settle(rows, build_lookup(pred, args.backtest))
    write_log(args.odds, rows)

    out = {
        "generated_at": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC"),
        "summary": summarize(bets),
        "bets": sorted(bets, key=lambda b: (-b["week"], b["name"])),
    }
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)

    s = out["summary"]
    o = s["overall"]
    print(f"{len(bets)} priced bets | {s['pending']} pending | {s['voided']} void")
    if o:
        print(
            f"Settled {o['bets']}: {o['wins']} wins ({o['hit_rate_pct']}%) vs {o['avg_implied_pct']}% break-even | "
            f"profit {o['profit']:+.2f}u on {o['staked']:.2f}u staked = ROI {o['roi_pct']:+.1f}%"
        )
    else:
        print("Nothing settled yet - ROI will appear once priced bets go Final.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
