# fields-field-report
Weekly NFL Anytime TD projections and Top 10 leaderboard built on rolling red-zone metrics, implied team totals, and matchup adjustments.

## Posted-odds & ROI tracking

The model's "fair odds" have no vig, so they are not the price you can bet. The tracker compares the model to the price actually available.

1. **Before kickoff**, fill in `posted_odds` (American, e.g. `-150` or `+120`) and `book` in `odds_log.csv`. Add a row for any other player you want to track (`week,name,...`). `stake` defaults to 1 unit. Only enter prices you saw *before* the game.
2. **After games finish**: `python build_predictions.py` then `python track_roi.py`.
3. Commit `odds_log.csv` and `roi.json`. The Accuracy tab shows ROI, hit rate vs. break-even, and the model's own expected ROI.

`track_roi.py` freezes the model probability on each row the first time it sees it, settles bets once the game is Final, and writes results back to `odds_log.csv` so history survives after `predictions.json` moves to the next week. Put `void` in the `scored` column for a player who was inactive (sportsbooks void those bets).

Settlement can only see the current week's full board and past weeks' Top 10, which is all `predictions.json` keeps.

## Model notes (V5)

- **Matchup multiplier** is shrunk toward league average (`DEF_PRIOR_GAMES`), halved (`MATCHUP_WEIGHT`) and limited to 0.90-1.10. Vegas implied points already price in the opponent's defense, so the full V4 signal double-counted it (about half the board sat on the old 0.80/1.25 limits).
- **Thin red-zone evidence** leans on a position prior: a player's own share gets weight `rz_opps / (rz_opps + SHARE_PRIOR_K)`; the rest comes from his total volume times the typical share ratio for his position.
- **Accuracy stats use complete weeks only.** A week in progress still shows in the weekly log but never moves the calibration, Brier or hit-rate numbers.
- **Brier skill** compares against "everyone scores at the base rate", the real bar to beat (0.25 is only a coin flip when the base rate is 50%).
- **`backtest_rows.csv`** holds every graded walk-forward prediction (features, probability, outcome) so weights and a calibration curve can be fitted on history instead of hand-tuned.

## Published picks archive

`picks_archive.json` is the permanent record of the Top 10 the site actually published each week. A week's entry is refreshed on every build until the first game of that week goes final, then locked and never rewritten. The scorecard shows those exact picks (tagged **Published**) with their real outcomes. Weeks with no saved record (before this existed) show what today's model would have picked, tagged **Re-run**. Week 12 was recovered from the site's "Copy Top 10" output.

If a published player isn't in the graded pool (for example a late scratch), he is left out of that week's count rather than counted as a miss. The backtest hit rate and calibration still use the current model re-run on every completed week.
