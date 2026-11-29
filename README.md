# fields-field-report
Weekly NFL Anytime TD projections and Top 10 leaderboard built on rolling red-zone metrics, implied team totals, and matchup adjustments.

## Posted-odds & ROI tracking

The model's "fair odds" have no vig, so they are not the price you can bet. The tracker compares the model to the price actually available.

1. **Before kickoff**, fill in `posted_odds` (American, e.g. `-150` or `+120`) and `book` in `odds_log.csv`. Add a row for any other player you want to track (`week,name,...`). `stake` defaults to 1 unit. Only enter prices you saw *before* the game.
2. **After games finish**: `python build_predictions.py` then `python track_roi.py`.
3. Commit `odds_log.csv` and `roi.json`. The Accuracy tab shows ROI, hit rate vs. break-even, and the model's own expected ROI.

`track_roi.py` freezes the model probability on each row the first time it sees it, settles bets once the game is Final, and writes results back to `odds_log.csv` so history survives after `predictions.json` moves to the next week. Put `void` in the `scored` column for a player who was inactive (sportsbooks void those bets).

Settlement can only see the current week's full board and past weeks' Top 10, which is all `predictions.json` keeps.
