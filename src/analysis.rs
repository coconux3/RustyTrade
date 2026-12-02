//! Price-action analysis: pure functions over a candle series, no UI.
//!
//! This is the seam between the chart window and the market-structure
//! heuristics: swing pivots (fractal highs/lows), support/resistance levels
//! (clustered pivot prices), a linear-regression trend channel and Japanese
//! candlestick patterns (hammer, shooting star, engulfing). Everything is
//! deterministic and unit-tested here; `chart.rs` only maps the results onto
//! the plot's view box.

use crate::provider::Candle;

/// Candles required on each side of a pivot for it to count as a swing.
pub const PIVOT_LOOKBACK: usize = 5;

/// Cluster tolerance for pivot prices, as a fraction of the cluster's mean
/// price (2 %: a €100 level and a €101.5 touch are the same zone).
pub const LEVEL_TOLERANCE_PCT: f64 = 0.02;

/// Pivots a level must gather before it is reported (a single touch is noise).
pub const MIN_TOUCHES: usize = 2;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SwingKind {
    High,
    Low,
}

/// A swing point: the local extreme of a window of `2 * PIVOT_LOOKBACK + 1`
/// candles (a fractal pivot).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Swing {
    pub index: usize,
    pub price: f64,
    pub kind: SwingKind,
}

/// Swing highs and lows across the series. The first and last `lookback`
/// candles cannot be pivots (an incomplete window); production uses
/// [`PIVOT_LOOKBACK`] (see [`levels`]).
pub fn swings_with_lookback(candles: &[Candle], lookback: usize) -> Vec<Swing> {
    let mut out = Vec::new();
    if candles.len() < 2 * lookback + 1 {
        return out;
    }
    for i in lookback..candles.len() - lookback {
        let window = &candles[i - lookback..=i + lookback];
        let high = candles[i].high;
        let low = candles[i].low;
        let is_high = window
            .iter()
            .enumerate()
            .all(|(j, c)| j == lookback || c.high < high);
        let is_low = window
            .iter()
            .enumerate()
            .all(|(j, c)| j == lookback || c.low > low);
        if is_high {
            out.push(Swing {
                index: i,
                price: high,
                kind: SwingKind::High,
            });
        }
        if is_low {
            out.push(Swing {
                index: i,
                price: low,
                kind: SwingKind::Low,
            });
        }
    }
    out
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LevelKind {
    /// Below the latest close: price historically bounced off it.
    Support,
    /// Above the latest close: price historically stalled there.
    Resistance,
}

/// A horizontal support/resistance zone: the mean of a cluster of pivot
/// prices within [`LEVEL_TOLERANCE_PCT`] of each other, with its touch count.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Level {
    pub price: f64,
    pub kind: LevelKind,
    pub touches: usize,
}

/// Support/resistance levels from the series' swing pivots, nearest to the
/// latest close last. Levels are classified against the latest close; a level
/// sitting exactly at the close counts as support (it is holding the price).
pub fn levels(candles: &[Candle]) -> Vec<Level> {
    levels_with_lookback(candles, PIVOT_LOOKBACK)
}

/// [`levels`] with an explicit pivot lookback (tests use small windows).
pub fn levels_with_lookback(candles: &[Candle], lookback: usize) -> Vec<Level> {
    let Some(last_close) = candles.last().map(|c| c.close) else {
        return Vec::new();
    };
    let mut prices: Vec<f64> = swings_with_lookback(candles, lookback)
        .into_iter()
        .map(|s| s.price)
        .collect();
    prices.sort_by(|a, b| a.total_cmp(b));

    // Greedy clustering over the sorted prices.
    let mut clusters: Vec<Vec<f64>> = Vec::new();
    for price in prices {
        match clusters.last_mut() {
            Some(cluster)
                if (price - cluster_mean(cluster)).abs()
                    <= LEVEL_TOLERANCE_PCT * cluster_mean(cluster) =>
            {
                cluster.push(price);
            }
            _ => clusters.push(vec![price]),
        }
    }

    let mut out: Vec<Level> = clusters
        .into_iter()
        .filter(|cluster| cluster.len() >= MIN_TOUCHES)
        .map(|cluster| {
            let price = cluster_mean(&cluster);
            Level {
                price,
                kind: if price <= last_close {
                    LevelKind::Support
                } else {
                    LevelKind::Resistance
                },
                touches: cluster.len(),
            }
        })
        .collect();
    out.sort_by(|a, b| {
        (a.price - last_close)
            .abs()
            .total_cmp(&(b.price - last_close).abs())
    });
    out
}

fn cluster_mean(cluster: &[f64]) -> f64 {
    cluster.iter().sum::<f64>() / cluster.len() as f64
}

/// A linear-regression trend channel over the close series: a mid line (the
/// least-squares fit) with upper and lower rails at the extreme residuals of
/// the closes from that line. `None` when fewer than two closes.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Channel {
    pub slope: f64,
    pub intercept: f64,
    /// Largest amount a close sits *above* the mid line (≥ 0).
    pub upper_dev: f64,
    /// Largest amount a close sits *below* the mid line (≥ 0).
    pub lower_dev: f64,
}

impl Channel {
    /// The mid line's value at candle index `x`.
    pub fn mid(&self, x: f64) -> f64 {
        self.intercept + self.slope * x
    }

    pub fn upper(&self, x: f64) -> f64 {
        self.mid(x) + self.upper_dev
    }

    pub fn lower(&self, x: f64) -> f64 {
        self.mid(x) - self.lower_dev
    }
}

pub fn channel(closes: &[f64]) -> Option<Channel> {
    let n = closes.len();
    if n < 2 {
        return None;
    }
    let mean_x = (n - 1) as f64 / 2.0;
    let mean_y = closes.iter().sum::<f64>() / n as f64;
    let mut cov = 0.0;
    let mut var = 0.0;
    for (x, &y) in closes.iter().enumerate() {
        let dx = x as f64 - mean_x;
        cov += dx * (y - mean_y);
        var += dx * dx;
    }
    if var == 0.0 {
        return None;
    }
    let slope = cov / var;
    let intercept = mean_y - slope * mean_x;
    let mut upper_dev = 0.0_f64;
    let mut lower_dev = 0.0_f64;
    for (x, &y) in closes.iter().enumerate() {
        let residual = y - (intercept + slope * x as f64);
        upper_dev = upper_dev.max(residual);
        lower_dev = lower_dev.max(-residual);
    }
    Some(Channel {
        slope,
        intercept,
        upper_dev,
        lower_dev,
    })
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PatternKind {
    /// Small body at the top of the range, long lower wick: sellers pushed
    /// down, buyers took it back.
    Hammer,
    /// Small body at the bottom of the range, long upper wick: the mirror image.
    ShootingStar,
    /// A bullish body that swallows the previous bearish body.
    BullishEngulfing,
    /// A bearish body that swallows the previous bullish body.
    BearishEngulfing,
}

impl PatternKind {
    pub fn label(&self) -> &'static str {
        match self {
            PatternKind::Hammer => "Hammer",
            PatternKind::ShootingStar => "Shooting star",
            PatternKind::BullishEngulfing => "Bullish engulfing",
            PatternKind::BearishEngulfing => "Bearish engulfing",
        }
    }

    pub fn is_bullish(&self) -> bool {
        matches!(self, PatternKind::Hammer | PatternKind::BullishEngulfing)
    }
}

/// A candlestick pattern detected at candle `index`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Pattern {
    pub index: usize,
    pub kind: PatternKind,
}

/// Scans the series for classic reversal candlestick patterns, in order of
/// appearance. Doji-shaped candles (zero body, which includes rows whose
/// OHLC fields were mirrored from the close by the parser) never match.
pub fn patterns(candles: &[Candle]) -> Vec<Pattern> {
    let mut out = Vec::new();
    for i in 0..candles.len() {
        let kind = single_pattern(&candles[i]).or_else(|| {
            i.checked_sub(1)
                .and_then(|prev_index| candles.get(prev_index))
                .and_then(|prev| engulfing(prev, &candles[i]))
        });
        if let Some(kind) = kind {
            out.push(Pattern { index: i, kind });
        }
    }
    out
}

/// Wicks/body metrics of one candle.
struct Anatomy {
    body: f64,
    upper_wick: f64,
    lower_wick: f64,
}

fn anatomy(candle: &Candle) -> Anatomy {
    let (top, bottom) = if candle.close >= candle.open {
        (candle.close, candle.open)
    } else {
        (candle.open, candle.close)
    };
    Anatomy {
        body: top - bottom,
        upper_wick: candle.high - top,
        lower_wick: bottom - candle.low,
    }
}

/// Tolerance for wick/body comparisons: wick lengths and bodies differ by
/// sub-cent amounts on real series, so equalities get a hair of slack.
const EPS: f64 = 1e-9;

fn single_pattern(candle: &Candle) -> Option<PatternKind> {
    let a = anatomy(candle);
    if a.body <= EPS {
        return None; // doji: no pressure to read
    }
    if a.lower_wick >= 2.0 * a.body && a.upper_wick <= a.body + EPS {
        Some(PatternKind::Hammer)
    } else if a.upper_wick >= 2.0 * a.body && a.lower_wick <= a.body + EPS {
        Some(PatternKind::ShootingStar)
    } else {
        None
    }
}

fn engulfing(prev: &Candle, candle: &Candle) -> Option<PatternKind> {
    let (prev_bear, cur_bull) = (prev.close < prev.open, candle.close > candle.open);
    let (prev_body, cur_body) = (
        (prev.close - prev.open).abs(),
        (candle.close - candle.open).abs(),
    );
    if prev_body <= EPS || cur_body <= prev_body + EPS {
        return None;
    }
    // A bullish body swallows the previous bearish one from below; a bearish
    // body swallows the previous bullish one from above.
    let swallows = if cur_bull {
        candle.open <= prev.close + EPS && candle.close >= prev.open - EPS
    } else {
        candle.open >= prev.close - EPS && candle.close <= prev.open + EPS
    };
    if !swallows {
        return None;
    }
    if prev_bear && cur_bull {
        Some(PatternKind::BullishEngulfing)
    } else if !prev_bear && !cur_bull {
        Some(PatternKind::BearishEngulfing)
    } else {
        None
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn candle(time: i64, open: f64, high: f64, low: f64, close: f64) -> Candle {
        Candle {
            time,
            open,
            high,
            low,
            close,
        }
    }

    /// Builds a series from `(open, high, low, close)` rows; time is the row index.
    macro_rules! series {
        [$(($open:expr, $high:expr, $low:expr, $close:expr)),* $(,)?] => {{
            vec![
                $(candle(0, $open, $high, $low, $close)),*
            ]
        }};
    }

    #[test]
    fn swings_need_a_full_window_on_both_sides() {
        // lookback 1 for brevity: pivot needs one candle each side.
        let candles = series![
            (10.0, 10.0, 8.0, 9.0),
            (9.0, 12.0, 9.0, 11.0), // swing high at 12
            (11.0, 11.0, 7.0, 8.0), // swing low at 7
            (8.0, 9.0, 7.5, 8.0),   // neither: 7 is lower, 11 is higher
            (6.5, 7.0, 6.0, 7.0),
        ];
        let found = swings_with_lookback(&candles, 1);
        assert_eq!(
            found,
            vec![
                Swing {
                    index: 1,
                    price: 12.0,
                    kind: SwingKind::High
                },
                Swing {
                    index: 2,
                    price: 7.0,
                    kind: SwingKind::Low
                },
            ]
        );
        assert!(
            swings_with_lookback(&candles, PIVOT_LOOKBACK).is_empty(),
            "the default lookback of 5 needs 11 candles"
        );
    }

    #[test]
    fn swings_handle_short_and_flat_series() {
        assert!(swings_with_lookback(&[], 5).is_empty());
        assert!(swings_with_lookback(&[candle(0, 1.0, 1.0, 1.0, 1.0)], 5).is_empty());
        let flat: Vec<Candle> = (0..20).map(|i| candle(i, 5.0, 5.0, 5.0, 5.0)).collect();
        assert!(
            swings_with_lookback(&flat, 5).is_empty(),
            "a flat series has no strict local extremes"
        );
    }

    #[test]
    fn levels_cluster_nearby_pivots_and_classify_against_the_close() {
        // Two peaks around 20 and two troughs around 10 (lookback-1 pivots);
        // the close sits between the two clusters.
        let rows: [(f64, f64, f64); 9] = [
            (20.0, 12.0, 15.0), // edge: cannot be a pivot
            (18.0, 11.0, 15.0), // swing low at 11.0 (single touch: dropped)
            (20.1, 11.5, 15.0), // swing high at 20.1
            (16.0, 10.0, 15.0), // swing low at 10.0
            (17.0, 10.5, 15.0),
            (18.5, 11.0, 15.0),
            (20.0, 11.5, 15.0), // swing high at 20.0
            (19.0, 9.95, 15.0), // swing low at 9.95
            (16.0, 12.0, 14.5), // edge; the close classifies the levels
        ];
        let candles: Vec<Candle> = rows
            .iter()
            .enumerate()
            .map(|(i, &(high, low, close))| candle(i as i64, close, high, low, close))
            .collect();
        let found = levels_with_lookback(&candles, 1);
        assert_eq!(found.len(), 2, "{found:?}");
        // Nearest the close first.
        assert_eq!(found[0].kind, LevelKind::Support);
        assert!((found[0].price - 9.975).abs() < 1e-6, "{:?}", found[0]);
        assert_eq!(found[0].touches, 2);
        assert_eq!(found[1].kind, LevelKind::Resistance);
        assert!((found[1].price - 20.05).abs() < 1e-6, "{:?}", found[1]);
        assert_eq!(found[1].touches, 2);
    }

    #[test]
    fn levels_ignore_single_touches_and_empty_series() {
        assert!(levels_with_lookback(&[], 1).is_empty());
        // Every pivot here is touched once: no level survives the threshold.
        let rows: [(f64, f64, f64); 5] = [
            (20.0, 12.0, 15.0),
            (18.0, 11.0, 15.0),
            (20.1, 11.5, 15.0),
            (16.0, 10.0, 15.0),
            (17.0, 10.5, 15.0),
        ];
        let candles: Vec<Candle> = rows
            .iter()
            .enumerate()
            .map(|(i, &(high, low, close))| candle(i as i64, close, high, low, close))
            .collect();
        assert!(
            levels_with_lookback(&candles, 1).is_empty(),
            "one touch is noise"
        );
    }

    #[test]
    fn channel_fits_a_linear_series_exactly() {
        let closes: Vec<f64> = (0..10).map(|i| 100.0 + 2.0 * i as f64).collect();
        let ch = channel(&closes).expect("a rising fit");
        assert!((ch.slope - 2.0).abs() < 1e-9);
        // Every close sits on the line: no deviation.
        assert_eq!(ch.upper_dev, 0.0);
        assert_eq!(ch.lower_dev, 0.0);
        assert!((ch.mid(9.0) - 118.0).abs() < 1e-9);
    }

    #[test]
    fn channel_rails_reach_the_extreme_closes() {
        // A palindromic wiggle around a flat trend: zero slope, rails hugging
        // the outliers.
        let closes = vec![90.0, 110.0, 90.0, 110.0, 90.0];
        let ch = channel(&closes).expect("a fit");
        assert!(ch.slope.abs() < 1e-9);
        assert!(
            (ch.upper(2.0) - 110.0).abs() < 1e-9,
            "upper rail at the peaks"
        );
        assert!(
            (ch.lower(2.0) - 90.0).abs() < 1e-9,
            "lower rail at the dips"
        );
        assert!((ch.upper_dev - 12.0).abs() < 1e-9);
        assert!((ch.lower_dev - 8.0).abs() < 1e-9);
    }

    #[test]
    fn channel_needs_two_points() {
        assert!(channel(&[]).is_none());
        assert!(channel(&[100.0]).is_none());
        // Two equal closes: a flat line with no deviation is still a channel.
        let ch = channel(&[100.0, 100.0]).expect("flat fit");
        assert_eq!(ch.slope, 0.0);
        assert_eq!(ch.upper_dev, 0.0);
        assert_eq!(ch.lower_dev, 0.0);
    }

    #[test]
    fn detects_hammer_and_shooting_star() {
        // Hammer: body at the top of the range, long lower wick, no upper wick.
        let hammer = candle(0, 100.0, 100.2, 95.0, 100.2);
        // Shooting star: body at the bottom, long upper wick, no lower wick.
        let star = candle(1, 100.0, 105.5, 99.95, 99.95);
        // A solid bull body: neither.
        let solid = candle(2, 100.0, 103.0, 99.9, 102.8);
        let found = patterns(&[hammer, star, solid]);
        assert_eq!(
            found,
            vec![
                Pattern {
                    index: 0,
                    kind: PatternKind::Hammer
                },
                Pattern {
                    index: 1,
                    kind: PatternKind::ShootingStar
                },
            ]
        );
        assert!(PatternKind::Hammer.is_bullish());
        assert!(!PatternKind::ShootingStar.is_bullish());
    }

    #[test]
    fn doji_and_mirror_filled_candles_never_match_single_patterns() {
        let doji = candle(0, 100.0, 102.0, 98.0, 100.0);
        // OHLC fields mirrored from the close (parser fallback) are a doji.
        let mirrored = candle(1, 101.0, 101.0, 101.0, 101.0);
        assert!(patterns(&[doji, mirrored]).is_empty());
    }

    #[test]
    fn detects_engulfing_patterns() {
        // Bullish engulfing: bearish body swallowed by a bigger bullish one.
        let bull = vec![
            candle(0, 102.0, 102.5, 99.0, 100.0),
            candle(1, 99.5, 103.0, 99.0, 102.5),
        ];
        assert_eq!(
            patterns(&bull),
            vec![Pattern {
                index: 1,
                kind: PatternKind::BullishEngulfing
            }]
        );
        // Bearish engulfing: the mirror image (opens above, closes below).
        let bear = vec![
            candle(0, 100.0, 102.5, 99.5, 102.0),
            candle(1, 102.2, 103.0, 99.0, 99.5),
        ];
        assert_eq!(
            patterns(&bear),
            vec![Pattern {
                index: 1,
                kind: PatternKind::BearishEngulfing
            }]
        );
        // The body must strictly grow: an equal body is not an engulfing.
        let equal = vec![
            candle(0, 102.0, 102.5, 99.0, 100.0),
            candle(1, 100.0, 102.5, 99.0, 102.0),
        ];
        assert!(patterns(&equal).is_empty());
        // Same-coloured candles never engulf.
        let same = vec![
            candle(0, 100.0, 102.5, 99.5, 102.0),
            candle(1, 101.0, 103.5, 100.0, 103.0),
        ];
        assert!(patterns(&same).is_empty());
    }

    #[test]
    fn patterns_scan_the_whole_series_in_order() {
        let candles = vec![
            candle(0, 100.0, 100.2, 95.0, 100.2), // hammer
            candle(1, 100.0, 100.2, 99.8, 100.0), // doji: skipped
            candle(2, 102.0, 102.5, 99.0, 100.0), // bearish body
            candle(3, 99.5, 103.0, 99.0, 102.5),  // bullish engulfing
        ];
        let found = patterns(&candles);
        assert_eq!(found.len(), 2, "{found:?}");
        assert_eq!(found[0].index, 0);
        assert_eq!(found[1].index, 3);
        assert_eq!(found[1].kind, PatternKind::BullishEngulfing);
    }
}
