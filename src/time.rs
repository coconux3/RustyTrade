//! Minimal UTC calendar-date helpers (no external date crate).
//!
//! Yahoo chart timestamps are seconds since the Unix epoch; the custom range input takes
//! plain `YYYY-MM-DD` dates. Days use Howard Hinnant's `days_from_civil` /
//! `civil_from_days` algorithms, which are exact for the whole `i64` range we need.

/// Days since 1970-01-01 for a civil date.
pub fn days_from_civil(y: i64, m: u32, d: u32) -> i64 {
    let y = if m <= 2 { y - 1 } else { y };
    let era = if y >= 0 { y } else { y - 399 } / 400;
    let yoe = y - era * 400; // [0, 399]
    let m = m as i64;
    let d = d as i64;
    let doy = (153 * (if m > 2 { m - 3 } else { m + 9 }) + 2) / 5 + d - 1; // [0, 365]
    let doe = yoe * 365 + yoe / 4 - yoe / 100 + doy; // [0, 146096]
    era * 146_097 + doe - 719_468
}

/// Civil date (year, month, day) for a number of days since 1970-01-01.
pub fn civil_from_days(days: i64) -> (i64, u32, u32) {
    let z = days + 719_468;
    let era = if z >= 0 { z } else { z - 146_096 } / 146_097;
    let doe = z - era * 146_097; // [0, 146096]
    let yoe = (doe - doe / 1460 + doe / 36524 - doe / 146_096) / 365; // [0, 399]
    let y = yoe + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100); // [0, 365]
    let mp = (5 * doy + 2) / 153; // [0, 11]
    let d = (doy - (153 * mp + 2) / 5 + 1) as u32; // [1, 31]
    let m = (if mp < 10 { mp + 3 } else { mp - 9 }) as u32; // [1, 12]
    (if m <= 2 { y + 1 } else { y }, m, d)
}

/// Parses a strict `YYYY-MM-DD` date into days since the epoch.
pub fn parse_date(text: &str) -> Option<i64> {
    let parts: Vec<&str> = text.trim().split('-').collect();
    if parts.len() != 3 {
        return None;
    }
    let year: i64 = parts[0].parse().ok()?;
    let month: u32 = parts[1].parse().ok()?;
    let day: u32 = parts[2].parse().ok()?;
    if !(1..=12).contains(&month) || !(1..=31).contains(&day) || parts[0].len() != 4 {
        return None;
    }
    Some(days_from_civil(year, month, day))
}

/// Formats days since the epoch as `YYYY-MM-DD`.
pub fn format_date(days: i64) -> String {
    let (y, m, d) = civil_from_days(days);
    format!("{y:04}-{m:02}-{d:02}")
}

/// Formats a Unix timestamp for a chart axis: `HH:MM` UTC for intraday series,
/// `YYYY-MM-DD` for daily-and-coarser series.
pub fn format_timestamp(ts: i64, intraday: bool) -> String {
    let days = ts.div_euclid(86_400);
    let secs = ts.rem_euclid(86_400);
    if intraday {
        format!("{:02}:{:02}", secs / 3600, (secs % 3600) / 60)
    } else {
        format_date(days)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn epoch_roundtrip() {
        assert_eq!(days_from_civil(1970, 1, 1), 0);
        assert_eq!(civil_from_days(0), (1970, 1, 1));
    }

    #[test]
    fn known_dates_roundtrip() {
        for &(y, m, d) in &[(2000, 2, 29), (2026, 11, 30), (1999, 12, 31), (2100, 3, 1)] {
            let days = days_from_civil(y, m, d);
            assert_eq!(civil_from_days(days), (y, m, d), "{y}-{m:02}-{d:02}");
        }
    }

    #[test]
    fn date_arithmetic() {
        assert_eq!(
            days_from_civil(2026, 11, 30) - days_from_civil(2026, 11, 29),
            1
        );
        assert_eq!(civil_from_days(365), (1971, 1, 1));
    }

    #[test]
    fn parses_strict_dates() {
        assert_eq!(
            parse_date("2026-11-30"),
            Some(days_from_civil(2026, 11, 30))
        );
        assert_eq!(
            parse_date(" 2026-01-05 "),
            Some(days_from_civil(2026, 1, 5))
        );
        assert_eq!(parse_date("2026-13-01"), None);
        assert_eq!(parse_date("2026-00-10"), None);
        assert_eq!(parse_date("26-01-01"), None);
        assert_eq!(parse_date("2026/01/01"), None);
        assert_eq!(parse_date("garbage"), None);
        assert_eq!(parse_date(""), None);
    }

    #[test]
    fn formats_dates_and_intraday_times() {
        assert_eq!(format_date(0), "1970-01-01");
        assert_eq!(format_date(days_from_civil(2026, 11, 30)), "2026-11-30");
        // 2026-11-30 14:30:00 UTC = days * 86400 + 14h30.
        let ts = days_from_civil(2026, 11, 30) * 86_400 + 14 * 3600 + 30 * 60;
        assert_eq!(format_timestamp(ts, true), "14:30");
        assert_eq!(format_timestamp(ts, false), "2026-11-30");
    }
}
