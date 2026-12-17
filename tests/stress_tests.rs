//! A-08 stress replay: unit tests for the scenario specs, the
//! drawdown classes, and the error contract. The algebraic invariants
//! live in `stress_properties.rs` (proptest, host only).

use analytics_kit::stress::{
    covid_2020, covid_2020_factor, gfc_2008, gfc_2008_factor, rates_2022, rates_2022_factor,
    replay, replay_named, replay_shocks, DrawdownClass, Provenance, ScenarioSpec, ShockBasis,
    StressError,
};

fn builtins() -> Vec<ScenarioSpec<'static>> {
    vec![
        gfc_2008(),
        gfc_2008_factor(),
        covid_2020(),
        covid_2020_factor(),
        rates_2022(),
        rates_2022_factor(),
    ]
}

#[test]
fn scenarios_are_aligned_and_finite() {
    for scenario in builtins() {
        assert!(!scenario.is_empty(), "{}", scenario.name);
        assert_eq!(scenario.len(), scenario.assets.len(), "{}", scenario.name);
        assert!(
            scenario.shocks.iter().all(|s| s.is_finite()),
            "{}",
            scenario.name
        );
        assert!(scenario.window.contains(".."), "{}", scenario.name);
        assert!(!scenario.source.is_empty(), "{}", scenario.name);
    }
}

#[test]
fn scenario_provenance_is_documented() {
    assert_eq!(rates_2022().provenance, Provenance::Tape);
    assert_eq!(rates_2022().basis, ShockBasis::Asset);
    assert_eq!(gfc_2008().provenance, Provenance::Approximate);
    assert_eq!(covid_2020().provenance, Provenance::Approximate);
    for scenario in [gfc_2008_factor(), covid_2020_factor(), rates_2022_factor()] {
        assert_eq!(scenario.provenance, Provenance::Tape);
        assert_eq!(scenario.basis, ShockBasis::Factor);
    }
    // 2008 and COVID-2020 predate the tape window (tapes start 2021-12).
    assert!(gfc_2008().window < rates_2022().window);
    assert!(covid_2020().window < rates_2022().window);
}

#[test]
fn drawdown_class_boundaries() {
    assert_eq!(DrawdownClass::classify(0.05), DrawdownClass::NoLoss);
    assert_eq!(DrawdownClass::classify(0.0), DrawdownClass::NoLoss);
    assert_eq!(DrawdownClass::classify(-0.0), DrawdownClass::NoLoss);
    assert_eq!(DrawdownClass::classify(-0.0499), DrawdownClass::Mild);
    // each boundary belongs to the more severe class
    assert_eq!(DrawdownClass::classify(-0.05), DrawdownClass::Moderate);
    assert_eq!(DrawdownClass::classify(-0.1499), DrawdownClass::Moderate);
    assert_eq!(DrawdownClass::classify(-0.15), DrawdownClass::Severe);
    assert_eq!(DrawdownClass::classify(-0.2999), DrawdownClass::Severe);
    assert_eq!(DrawdownClass::classify(-0.30), DrawdownClass::Extreme);
    assert_eq!(DrawdownClass::classify(-0.80), DrawdownClass::Extreme);
    // conservative mapping for a value replay would have rejected
    assert_eq!(DrawdownClass::classify(f64::NAN), DrawdownClass::Extreme);
    assert_eq!(DrawdownClass::classify(-0.15).as_str(), "severe");
}

#[test]
fn replay_reports_worst_asset_and_class() {
    let scenario = gfc_2008();
    // SPY gets the whole weight: one contribution, worst is index 0.
    let mut weights = vec![0.0; scenario.len()];
    weights[0] = 1.0;
    let res = replay(&weights, &scenario).unwrap();
    assert_eq!(res.per_asset_contribution.len(), scenario.len());
    assert_eq!(res.worst_asset, Some(0));
    assert_eq!(res.drawdown_class, DrawdownClass::Extreme);
    assert!((res.portfolio_shock - (-0.55)).abs() < 1e-15);
}

#[test]
fn worst_asset_ties_go_to_the_lowest_index() {
    let res = replay_shocks(&[1.0, 1.0, 1.0], &[-0.1, -0.1, -0.1]).unwrap();
    assert_eq!(res.worst_asset, Some(0));
    let res = replay_shocks(&[1.0, 1.0], &[0.1, -0.2]).unwrap();
    assert_eq!(res.worst_asset, Some(1));
}

#[test]
fn empty_portfolio_is_the_identity() {
    let res = replay_shocks(&[], &[]).unwrap();
    assert_eq!(res.portfolio_shock, 0.0);
    assert!(res.per_asset_contribution.is_empty());
    assert_eq!(res.worst_asset, None);
    assert_eq!(res.drawdown_class, DrawdownClass::NoLoss);
}

#[test]
fn length_mismatch_is_an_error() {
    assert_eq!(
        replay_shocks(&[1.0, 2.0], &[0.1]),
        Err(StressError::LengthMismatch)
    );
    let weights = vec![0.5; gfc_2008().len() + 1];
    assert_eq!(
        replay(&weights, &gfc_2008()),
        Err(StressError::LengthMismatch)
    );
}

#[test]
fn non_finite_is_rejected() {
    for bad in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        assert_eq!(replay_shocks(&[bad], &[0.1]), Err(StressError::NonFinite));
        assert_eq!(replay_shocks(&[1.0], &[bad]), Err(StressError::NonFinite));
    }
    // replay_named validates the weight before touching the scenario
    assert_eq!(
        replay_named(&[("SPY", f64::NAN)], &gfc_2008()),
        Err(StressError::NonFinite)
    );
}

#[test]
fn unknown_asset_is_an_error() {
    assert_eq!(
        replay_named(&[("NOPE", 1.0)], &gfc_2008()),
        Err(StressError::UnknownAsset)
    );
}

#[test]
fn named_replay_aggregates_duplicates_and_zero_fills() {
    let scenario = rates_2022();
    let weights = replay_named(&[("SPY", 0.2), ("SPY", 0.2), ("AGG", 0.5)], &scenario).unwrap();
    let mut aligned = vec![0.0; scenario.len()];
    aligned[scenario.index_of("SPY").unwrap()] = 0.4;
    aligned[scenario.index_of("AGG").unwrap()] = 0.5;
    let direct = replay(&aligned, &scenario).unwrap();
    assert_eq!(weights.portfolio_shock, direct.portfolio_shock);
    assert_eq!(
        weights.per_asset_contribution,
        direct.per_asset_contribution
    );
}

#[test]
fn named_replay_is_order_invariant() {
    let scenario = rates_2022();
    let holdings = [
        ("SPY", 0.4),
        ("AGG", 0.3),
        ("TLT", -0.1),
        ("QQQ", 0.2),
        ("HYG", 0.2),
    ];
    let reversed: Vec<(&str, f64)> = holdings.iter().rev().copied().collect();
    let a = replay_named(&holdings, &scenario).unwrap();
    let b = replay_named(&reversed, &scenario).unwrap();
    assert_eq!(a.portfolio_shock, b.portfolio_shock);
    assert_eq!(a.per_asset_contribution, b.per_asset_contribution);
    assert_eq!(a.worst_asset, b.worst_asset);
}

#[test]
fn scenario_mismatch_is_an_error() {
    const ASSETS: [&str; 2] = ["A", "B"];
    const SHOCKS: [f64; 1] = [-0.1];
    let malformed = ScenarioSpec {
        name: "malformed",
        window: "2020-01-01..2020-01-02",
        source: "test",
        basis: ShockBasis::Asset,
        provenance: Provenance::Approximate,
        assets: &ASSETS,
        shocks: &SHOCKS,
    };
    assert_eq!(
        replay_named(&[("A", 1.0)], &malformed),
        Err(StressError::ScenarioMismatch)
    );
    // replay only needs the shocks, so it still works
    assert!(replay(&[1.0], &malformed).is_ok());
}
