"""Common-candidate planners and matched data splits for the climb study."""
from dataclasses import dataclass

import numpy as np

from climb_model import Batch, rollout


METHODS = ("nominal", "fixed", "weather_box", "weather_ellipsoid", "marginal",
           "marginal_tuned", "scenario", "joint", "sse_proxy")
MAIN_METHODS = ("marginal_tuned", "scenario", "joint")
WEIGHTS = np.array([
    [.3333333333, .33333333335, .33333333335],
    [.65, .175, .175], [.50, .25, .25], [.18, .41, .41], [.42, .43, .15],
    [.42, .15, .43], [.26, .55, .19], [.26, .19, .55],
])
FIXED_UNITS = np.array([45.0, 32.0, 32.0])
COVERAGE = (.80, .90, .95, .975, .99)
DEVELOPMENT_COVERAGE = (.35, .50, .65, .75, .80, .85, .90, .925, .95, .9625,
                        .975, .985, .99, .995)
RISK = (.005, .01, .02, .05)


@dataclass
class Fit:
    scale: np.ndarray
    residual: np.ndarray
    aircraft: np.ndarray
    weather_scale: np.ndarray
    correlation: np.ndarray
    scenario_idx: np.ndarray
    duration: int
    checks: int
    menu: np.ndarray


@dataclass
class Predictions:
    nominal: object
    box_direction: np.ndarray = None
    ellipse_direction: np.ndarray = None
    scenario_risk: np.ndarray = None
    scenario_segment_risk: np.ndarray = None
    scenario_useful: np.ndarray = None


@dataclass
class Calibration:
    scores: np.ndarray
    box: np.ndarray
    ellipse: np.ndarray


def empirical_quantile(values, confidence, finite_sample=True):
    count = len(values)
    index = int(np.ceil((count + int(finite_sample)) * confidence))
    if index > count:
        return np.inf
    return float(np.partition(values, max(0, index - 1))[max(0, index - 1)])


def fit_model(batch, menu, checks, duration, scenarios, seed):
    nominal = rollout(batch, menu, checks, duration)
    truth = rollout(batch, menu, checks, duration, reference=True)
    delta = nominal.margins - truth.margins
    scale = np.maximum(np.sqrt(np.mean(delta**2, axis=0)), [2.0, 5.0, 5.0])
    residual = batch.weather - batch.forecast
    # Phase is not disturbed and gusts are modelled on the independent plant.
    residual[:, 11] = 0
    weather_scale = np.maximum(np.sqrt(np.mean(residual[:, :11]**2, axis=0)), 1e-6)
    normalized = residual[:, :11] / weather_scale
    corr = normalized.T @ normalized / len(normalized)
    scenario_rng = np.random.default_rng(seed)
    indices = scenario_rng.choice(len(batch.state), size=scenarios,
                                 replace=scenarios > len(batch.state))
    return Fit(scale, residual, batch.aircraft, weather_scale,
               0.97 * corr + 0.03 * np.eye(corr.shape[0]), indices,
               duration, checks, menu)


def weather_scores(batch, fit):
    error = (batch.weather[:, :11] - batch.forecast[:, :11]) / fit.weather_scale
    box = np.max(np.abs(error), axis=1)
    inverse = np.linalg.inv(fit.correlation)
    ellipse = np.sqrt(np.einsum("ni,ij,nj->n", error, inverse, error))
    return box, ellipse


def calibrate(batch, fit):
    guess = rollout(batch, fit.menu, fit.checks, fit.duration)
    truth = rollout(batch, fit.menu, fit.checks, fit.duration, reference=True)
    errors = (guess.margins - truth.margins) / fit.scale
    per_constraint = np.max(errors, axis=(1, 2))
    box, ellipse = weather_scores(batch, fit)
    return Calibration(per_constraint, box, ellipse)


def predictions(batch, fit, methods):
    controls = fit.menu
    checks, duration = fit.checks, fit.duration
    base = rollout(batch, controls, checks, duration)
    result = Predictions(base)
    if "weather_box" in methods or "weather_ellipsoid" in methods:
        derivatives = []
        for column, sigma in enumerate(fit.weather_scale):
            perturbation = batch.forecast.copy()
            perturbation[:, column] += sigma
            perturbed = rollout(batch, controls, checks, duration, weather=perturbation)
            derivatives.append(perturbed.margins - base.margins)
        jacobian = np.stack(derivatives, axis=-1)
        result.box_direction = np.sum(np.abs(jacobian), axis=-1)
        quadratic = np.einsum("...i,ij,...j->...", jacobian, fit.correlation, jacobian)
        result.ellipse_direction = np.sqrt(np.maximum(quadratic, 0))
    if "scenario" in methods or "scenario_rank" in methods:
        adverse = np.zeros(base.preflight_ok.shape, dtype=np.int32)
        compare_segment = "scenario_rank" in methods
        if compare_segment:
            segment_adverse = np.zeros_like(adverse)
            useful_count = np.zeros_like(adverse)
        windows, candidates = adverse.shape
        member_chunk = max(1, 256 // windows)
        for start in range(0, len(fit.scenario_idx), member_chunk):
            indices = fit.scenario_idx[start:start + member_chunk]
            members = len(indices)

            def tile(field):
                return np.tile(field, (members,) + (1,) * (field.ndim - 1))

            weather = (batch.forecast[None] + fit.residual[indices, None]).reshape(
                (members * windows, batch.forecast.shape[1])
            )
            weather[:, 3] = np.clip(weather[:, 3], .04, 1.0)
            aircraft = np.repeat(fit.aircraft[indices], windows, axis=0)
            inputs = Batch(weather, tile(batch.forecast), tile(batch.prior), aircraft,
                           tile(batch.state), tile(batch.half_width), tile(batch.time_s),
                           tile(batch.block_id))
            sample = rollout(inputs, controls, checks, duration, weather=weather,
                             aircraft_override=aircraft, scenario_gust=True)
            # Apply the same battery and corridor event used by the first
            # stage of the calibration methods. Flight diagnostics remain common.
            bad = np.any(sample.margins < 0, axis=(2, 3))
            adverse += bad.reshape(members, windows, candidates).sum(axis=0, dtype=np.int32)
            if compare_segment:
                segment_bad = np.any(sample.segment_min < 0, axis=2)
                favorable = sample.preflight_ok & ~segment_bad
                segment_adverse += segment_bad.reshape(members, windows, candidates).sum(
                    axis=0, dtype=np.int32
                )
                useful_count += favorable.reshape(members, windows, candidates).sum(
                    axis=0, dtype=np.int32
                )
        result.scenario_risk = adverse / len(fit.scenario_idx)
        if compare_segment:
            result.scenario_segment_risk = segment_adverse / len(fit.scenario_idx)
            result.scenario_useful = useful_count / len(fit.scenario_idx)
    return result


def initial_config(method, confidence=None, weight_id=0, value=0.0):
    return {"method": method, "confidence": confidence, "weight_id": weight_id,
            "value": value}


def search_configurations(method, nominal_levels):
    if method in ("nominal", "sse_proxy"):
        return [initial_config(method)]
    if method == "fixed":
        return [initial_config(method, value=v) for v in np.linspace(0, 2.6, 17)]
    if method == "scenario":
        return [initial_config(method, value=v) for v in
                (0., .025, .05, .075, .10, .15, .20, .25, .30, .40, .50, .70, 1.0)]
    weights = range(len(WEIGHTS)) if method == "marginal_tuned" else (0,)
    return [initial_config(method, confidence=c, weight_id=w)
            for c in nominal_levels for w in weights]


def offsets(fit, calibration, settings):
    method = settings["method"]
    level = settings["confidence"]
    if method == "joint":
        quantile = max(0, empirical_quantile(calibration.scores.max(axis=1), level))
        return quantile * fit.scale
    if method in ("marginal", "marginal_tuned"):
        alpha = (1 - level) * WEIGHTS[settings["weight_id"]]
        quantiles = [
            max(0, empirical_quantile(calibration.scores[:, j], 1 - a))
            for j, a in enumerate(alpha)
        ]
        return np.asarray(quantiles) * fit.scale
    if method in ("weather_box", "weather_ellipsoid"):
        scores = calibration.box if method == "weather_box" else calibration.ellipse
        return empirical_quantile(scores, level)
    if method == "fixed":
        return settings["value"] * FIXED_UNITS
    return np.zeros(3)


def choose(fit, calibration, pred, settings, omit=None):
    method = settings["method"]
    guess = pred.nominal
    if settings.get("decline_all"):
        allowed = np.zeros_like(guess.preflight_ok)
        return np.full(allowed.shape[0], -1), allowed, None
    if method == "scenario":
        comparisons = pred.scenario_risk <= settings["value"]
        conservative = None
    else:
        clearance = offsets(fit, calibration, settings)
        if method == "weather_box":
            clearance = pred.box_direction * clearance
        if method == "weather_ellipsoid":
            clearance = pred.ellipse_direction * clearance
        conservative = guess.margins - clearance
        tested = conservative if omit is None else np.delete(conservative, omit, axis=-1)
        comparisons = np.all(tested >= 0, axis=(2, 3))
    allowed = guess.preflight_ok & comparisons
    objective = -guess.surplus_energy_wh if method == "sse_proxy" else guess.cost_wh
    choice = np.argmin(np.where(allowed, objective, np.inf), axis=1)
    return np.where(allowed.any(axis=1), choice, -1), allowed, conservative


def outcomes(choice, allowed, conservative, ref):
    window = np.arange(len(choice))
    ran = choice >= 0
    row = (window, np.maximum(choice, 0))
    constraint_bad = np.any(ref.segment_min < 0, axis=2)
    grid_bad = np.any(ref.margins < 0, axis=(2, 3))
    aerodynamic_bad = ~ref.flight_ok
    true_ok = ref.preflight_ok & ~constraint_bad
    accepted_good = ran & true_ok[row]
    any_truth = true_ok.any(axis=1)
    violation = ran & constraint_bad[row]
    yield_good = np.sum(allowed & true_ok, axis=1)
    if conservative is None:
        family = np.full(len(choice), -1)
    else:
        family = (conservative <= ref.margins + 1e-10).all(axis=(1, 2, 3))
    return {
        "choice": choice, "dispatch": ran, "valid": accepted_good,
        "violation": violation, "grid_violation": ran & grid_bad[row],
        "physical_violation": ran & aerodynamic_bad[row],
        "task_failure": ran & ~ref.task_ok[row],
        "oracle_feasible": any_truth, "missed": ~ran & any_truth,
        "oracle_candidate_count": true_ok.sum(axis=1),
        "retained_candidate_count": yield_good, "family_coverage": family,
        "battery_floor_margin_wh": np.where(ran, ref.segment_min[row + (0,)], np.nan),
        "peak_cross_track_m": np.where(ran, ref.peak_deviation[row], np.nan),
        "cross_track_violation_m": np.where(
            ran, np.maximum(0, -ref.segment_min[row + (1,)]), np.nan
        ),
        "reference_cost_wh": np.where(ran, ref.cost_wh[row], np.nan),
    }


def choose_on_development(fit, preliminary, pred, truth, methods, risks, confidence):
    options = {}
    for method in methods:
        candidates = search_configurations(method, confidence)
        scored = []
        for option in candidates:
            decision = choose(fit, preliminary, pred, option)
            stats = outcomes(*decision, truth)
            scored.append((float(stats["violation"].mean()), float(stats["valid"].mean()),
                           float(stats["dispatch"].mean()), option))
        options[method] = {}
        for risk in risks:
            selected = [x for x in scored if x[0] <= risk]
            if not selected:
                candidate = min(scored, key=lambda x: (x[0], -x[1]))
                # Keep fixed point and proxy comparators visible even when
                # they cannot meet the development budget.
                if method in ("nominal", "sse_proxy"):
                    clr = candidate[3]
                else:
                    clr = dict(candidate[3], decline_all=True)
                options[method][str(risk)] = dict(
                    clr, dev_violation=candidate[0] if method in ("nominal", "sse_proxy") else 0.0,
                    dev_valid=candidate[1] if method in ("nominal", "sse_proxy") else 0.0,
                    dev_matched=False,
                )
            else:
                loss, useful, dispatch, settings = max(selected, key=lambda x: (x[1], -x[0], x[2]))
                options[method][str(risk)] = dict(
                    settings, dev_violation=loss, dev_valid=useful, dev_matched=True,
                )
    return options
