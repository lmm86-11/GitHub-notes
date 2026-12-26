"""Generic point-mass climb simulator for civil environmental monitoring.

Arrays use weather-block, candidate and inspection-time axes. Distances are
metres, speeds m/s, electrical powers W, and battery energy Wh.
"""
from dataclasses import dataclass

import numpy as np

RHO0 = 1.225
GRAVITY = 9.80665
ENGINE_NOMINAL = 3900.0
BATTERY_CAPACITY_WH = 4400.0
BATTERY_FLOOR_WH = 420.0
BASE_HOTEL_W = 100.0
DISCHARGE_LIMIT_W = 3250.0
CHARGE_LIMIT_W = 1050.0
REFERENCE_MASS = 75.0
WING_AREA = 34.75
ASPECT = 18.0
OSWALD = 0.82
CD0 = 0.016
CL_MAX = 1.22
ETA_PROP = 0.77
ETA_CHARGE = 0.92
ETA_DISCHARGE = 0.90
WEATHER_COLUMNS = (
    "u", "v", "w", "shortwave_fraction", "u_shear", "v_shear", "u_time",
    "v_time", "w_wave", "shortwave_wave", "v_lateral", "wave_phase", "gust",
)
MASS, DRAG, PROP, PANEL = range(4)
WX, WY, WZ, SUN = range(4)
X, Y, Z, SOC, VA, VYA = range(6)
ELECTRIC, LEFT, RIGHT = range(3)
ORDINARY, FRONT, DELAY, GUST = ("ordinary", "front", "delay", "gust")


@dataclass
class Batch:
    weather: np.ndarray
    forecast: np.ndarray
    prior: np.ndarray
    aircraft: np.ndarray
    state: np.ndarray
    half_width: np.ndarray
    time_s: np.ndarray
    block_id: np.ndarray

    def take(self, k):
        return Batch(*(getattr(self, field)[k] for field in self.__dataclass_fields__))


@dataclass
class Rollout:
    margins: np.ndarray
    segment_min: np.ndarray
    cost_wh: np.ndarray
    surplus_energy_wh: np.ndarray
    preflight_ok: np.ndarray
    flight_ok: np.ndarray
    task_ok: np.ndarray
    end: np.ndarray
    energy_min: np.ndarray
    peak_deviation: np.ndarray
    minimum_airspeed_margin: np.ndarray
    minimum_power_margin: np.ndarray


def standard_density(altitude):
    altitude = np.asarray(altitude, dtype=float)
    geopotential = 6356766.0 * altitude / (6356766.0 + altitude)
    tropospheric = np.minimum(geopotential, 11000.0)
    temperature = 288.15 - 0.0065 * tropospheric
    pressure = 101325.0 * (temperature / 288.15) ** (GRAVITY / (287.05287 * 0.0065))
    pressure *= np.exp(
        -GRAVITY * np.maximum(geopotential - 11000.0, 0.0) / (287.05287 * 216.65)
    )
    return pressure / (287.05287 * temperature)


def flight_power(altitude, airspeed, climb_air, bank, aircraft):
    rho = standard_density(altitude)
    mass = REFERENCE_MASS * aircraft[..., MASS]
    lift = (GRAVITY * mass) / np.cos(bank)
    dynamic = 0.5 * rho * np.square(airspeed)
    profile = dynamic * WING_AREA * CD0 * aircraft[..., DRAG]
    induced = lift**2 / (dynamic * WING_AREA * np.pi * ASPECT * OSWALD)
    efficiency = ETA_PROP * aircraft[..., PROP]
    propulsion = ((profile + induced) * airspeed + mass * GRAVITY * climb_air) / efficiency
    stall = np.sqrt(2 * lift / (rho * WING_AREA * CL_MAX))
    power_limit = ENGINE_NOMINAL * (0.72 + 0.28 * np.sqrt(rho / RHO0))
    return np.maximum(propulsion, 0), stall, power_limit


def charge_step(energy, photovoltaic_w, consumed_w, seconds):
    net = photovoltaic_w - consumed_w
    stored = ETA_CHARGE * np.minimum(np.maximum(net, 0), CHARGE_LIMIT_W)
    drained = np.minimum(np.maximum(-net, 0), DISCHARGE_LIMIT_W) / ETA_DISCHARGE
    return np.minimum(energy + (stored - drained) * seconds / 3600.0, BATTERY_CAPACITY_WH)


def atmosphere(weather, x, y, h, t, resolved_gust):
    height = (h - 9800.0) / 2200.0
    phase = weather[..., 11] + t / 280.0
    along = weather[..., 0] + height * weather[..., 4] + weather[..., 6] * np.sin(phase)
    cross = weather[..., 1] + height * weather[..., 5] + weather[..., 7] * np.sin(phase)
    cross += weather[..., 10] * np.tanh(y / 650.0)
    vertical = weather[..., 2] + weather[..., 8] * np.sin(phase + x / 4500.0)
    if resolved_gust:
        amplitude = np.abs(weather[..., 12])
        smooth = amplitude * np.sin(3.0 * phase + t / 19.0 + y / 120.0)
        pulse_phase = (t + 35.0 * weather[..., 11]) % 173.0
        burst = amplitude * np.exp(-((pulse_phase - 73.0) / 19.0) ** 2)
        burst = burst * np.sin(pulse_phase / 8.5 + y / 130.0)
        perturbation = np.where(weather[..., 12] < 0, burst, smooth)
        along += 0.7 * perturbation
        cross += perturbation
        vertical += 0.09 * perturbation
    transmittance = weather[..., 3] + weather[..., 9] * np.sin(phase + y / 550.0)
    cloud_fraction = np.clip((11800.0 - h) / 2700.0, 0.0, 1.0)
    shortwave = 1.0 - cloud_fraction * (1.0 - np.clip(transmittance, 0.04, 1.0))
    return along, cross, vertical, shortwave


def assimilate(batch, generator, delay_s):
    """Update the prior using noisy local readings, rather than field coefficients."""
    state = batch.state
    x, y, height = state[:, X], state[:, Y], state[:, Z]
    actual = atmosphere(batch.weather, x, y, height, batch.time_s - delay_s, True)
    prior = atmosphere(batch.prior, x, y, height, batch.time_s, False)
    forecast = batch.prior.copy()
    noise = generator.normal(0, [2.0, 2.0, 0.07], (len(state), 3))
    correction = np.column_stack([actual[k] - prior[k] for k in (WX, WY, SUN)])
    cloud = np.clip((11800.0 - height) / 2700, 0, 1)
    correction[:, 2] /= np.maximum(cloud, .18)
    forecast[:, [WX, WY, SUN]] += .58 * (correction + noise)
    forecast[:, SUN] = np.clip(forecast[:, SUN], .04, 1.0)
    return Batch(batch.weather, forecast, batch.prior, batch.aircraft, state,
                 batch.half_width, batch.time_s, batch.block_id)


def candidate_menu(count):
    """Vary the lateral shape and speed schedule under a shared climb task."""
    if count not in (5, 9, 15):
        raise ValueError("candidate count must be 5, 9, or 15")
    shape = (0.0, -0.42, 0.42, -0.72, 0.72)
    speed = (
        (21.0, 21.0, 1.02), (19.0, 20.5, 0.94), (20.5, 19.0, 0.94),
        (21.0, 23.5, 1.10), (23.5, 21.0, 1.10), (19.0, 22.5, 1.04),
        (22.5, 19.0, 1.04), (20.5, 23.0, 0.94), (23.0, 20.5, 0.94),
        (20.0, 24.0, 1.12), (24.0, 20.0, 1.12), (18.5, 20.0, 0.91),
        (20.0, 18.5, 0.91), (22.0, 24.0, 1.02), (24.0, 22.0, 1.02),
    )
    return np.array([(shape[i % len(shape)], *speed[i]) for i in range(count)])


def make_batch(seed, count, regime=ORDINARY, mission=False):
    rng = np.random.default_rng(seed)
    n = count
    common = rng.normal(size=(n, 4))
    w = np.zeros((n, len(WEATHER_COLUMNS)))
    w[:, 0] = 3.0 + 4.7 * common[:, 0]
    w[:, 1] = 4.6 * common[:, 1]
    w[:, 2] = 0.12 * common[:, 2]
    w[:, 3] = np.clip(0.58 + 0.18 * common[:, 3], .10, .99)
    w[:, 4:6] = rng.normal(0, 2.8, (n, 2))
    w[:, 6:8] = rng.normal(0, 1.9, (n, 2))
    w[:, 8] = rng.normal(0.10, 0.085, n)
    w[:, 9] = rng.normal(0.055, 0.085, n)
    w[:, 10] = rng.normal(0, 1.7, n)
    w[:, 11] = rng.uniform(-np.pi, np.pi, n)
    w[:, 12] = rng.uniform(0.1, 1.15, n)

    # Independent synthetic ground truth, followed by an imperfect observation.
    error = rng.normal(size=w.shape) * np.array(
        [2.5, 2.4, .22, .15, 2.2, 2.1, 1.1, 1.1, .09, .09, 1.0, .0, .0]
    )
    shared = rng.normal(size=n)
    error[:, 2] += .09 * shared
    error[:, 3] += .10 * shared
    error[:, 1] += 1.1 * shared
    error[:, 5] += .8 * shared
    error[:, 9] += .08 * shared
    if regime == FRONT:
        w[:, 7] += 2.8 * np.sign(common[:, 1])
        w[:, 8] += 0.16
        w[:, 3] = np.maximum(w[:, 3] - 0.14, 0.04)
        error[:, 1] += np.sign(common[:, 1]) * 2.8
        error[:, 2] += 0.12
        error[:, 3] -= 0.13
    if regime == GUST:
        w[:, 12] *= -3.1
    prior = w - error
    prior[:, 12] = 0
    plane = np.clip(1.0 + rng.normal(0, [0.036, 0.072, 0.047, 0.06], (n, 4)),
                    0.78, 1.22)
    width = rng.uniform(215, 560, n)
    start = np.zeros((n, 6))
    start[:, Y] = rng.uniform(-0.38, 0.38, n) * width
    start[:, Z] = rng.uniform(8000, 11050, n)
    start[:, SOC] = BATTERY_FLOOR_WH + rng.uniform(63, 289, n)
    if mission:
        start[:, Z] = rng.uniform(8550, 9050, n)
        start[:, SOC] = BATTERY_FLOOR_WH + rng.uniform(1070, 2400, n)
    start[:, VA] = rng.uniform(18.8, 22.6, n)
    batch = Batch(w, prior, prior, plane, start, width, rng.uniform(0, 1400, n), np.arange(n))
    return assimilate(batch, rng, 55 if regime == DELAY else 5)


def rollout(batch, menu, resolution, duration, weather=None, reference=False,
            stop_after=None, aircraft_override=None, scenario_gust=False,
            execution_seconds=None):
    """Change plant weather without replacing the controller's forecast."""
    n = len(batch.state)
    menu = np.asarray(menu, dtype=float)
    if menu.ndim == 2:
        menu = np.broadcast_to(menu, (n,) + menu.shape)
    nc = menu.shape[1]
    width = batch.half_width[:, None]
    target_y = width * menu[:, :, 0]
    speed0, speed1, ground_climb = np.moveaxis(menu[:, :, 1:], -1, 0)
    assumed = batch.forecast[:, None, :]
    environment = (batch.weather if reference else batch.forecast) if weather is None else weather
    environment = environment[:, None, :]
    aircraft = batch.aircraft if reference else np.ones_like(batch.aircraft)
    if aircraft_override is not None:
        aircraft = aircraft_override
    aircraft = aircraft[:, None, :]
    state = np.broadcast_to(batch.state[:, None, :], (n, nc, 6)).copy()
    initial = state.copy()
    power_min = np.full((n, nc), np.inf)
    air_min = np.full((n, nc), np.inf)
    battery_min = state[..., SOC].copy()
    deviation_peak = np.abs(state[..., Y])
    event_end = resolution if stop_after is None else stop_after
    control_step = duration / resolution
    if execution_seconds is not None:
        if event_end != 1 or not 0 < execution_seconds <= control_step:
            raise ValueError("execution_seconds must truncate exactly the first control step")
        control_step = execution_seconds
    substeps = max(1, int(np.ceil(control_step / (6.0 if reference or scenario_gust else 24.0))))
    dt = control_step / substeps
    margins = []
    # Shared minimum altitude gain and forward exit progress.
    endpoint_alt = initial[..., Z] + 0.66 * duration
    use_gust = reference or scenario_gust
    prev_u, prev_v, _, _ = atmosphere(
        environment, state[..., X], state[..., Y], state[..., Z],
        batch.time_s[:, None], use_gust
    )

    for step in range(event_end * substeps):
        seconds = (step + 0.5) * dt
        time = batch.time_s[:, None] + seconds
        fraction = seconds / duration
        x, y, h, energy, airspeed, lat_air = np.moveaxis(state, -1, 0)
        wu, wv, ww, shortwave = atmosphere(environment, x, y, h, time, use_gust)
        _, guess_v, guess_w, _ = atmosphere(assumed, x, y, h, time, False)
        lateral_goal = target_y * np.sin(np.pi * fraction) ** 2
        vc = np.clip((lateral_goal - y) / 67.0 - guess_v, -10.5, 10.5)
        v_progress = speed0 + (speed1 - speed0) * fraction
        v_next = v_progress + (airspeed - v_progress) * np.exp(-dt / 19.0)
        lateral_fraction = np.clip(lat_air / np.maximum(airspeed, 2.0), -.9, .9)
        wind_impulse = ((wu - prev_u) * np.sqrt(1 - lateral_fraction**2)
                        + (wv - prev_v) * lateral_fraction)
        v_next = np.maximum(2.0, v_next - wind_impulse)
        prev_u, prev_v = wu, wv
        lat_next = vc + (lat_air - vc) * np.exp(-dt / 15.0)
        lat_next = np.clip(lat_next, -0.68 * v_next, 0.68 * v_next)
        roll = np.clip(np.arctan2((lat_next - lat_air) / dt, GRAVITY), -.29, .29)
        air_climb = np.clip(ground_climb - guess_w, -.85, 2.10)
        thrust_w, stall, limit = flight_power(h, v_next, air_climb, roll, aircraft)
        pitch = np.arcsin(np.clip(air_climb / v_next, -.28, .28))
        solar_incidence = np.maximum(.0, np.cos(.44 - pitch) * np.cos(roll))
        pv = 980.0 * shortwave * solar_incidence * aircraft[..., PANEL]
        available_load = np.minimum(limit + BASE_HOTEL_W, pv + DISCHARGE_LIMIT_W)
        requested_load = thrust_w + BASE_HOTEL_W
        shortfall = np.maximum(requested_load - available_load, 0)
        air_climb -= shortfall * ETA_PROP / (REFERENCE_MASS * GRAVITY * aircraft[..., MASS])
        u_air = np.sqrt(np.maximum(v_next**2 - lat_next**2 - air_climb**2, 0))
        state[..., X] = x + (u_air + wu) * dt
        state[..., Y] = y + (lat_next + wv) * dt
        state[..., Z] = h + (air_climb + ww) * dt
        state[..., SOC] = charge_step(energy, pv, np.minimum(available_load, requested_load), dt)
        state[..., VA] = v_next
        state[..., VYA] = lat_next
        air_min = np.minimum(air_min, v_next - 1.15 * stall)
        power_min = np.minimum(power_min, available_load - requested_load)
        battery_min = np.minimum(battery_min, state[..., SOC])
        deviation_peak = np.maximum(deviation_peak, np.abs(state[..., Y]))
        if (step + 1) % substeps == 0:
            margins.append(np.stack((state[..., SOC] - BATTERY_FLOOR_WH,
                                     width + state[..., Y], width - state[..., Y]), axis=-1))
    check_grid = np.stack(margins, axis=2)
    minimum = np.stack((battery_min - BATTERY_FLOOR_WH, width - deviation_peak), axis=-1)
    flight_ok = (air_min >= 0) & (power_min >= -1e-8)
    task_ok = ((state[..., Z] >= endpoint_alt) &
               (state[..., X] - initial[..., X] >= 9.0 * duration) &
               (np.abs(state[..., Y]) <= 0.96 * width))
    consumed = initial[..., SOC] - state[..., SOC]
    cost = consumed - 0.0033 * (state[..., X] - initial[..., X])
    surplus = state[..., SOC] + GRAVITY * REFERENCE_MASS * state[..., Z] / 3600
    return Rollout(check_grid, minimum, cost, surplus, flight_ok & task_ok,
                   flight_ok, task_ok, state, battery_min, deviation_peak, air_min, power_min)


def alternative_sensing(batch, mode):
    forecast = batch.forecast.copy()
    if mode == "prior":
        forecast[:] = batch.prior
    if mode == "wind":
        forecast[:, SUN] = batch.prior[:, SUN]
    if mode == "light":
        forecast[:, [WX, WY]] = batch.prior[:, [WX, WY]]
    return Batch(batch.weather, forecast, batch.prior, batch.aircraft, batch.state,
                 batch.half_width, batch.time_s, batch.block_id)
