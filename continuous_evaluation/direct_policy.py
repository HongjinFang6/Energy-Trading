import numpy as np

def market_features(net_load_forecast, past_prices):
    forecast = np.asarray(
        net_load_forecast,
        dtype=float,
    ).reshape(24)

    history = np.asarray(
        past_prices,
        dtype=float,
    )

    if history.shape != (24, 7):
        raise ValueError("Expected historical prices with shape (24, 7).")

    if not np.isfinite(forecast).all():
        raise ValueError("Forecast contains nonfinite values.")

    if not np.isfinite(history).all():
        raise ValueError("Historical prices contain nonfinite values.")

    historical_profile = history.mean(axis=1)

    load_z = (
        (forecast - forecast.mean())
        / max(forecast.std(), 1e-8)
    )

    price_z = (
        (historical_profile - historical_profile.mean())
        / max(historical_profile.std(), 1e-8)
    )

    hours = np.arange(24)

    return np.column_stack([
        np.ones(24),
        load_z,
        price_z,
        np.sin(2 * np.pi * hours / 24),
        np.cos(2 * np.pi * hours / 24),
    ])

class DirectScheduler:
    def __init__(self, theta, eta=1.0):
        self.theta = np.asarray(
            theta,
            dtype=float,
        ).copy()

        if self.theta.shape != (6,):
            raise ValueError("Expected six policy parameters.")

        if not np.isfinite(self.theta).all():
            raise ValueError("Parameters must be finite.")

        if eta not in (1.0, 0.95):
            raise ValueError("Efficiency must be 1.0 or 0.95.")

        self.eta = eta

    def schedule_from_features(self, features, initial_energy):
        if not np.isfinite(initial_energy):
            raise ValueError("Initial energy must be finite.")

        if not 0.0 <= initial_energy <= 5.0:
            raise ValueError("Initial energy is outside capacity.")

        schedule = np.zeros(24)
        energy = float(initial_energy)

        market_scores = features @ self.theta[:5]

        for t in range(24):
            energy_feature = 2 * energy / 5.0 - 1

            score = (
                market_scores[t]
                + self.theta[5] * energy_feature
            )

            proposed_action = 2.5 * np.tanh(score)

            lower_bound = max(
                -2.5,
                -self.eta * energy,
            )

            upper_bound = min(
                2.5,
                (5.0 - energy) / self.eta,
            )

            action = float(
                np.clip(
                    proposed_action,
                    lower_bound,
                    upper_bound,
                )
            )

            schedule[t] = action

            energy += (
                self.eta * max(action, 0.0)
                + min(action, 0.0) / self.eta
            )

        return schedule.reshape(24, 1)

    def __call__(
        self,
        month,
        day,
        weekday,
        initial_energy,
        days_remaining,
        net_load_forecast,
        past_net_load_forecasts,
        past_realized_net_load,
        past_realized_da_prices,
    ):
        features = market_features(
            net_load_forecast,
            past_realized_da_prices,
        )

        return self.schedule_from_features(
            features,
            initial_energy,
        )
