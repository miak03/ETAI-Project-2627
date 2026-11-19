"""Hyperparameter tuning with Optuna."""
import optuna
from sklearn.base import clone
from sklearn.model_selection import cross_val_score


def tune_pipeline(pipeline, X, y, cv, scoring: str, search_space: dict, n_trials: int, random_state: int):
    """Search `search_space` with Optuna's TPE sampler; returns (best_pipeline, study).

    The nested `objective` is the callback Optuna calls once per trial. It is a closure — it
    captures `pipeline`, `X`, `y`, `cv` and `search_space` from the outer function — so each
    trial only has to turn its `trial` object into a score: draw one value per entry of
    `search_space` (`type`: int / float / categorical; keys are Pipeline parameter names such
    as `model__max_depth`), set them on a fresh `clone` of `pipeline` (trials never share
    fitted state), and return the mean CV score over `cv` with `scoring`.

    Returns an unfitted copy of `pipeline` carrying the best trial's hyperparameters, and the
    study (which holds every trial's mean score).
    """
    optuna.logging.set_verbosity(optuna.logging.WARNING)

    def objective(trial):
        params = {}
        for name, spec in search_space.items():
            if spec["type"] == "int":
                params[name] = trial.suggest_int(name, spec["low"], spec["high"], log=spec.get("log", False))
            elif spec["type"] == "float":
                params[name] = trial.suggest_float(name, spec["low"], spec["high"], log=spec.get("log", False))
            elif spec["type"] == "categorical":
                params[name] = trial.suggest_categorical(name, spec["choices"])
        candidate = clone(pipeline).set_params(**params)
        scores = cross_val_score(candidate, X, y, cv=cv, scoring=scoring)
        return scores.mean()

    study = optuna.create_study(
        direction="maximize",
        sampler=optuna.samplers.TPESampler(seed=random_state),
    )
    study.optimize(objective, n_trials=n_trials)
    best_pipeline = clone(pipeline).set_params(**study.best_params)
    return best_pipeline, study
